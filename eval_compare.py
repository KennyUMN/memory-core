#!/usr/bin/env python3
"""Score memory-core and Hindsight on the same recall cases, end to end over HTTP.

Both systems hold the same corpus: `export` dumps memory-core's active memories to JSONL, and
`load-hindsight` retains each one into a Hindsight bank with document_id "mc-<id>", so a Hindsight
result (an LLM-extracted fact) maps back to the memory it came from. A case's gold set is every
corpus memory whose content contains the case's needle; both systems are ranked by the first gold
memory they return. Cases come from eval_recall.load_cases.

Usage:
  python eval_compare.py export --out eval_corpus.jsonl            # on the memory-core host
  MEMORY_CORE_TOKEN=... python eval_compare.py export --from-url http://homeserver:8420   # anywhere
  python eval_compare.py load-hindsight --corpus eval_corpus.jsonl --hs-url http://localhost:8888 --bank mc-eval
  MEMORY_CORE_TOKEN=... python eval_compare.py compare --corpus eval_corpus.jsonl \\
      --mc-url http://homeserver:8420 --hs-url http://localhost:8888 --bank mc-eval
"""
import argparse
import json
import os
import sqlite3
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import httpx

from config import DB_PATH
from eval_recall import load_cases

# Skills are thousands of rows: retaining them through Hindsight's LLM is slow and costly.
DEFAULT_EXCLUDED_KINDS = ("skill", "doc_chunk", "standing_answer")
DOC_PREFIX = "mc-"
TIMEOUT = 60.0
# A synchronous retain runs LLM extraction on every item in the batch before it answers.
LOAD_TIMEOUT = 900.0
Search = Callable[[str, int], List[int]]


def export_corpus(db_path: Path, excluded_kinds: Sequence[str]) -> List[Dict[str, Any]]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    marks = ",".join("?" * len(excluded_kinds)) or "''"
    rows = conn.execute(
        f"SELECT id, kind, scope, content, valid_from FROM memories "
        f"WHERE valid_to IS NULL AND kind NOT IN ({marks}) ORDER BY id",
        list(excluded_kinds),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def fetch_corpus(client: httpx.Client, url: str, token: str, excluded_kinds: Sequence[str],
                 page: int = 200) -> List[Dict[str, Any]]:
    """The same corpus as export_corpus, paged through /api/v1/browse when the DB file is out of reach."""
    corpus: List[Dict[str, Any]] = []
    offset = 0
    while True:
        resp = client.get(f"{url}/api/v1/browse", headers={"Authorization": f"Bearer {token}"},
                          params={"state": "active", "limit": page, "offset": offset})
        resp.raise_for_status()
        items = resp.json()["items"]
        corpus += [{k: m[k] for k in ("id", "kind", "scope", "content", "valid_from")}
                   for m in items if m["kind"] not in excluded_kinds]
        offset += len(items)
        if len(items) < page:
            return sorted(corpus, key=lambda m: m["id"])


def read_corpus(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def gold_ids(corpus: Iterable[Dict[str, Any]], needle: str) -> Set[int]:
    return {m["id"] for m in corpus if needle in m["content"]}


def memory_id_of(document_id: Optional[str]) -> Optional[int]:
    if document_id and document_id.startswith(DOC_PREFIX) and document_id[len(DOC_PREFIX):].isdigit():
        return int(document_id[len(DOC_PREFIX):])
    return None


def first_rank(ranked: Sequence[int], gold: Set[int]) -> Optional[int]:
    return next((i + 1 for i, m in enumerate(ranked) if m in gold), None)


def summarize(ranks: Sequence[Optional[int]], latencies: Sequence[float]) -> Dict[str, float]:
    n = len(ranks) or 1
    return {
        "hit@1": sum(r == 1 for r in ranks if r) / n,
        "hit@5": sum(r <= 5 for r in ranks if r) / n,
        "mrr": sum(1 / r for r in ranks if r) / n,
        "p50_ms": statistics.median(latencies) if latencies else 0.0,
    }


def memory_core_search(client: httpx.Client, url: str, token: str) -> Search:
    def search(query: str, k: int) -> List[int]:
        # The eval label keeps benchmark queries out of the dashboard's weak-query and hot-memory stats.
        resp = client.post(f"{url}/api/v1/recall",
                           headers={"Authorization": f"Bearer {token}", "X-Memory-Source": "eval"},
                           json={"query": query, "scope": "all", "k": k})
        resp.raise_for_status()
        return [r["id"] for r in resp.json()["results"]]
    return search


def hindsight_headers() -> Dict[str, str]:
    key = os.getenv("HINDSIGHT_API_KEY")
    return {"Authorization": f"Bearer {key}"} if key else {}


def hindsight_search(client: httpx.Client, url: str, bank: str) -> Search:
    def search(query: str, k: int) -> List[int]:
        resp = client.post(f"{url}/v1/default/banks/{bank}/memories/recall", headers=hindsight_headers(),
                           json={"query": query, "max_tokens": 4096, "include": {"source_facts": {}}})
        resp.raise_for_status()
        return hindsight_ranked(resp.json(), k)
    return search


def hindsight_ranked(body: Dict[str, Any], k: int) -> List[int]:
    """Memory ids in result order. An observation has no document of its own, so it counts as the
    memories its source facts came from."""
    sources = body.get("source_facts") or {}
    ranked: List[int] = []
    for result in body.get("results", []):
        docs = [result.get("document_id")] + [
            (sources.get(fid) or {}).get("document_id") for fid in result.get("source_fact_ids") or []]
        for mid in (memory_id_of(d) for d in docs):
            if mid is not None and mid not in ranked:
                ranked.append(mid)
    return ranked[:k]


def hindsight_loaded_ids(client: httpx.Client, url: str, bank: str, page: int = 200) -> Set[int]:
    """Memory ids whose documents Hindsight stored with at least one extracted fact."""
    loaded: Set[int] = set()
    offset = 0
    while True:
        resp = client.get(f"{url}/v1/default/banks/{bank}/documents", headers=hindsight_headers(),
                          params={"limit": page, "offset": offset})
        resp.raise_for_status()
        items = resp.json()["items"]
        loaded |= {mid for d in items if d.get("memory_unit_count")
                   for mid in [memory_id_of(d.get("id"))] if mid is not None}
        offset += len(items)
        if len(items) < page:
            return loaded


def restrict_to(cases: Sequence[Tuple[str, Set[int]]], loaded: Set[int]) -> List[Tuple[str, Set[int]]]:
    """Cases scored only against gold memories both systems hold; cases left with none are dropped."""
    return [(q, g & loaded) for q, g in cases if g & loaded]


def score(search: Search, cases: Sequence[Tuple[str, Set[int]]], k: int) -> Dict[str, float]:
    ranks, latencies = [], []
    for query, gold in cases:
        start = time.perf_counter()
        ranked = search(query, k)
        latencies.append((time.perf_counter() - start) * 1000)
        ranks.append(first_rank(ranked, gold))
    return summarize(ranks, latencies)


def retain_items(corpus: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [{"content": m["content"], "timestamp": m["valid_from"], "context": m["scope"],
             "document_id": f"{DOC_PREFIX}{m['id']}", "tags": [m["scope"], m["kind"]]} for m in corpus]


def load_hindsight(client: httpx.Client, url: str, bank: str, corpus: Sequence[Dict[str, Any]], batch: int,
                   run_async: bool = False) -> int:
    """Retain the corpus. With run_async the batches are queued and Hindsight's worker extracts them
    in parallel; follow progress at /v1/default/banks/<bank>/operations."""
    items = retain_items(corpus)
    for i in range(0, len(items), batch):
        resp = client.post(f"{url}/v1/default/banks/{bank}/memories", headers=hindsight_headers(),
                           json={"items": items[i:i + batch], "async": run_async})
        resp.raise_for_status()
        print(f"retained {min(i + batch, len(items))}/{len(items)}", file=sys.stderr)
    return len(items)


def cmd_export(args) -> int:
    excluded = [] if args.include_skills else DEFAULT_EXCLUDED_KINDS
    if args.from_url:
        with httpx.Client(timeout=TIMEOUT) as client:
            corpus = fetch_corpus(client, args.from_url, os.getenv("MEMORY_CORE_TOKEN", ""), excluded)
    else:
        corpus = export_corpus(Path(args.db), excluded)
    Path(args.out).write_text("".join(json.dumps(m, ensure_ascii=False) + "\n" for m in corpus))
    os.chmod(args.out, 0o600)
    print(f"exported {len(corpus)} memories to {args.out}")
    return 0


def cmd_load(args) -> int:
    with httpx.Client(timeout=LOAD_TIMEOUT) as client:
        n = load_hindsight(client, args.hs_url, args.bank, read_corpus(Path(args.corpus)), args.batch,
                           run_async=args.run_async)
    print(f"retained {n} memories into bank {args.bank}")
    return 0


def cmd_compare(args) -> int:
    corpus = read_corpus(Path(args.corpus))
    cases = [(q, gold_ids(corpus, needle)) for q, needle in load_cases()]
    kept = [(q, g) for q, g in cases if g]
    print(f"cases: {len(kept)} scored, {len(cases) - len(kept)} skipped (needle not in corpus)")
    if not kept:
        return 1
    token = os.getenv("MEMORY_CORE_TOKEN", "")
    if not token:
        print("set MEMORY_CORE_TOKEN", file=sys.stderr)
        return 1
    with httpx.Client(timeout=TIMEOUT) as client:
        if args.loaded_only:
            loaded = hindsight_loaded_ids(client, args.hs_url, args.bank)
            kept = restrict_to(kept, loaded)
            print(f"loaded-only: {len(loaded)} memories in Hindsight, {len(kept)} cases still have gold there")
            if not kept:
                return 1
        systems = {"memory-core": memory_core_search(client, args.mc_url, token),
                   "hindsight": hindsight_search(client, args.hs_url, args.bank)}
        print(f"{'system':12} hit@1  hit@5  MRR    p50 ms")
        for name in args.systems:
            search = systems[name]
            s = score(search, kept, args.k)
            print(f"{name:12} {s['hit@1']:.2f}   {s['hit@5']:.2f}   {s['mrr']:.3f}  {s['p50_ms']:.0f}")
    return 0


def main(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    exp = sub.add_parser("export")
    exp.add_argument("--out", default="eval_corpus.jsonl")
    exp.add_argument("--db", default=str(DB_PATH))
    exp.add_argument("--from-url", help="page through this memory-core server's REST API instead of --db")
    exp.add_argument("--include-skills", action="store_true")
    load = sub.add_parser("load-hindsight")
    load.add_argument("--corpus", default="eval_corpus.jsonl")
    load.add_argument("--hs-url", default="http://localhost:8888")
    load.add_argument("--bank", default="mc-eval")
    load.add_argument("--batch", type=int, default=5)
    load.add_argument("--async", dest="run_async", action="store_true", help="queue batches instead of waiting")
    cmp_ = sub.add_parser("compare")
    cmp_.add_argument("--corpus", default="eval_corpus.jsonl")
    cmp_.add_argument("--mc-url", default=os.getenv("MEMORY_CORE_URL", "http://localhost:8420"))
    cmp_.add_argument("--hs-url", default="http://localhost:8888")
    cmp_.add_argument("--bank", default="mc-eval")
    cmp_.add_argument("--k", type=int, default=10)
    cmp_.add_argument("--loaded-only", action="store_true",
                      help="score only gold memories Hindsight finished loading (for a partial bank)")
    cmp_.add_argument("--systems", nargs="+", choices=["memory-core", "hindsight"],
                      default=["memory-core", "hindsight"])
    args = parser.parse_args(argv)
    return {"export": cmd_export, "load-hindsight": cmd_load, "compare": cmd_compare}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
