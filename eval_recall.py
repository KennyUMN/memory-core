"""Offline retrieval eval for memory-core recall.

Each case (see load_cases) pairs a natural query with a substring that a relevant memory must contain.
Reports hit@1, hit@5 and MRR for vector-only, BM25-only and RRF variants, plus the
cosine-similarity spread of relevant vs. irrelevant memories. When a reranker key is
configured it also scores pure rerank and RRF-blended variants (see BLEND_WEIGHTS) over
the production RRF pool, so RERANK_RRF_WEIGHT can be tuned against hit@1/MRR offline.

Usage: venv/bin/python eval_recall.py
"""
import asyncio
import json
import os
import re
import sqlite3
import statistics
import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple

from config import BASE_DIR, DB_PATH
from database import MemoryDatabase, cosine_similarity, vector_from_blob
from embedder import EmbedderClient
from reranker import RerankerClient, RERANK_CANDIDATES

# Cases pair a natural query with a substring that a relevant memory must contain. They match
# real memories, so the real list lives in the gitignored eval_cases.json (or $EVAL_CASES);
# eval_cases.example.json holds the shape and a few non-personal cases.
CASES_PATH = Path(os.getenv("EVAL_CASES", BASE_DIR / "eval_cases.json"))


def load_cases(path: Path = CASES_PATH) -> List[Tuple[str, str]]:
    if not path.exists():
        path = BASE_DIR / "eval_cases.example.json"
    return [(c["query"], c["needle"]) for c in json.loads(path.read_text())]


CASES = load_cases()
VARIANTS = {"vector": (1.0, 0.0), "bm25": (0.0, 1.0), "rrf_1_1": (1.0, 1.0),
            "rrf_2_1": (2.0, 1.0), "rrf_1_2": (1.0, 2.0)}
RRF_K = 60
MISS_RANK = 1000
TOP_N = 50
# The production pool sends the top 20 RRF candidates to the reranker; the blend adds
# weight * (rrf / top rrf), exactly as server.blend_rrf_into_rerank. 0 and 0.05 bracket
# pure relevance and today's configured weight; wider weights show the flip threshold.
BLEND_WEIGHTS = (0.0, 0.05, 0.25, 1.0, 2.0)
PROD_WEIGHTS = (2.0, 1.0)  # RRF_VECTOR_WEIGHT / RRF_BM25_WEIGHT in database.py


def rank_lists(conn, query, q_emb):
    rows = conn.execute("SELECT id, content, embedding FROM memories WHERE valid_to IS NULL").fetchall()
    content = {r[0]: r[1] for r in rows}
    sims = sorted(((r[0], cosine_similarity(vector_from_blob(r[2]), q_emb)) for r in rows if r[2]),
                  key=lambda x: x[1], reverse=True)
    terms = [f'"{t}"' for t in re.sub(r"[^\w\s]", " ", query).split()]
    fts = conn.execute("SELECT rowid FROM memories_fts WHERE memories_fts MATCH ? ORDER BY rank LIMIT ?",
                       (" OR ".join(terms), TOP_N)).fetchall() if terms else []
    v_rank = {mid: i + 1 for i, (mid, _) in enumerate(sims[:TOP_N])}
    f_rank = {r[0]: i + 1 for i, r in enumerate(fts) if r[0] in content}
    return content, dict(sims), v_rank, f_rank


def fused_scores(v_rank, f_rank, wv, wf):
    ids = set(v_rank) | set(f_rank)
    return {m: wv / (RRF_K + v_rank.get(m, MISS_RANK)) + wf / (RRF_K + f_rank.get(m, MISS_RANK)) for m in ids}


def fused(v_rank, f_rank, wv, wf):
    return sorted(fused_scores(v_rank, f_rank, wv, wf), key=lambda m: fused_scores(v_rank, f_rank, wv, wf)[m], reverse=True)


def blend_order(rrf_scores: Dict[int, float], ranked: List[Tuple[int, float]], weight: float) -> List[int]:
    """Ids ordered by relevance + weight * (rrf / top rrf), mirroring server.blend_rrf_into_rerank.

    ranked holds (index into RRF-ordered candidates, relevance_score); rrf_scores maps
    memory id -> fused score over the same pool.
    """
    top = max(rrf_scores.values(), default=0.0)
    scored = [(score + weight * (rrf_scores.get(mid, 0.0) / top if top > 0 else 0.0), mid)
              for mid, score in ranked]
    return [mid for _, mid in sorted(scored, key=lambda x: x[0], reverse=True)]


def gold_rank(order: List[int], gold) -> int:
    return next((i + 1 for i, m in enumerate(order) if m in gold), MISS_RANK)


async def rank_with_rerank(query, content, rrf_scores, gold, rerank_fn=None, weights=BLEND_WEIGHTS):
    """Gold rank (1-based, MISS_RANK if absent) per rerank/blend variant over the RRF pool.

    rerank_fn is the client's rerank(query, documents) returning (index, score) pairs into
    the RRF-ordered pool; None returns no variants. Pool order must match rrf_scores order.
    """
    if rerank_fn is None:
        return {}
    pool = sorted(rrf_scores, key=lambda m: rrf_scores[m], reverse=True)[:RERANK_CANDIDATES]
    ranked = await rerank_fn(query, [content[m] for m in pool])
    pool_ranked = [(pool[i], score) for i, score in ranked]
    pure = [mid for mid, _ in sorted(pool_ranked, key=lambda x: x[1], reverse=True)]
    variants = {"rerank": gold_rank(pure, gold)}
    for w in weights:
        name = f"blend_w{w:g}" if w != 0.0 else "blend_w0"
        variants[name] = gold_rank(blend_order(rrf_scores, pool_ranked, w), gold)
    return variants


def report(stats, n):
    print(f"cases: {n}")
    print(f"{'variant':12} hit@1  hit@5  MRR")
    for name, ranks in stats.items():
        if not ranks:
            continue
        h1 = sum(r == 1 for r in ranks if r) / n
        h5 = sum(r <= 5 for r in ranks if r) / n
        mrr = sum(1 / r for r in ranks if r) / n
        print(f"{name:12} {h1:.2f}   {h5:.2f}   {mrr:.3f}")


async def main():
    emb = EmbedderClient()
    reranker = RerankerClient()
    use_rerank = reranker.enabled
    conn = sqlite3.connect(DB_PATH)
    n_mem = conn.execute("SELECT COUNT(*) FROM memories WHERE valid_to IS NULL").fetchone()[0]
    if n_mem == 0:
        print(f"!! no active memories in {DB_PATH}; eval needs a populated DB (see eval_compare export)")
    stats = {name: [] for name in VARIANTS}
    rerank_stats = {}
    gold_sims, best_other_sims, all_sims = [], [], []
    q = None
    for query, needle in CASES:
        q = await emb.embed_query(query)
        content, sims, v_rank, f_rank = rank_lists(conn, query, q)
        gold = {m for m, c in content.items() if needle in c}
        if not gold:
            print(f"!! no memory contains {needle!r}")
            continue
        gold_sims.append(max(sims.get(m, 0.0) for m in gold))
        best_other_sims.append(max(s for m, s in sims.items() if m not in gold))
        all_sims.extend(sims.values())
        for name, (wv, wf) in VARIANTS.items():
            order = fused(v_rank, f_rank, wv, wf)
            rank = next((i + 1 for i, m in enumerate(order) if m in gold), None)
            stats[name].append(rank)
        if use_rerank:
            rrf_scores = fused_scores(v_rank, f_rank, *PROD_WEIGHTS)
            for name, rank in (await rank_with_rerank(query, content, rrf_scores, gold, reranker.rerank)).items():
                rerank_stats.setdefault(name, []).append(rank)
    n = len(gold_sims)
    report(stats, n)
    if rerank_stats:
        print(f"--- rerank pool (top {RERANK_CANDIDATES} prod RRF, blend = relevance + w * rrf/top_rrf) ---")
        report(rerank_stats, n)
    else:
        print("--- rerank variants skipped: no reranker key configured (OPENROUTER_API_KEY) ---")
    if gold_sims:
        print(f"cosine  relevant: mean {statistics.mean(gold_sims):.3f} min {min(gold_sims):.3f} max {max(gold_sims):.3f}")
        print(f"cosine  best irrelevant: mean {statistics.mean(best_other_sims):.3f}")
        print(f"cosine  all memories: mean {statistics.mean(all_sims):.3f} median {statistics.median(all_sims):.3f}")
    if n_mem and q is not None:
        db = MemoryDatabase()
        t0 = time.perf_counter()
        db.recall(query=CASES[0][0], query_embedding=q, scope="all", k=8)
        print(f"db.recall latency (no embedding call): {(time.perf_counter() - t0) * 1000:.0f} ms")
    await emb.aclose()
    await reranker.aclose()


if __name__ == "__main__":
    asyncio.run(main())
