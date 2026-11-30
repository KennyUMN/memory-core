"""Auto-capture inbox: an LLM pulls candidate facts out of a session digest, and they wait for review.

Proposals live in their own table, never in memories, so unreviewed text cannot reach recall.
Approving one saves it through the normal remember path; rejecting one only marks it.
"""
import asyncio
import json
import logging
import os
import re
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

import httpx

from config import EXTRACT_API_KEY, EXTRACT_API_URL, EXTRACT_MODEL
from database import (DUPLICATE_THRESHOLD, cosine_similarity, redact_data, redact_secrets, scope_filter,
                      vector_from_blob)
from embedder import EmbeddingError

log = logging.getLogger("memory-core.capture")

MAX_DIGEST_CHARS = 60000
MAX_CANDIDATES = 8
MAX_CANDIDATE_CHARS = 1000
EXTRACT_TIMEOUT = float(os.getenv("EXTRACT_TIMEOUT", "45.0"))
# A reworded repeat of a pending proposal is dropped at a lower bar than a repeat of a stored memory,
# since the pending original stays reviewable. Trade-off: a correction of a pending fact (same subject,
# new value, e.g. port 8420 -> 8421) also scores high, so the newer wording is dropped and the stale one
# stays pending. The 0.85 default is not calibrated against the production embedder.
PENDING_DUPLICATE_THRESHOLD = float(os.getenv("PENDING_DUPLICATE_THRESHOLD", "0.85"))
# Newest pending proposals embedded per propose call; bounds the extra embedding batches.
MAX_PENDING_COMPARED = 40
STATUSES = ("pending", "approved", "rejected")
DEFAULT_LIST_LIMIT, MAX_LIST_LIMIT = 50, 200
APPROVED_KIND = "fact"

SCHEMA = """
CREATE TABLE IF NOT EXISTS proposals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scope TEXT NOT NULL,
    content TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT '{}',
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'approved', 'rejected')),
    memory_id INTEGER,
    decided_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_proposals_status_scope ON proposals(status, scope);
"""

SYSTEM_PROMPT = """You extract durable memories from a coding-session transcript for a long-term memory store shared by coding agents.
Answer with JSON only, in the form {"facts": ["...", "..."]}, holding at most 8 facts, or {"facts": []} when nothing qualifies.
Keep only what a future session would need: decisions with their rationale, gotchas and pitfalls discovered, configuration facts (ports, paths, env vars, hosts, versions, commands), and unfinished handoffs or follow-ups.
Each fact is one atomic, standalone sentence that makes sense without the transcript, so name the project, file, service, or tool it concerns.
Skip anything git history or the code already shows (which files changed, what a function does), transient debugging steps, chit-chat, and questions that were asked and answered in passing.
Never include secrets, tokens, or passwords."""

FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


class ExtractError(RuntimeError):
    """The extraction model failed or answered with something unusable."""


class ProposalNotFound(LookupError):
    """No proposal has this id."""


class ProposalConflict(RuntimeError):
    """The proposal was already approved or rejected."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize(text: str) -> str:
    """Whitespace- and case-insensitive key for exact-match deduplication."""
    return " ".join(text.split()).casefold()


# ---------- extraction ----------

def _load_json(raw: str) -> Any:
    """JSON from a model reply that may wrap it in a code fence or in prose."""
    text = raw.strip()
    fenced = FENCE.search(text)
    if fenced:
        text = fenced.group(1).strip()
    try:
        return json.loads(text)
    except ValueError:
        pass
    starts = [i for i in (text.find("["), text.find("{")) if i >= 0]
    end = max(text.rfind("]"), text.rfind("}"))
    if not starts or end <= min(starts):
        raise ExtractError("extraction model did not return JSON")
    try:
        return json.loads(text[min(starts):end + 1])
    except ValueError as exc:
        raise ExtractError("extraction model returned malformed JSON") from exc


def parse_candidates(raw: Any) -> List[str]:
    """Up to MAX_CANDIDATES distinct fact strings from the model reply; raises ExtractError if unusable."""
    if not isinstance(raw, str) or not raw.strip():
        raise ExtractError("extraction model returned no text")
    data = _load_json(raw)
    items = data.get("facts") if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise ExtractError("extraction model did not return a list of facts")
    facts: List[str] = []
    seen = set()
    for item in items:
        text = (item.get("fact") or item.get("content")) if isinstance(item, dict) else item
        if not isinstance(text, str) or not text.strip():
            continue
        text = " ".join(text.split())[:MAX_CANDIDATE_CHARS]
        if normalize(text) in seen:
            continue
        seen.add(normalize(text))
        facts.append(text)
        if len(facts) == MAX_CANDIDATES:
            break
    if items and not facts:
        raise ExtractError("extraction model returned no usable facts")
    return facts


class ExtractorClient:
    def __init__(
        self,
        endpoint: str = EXTRACT_API_URL,
        api_key: str = EXTRACT_API_KEY,
        model: str = EXTRACT_MODEL,
        timeout: float = EXTRACT_TIMEOUT,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ):
        self.endpoint = endpoint
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self._transport = transport
        self._client: Optional[httpx.AsyncClient] = None

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            kwargs: Dict[str, Any] = {"timeout": self.timeout}
            if self._transport is not None:
                kwargs["transport"] = self._transport
            self._client = httpx.AsyncClient(**kwargs)
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None

    async def extract(self, digest: str) -> List[str]:
        """Candidate facts from an already-redacted session digest."""
        try:
            resp = await self._get_client().post(
                self.endpoint,
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={"model": self.model, "temperature": 0, "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Session transcript:\n\n{digest}"},
                ]},
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
        except httpx.HTTPStatusError as exc:
            raise ExtractError(f"extraction API answered HTTP {exc.response.status_code}") from exc
        except httpx.HTTPError as exc:
            raise ExtractError(f"extraction API unreachable: {type(exc).__name__}") from exc
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ExtractError("extraction API returned an unexpected response shape") from exc
        return parse_candidates(content)


# ---------- storage ----------

def ensure_schema(db) -> None:
    with db._get_conn() as conn:
        conn.executescript(SCHEMA)


def _row(r) -> Dict[str, Any]:
    return {**dict(r), "source": json.loads(r["source"] or "{}")}


def get_proposal(db, proposal_id: int) -> Optional[Dict[str, Any]]:
    with db._get_conn() as conn:
        r = conn.execute("SELECT * FROM proposals WHERE id = ?", (proposal_id,)).fetchone()
    return _row(r) if r else None


def list_proposals(db, status: str = "pending", scope: Optional[str] = None,
                   limit: int = DEFAULT_LIST_LIMIT) -> List[Dict[str, Any]]:
    where, params = ["status = ?"], [status]
    if scope:
        where.append("scope = ?")
        params.append(scope)
    with db._get_conn() as conn:
        rows = conn.execute(
            f"SELECT * FROM proposals WHERE {' AND '.join(where)} ORDER BY id DESC LIMIT ?",
            (*params, max(1, min(limit, MAX_LIST_LIMIT))),
        ).fetchall()
    return [_row(r) for r in rows]


def inbox_summary(db, scope: Optional[str], limit: int = 3) -> Dict[str, Any]:
    """Pending-proposal count and the newest few, visible from a scope the way recall sees memories."""
    clause, params = scope_filter(scope)
    with db._get_conn() as conn:
        pending = conn.execute(
            f"SELECT COUNT(*) FROM proposals WHERE status = 'pending' AND {clause}", params).fetchone()[0]
        rows = conn.execute(
            f"SELECT id, scope, content, created_at FROM proposals WHERE status = 'pending' AND {clause} "
            "ORDER BY id DESC LIMIT ?", (*params, limit)).fetchall()
    return {"pending": pending, "newest": [dict(r) for r in rows]}


def add_proposals(db, scope: str, contents: List[str], source: Dict[str, Any],
                  created_by: str) -> List[Dict[str, Any]]:
    now, source_str = _now(), json.dumps(redact_data(source))
    created = []
    with db._get_conn() as conn:
        for content in contents:
            cur = conn.execute(
                "INSERT INTO proposals (scope, content, source, created_by, created_at, status) "
                "VALUES (?, ?, ?, ?, ?, 'pending')",
                (scope, redact_secrets(content), source_str, created_by, now),
            )
            created.append({"id": cur.lastrowid, "content": content})
    return created


def decide(db, proposal_id: int, status: str) -> bool:
    """Move a pending proposal to approved or rejected; False if it was not pending."""
    with db._get_conn() as conn:
        cur = conn.execute(
            "UPDATE proposals SET status = ?, decided_at = ? WHERE id = ? AND status = 'pending'",
            (status, _now(), proposal_id),
        )
    return cur.rowcount == 1


def _reopen(db, proposal_id: int) -> None:
    with db._get_conn() as conn:
        conn.execute("UPDATE proposals SET status = 'pending', decided_at = NULL WHERE id = ?", (proposal_id,))


def _link_memory(db, proposal_id: int, memory_id: Optional[int]) -> None:
    with db._get_conn() as conn:
        conn.execute("UPDATE proposals SET memory_id = ? WHERE id = ?", (memory_id, proposal_id))


# ---------- deduplication ----------

def _known(db, scope: str) -> Tuple[set, List[Tuple[int, str, Any]], set]:
    """Exact keys of active memories, their (id, content, vector) rows, and keys of pending proposals."""
    with db._get_conn() as conn:
        mems = conn.execute(
            "SELECT id, content, embedding FROM memories WHERE scope = ? AND valid_to IS NULL", (scope,)
        ).fetchall()
        pending = conn.execute(
            "SELECT content FROM proposals WHERE scope = ? AND status = 'pending'", (scope,)
        ).fetchall()
    vectors = [(m["id"], m["content"], vector_from_blob(m["embedding"])) for m in mems if m["embedding"]]
    return {normalize(m["content"]) for m in mems}, vectors, {normalize(p["content"]) for p in pending}


def pending_texts(db, scope: str, limit: int = MAX_PENDING_COMPARED) -> List[Tuple[int, str]]:
    """(id, content) of the newest pending proposals in a scope."""
    with db._get_conn() as conn:
        rows = conn.execute(
            "SELECT id, content FROM proposals WHERE scope = ? AND status = 'pending' ORDER BY id DESC LIMIT ?",
            (scope, limit),
        ).fetchall()
    return [(r["id"], r["content"]) for r in rows]


def _best_match(emb: List[float], vectors: List[Tuple[int, str, Any]],
                threshold: float) -> Optional[Tuple[float, int, str]]:
    """(similarity, id, content) of the closest vector at or above threshold, or None."""
    best = max(((cosine_similarity(v, emb), rid, content) for rid, content, v in vectors), default=None)
    return best if best is not None and best[0] >= threshold else None


def split_duplicates(db, scope: str, candidates: List[str], embeddings: Optional[List[List[float]]],
                     pending_vectors: List[Tuple[int, str, Any]] = ()) -> Tuple[List[str], List[Dict[str, Any]]]:
    """(fresh, duplicates): candidates not yet in active memories or the pending inbox of this scope.

    Exact matches always count; cosine matches count only when embeddings are available."""
    exact, vectors, pending = _known(db, scope)
    fresh, dupes = [], []
    for i, text in enumerate(candidates):
        key = normalize(text)
        if key in exact:
            dupes.append({"content": text, "reason": "exact"})
        elif key in pending:
            dupes.append({"content": text, "reason": "pending"})
        elif embeddings and (m := _best_match(embeddings[i], vectors, DUPLICATE_THRESHOLD)):
            dupes.append({"content": text, "reason": "similar", "existing_id": m[1],
                          "existing_content": m[2], "similarity": round(float(m[0]), 4)})
        elif embeddings and (m := _best_match(embeddings[i], pending_vectors, PENDING_DUPLICATE_THRESHOLD)):
            dupes.append({"content": text, "reason": "similar_pending", "proposal_id": m[1],
                          "proposal_content": m[2], "similarity": round(float(m[0]), 4)})
        else:
            fresh.append(text)
    return fresh, dupes


async def _embed_or_none(embedder, texts: List[str]) -> Optional[List[List[float]]]:
    if not texts:
        return None
    try:
        return await embedder.embed_passages(texts)
    except (httpx.HTTPError, EmbeddingError) as exc:
        log.warning("embedding unavailable, proposal dedup falls back to exact match: %s", exc)
        return None


# ---------- workflows ----------

async def propose(db, extractor: ExtractorClient, embedder, scope: str, text: str,
                  session_id: Optional[str], agent: str) -> Dict[str, Any]:
    """Extract candidate facts from a digest and queue the new ones as pending proposals."""
    candidates = await extractor.extract(redact_secrets(text[:MAX_DIGEST_CHARS]))
    candidates = [c for c in (redact_secrets(c).strip() for c in candidates) if c]
    pending = await asyncio.to_thread(pending_texts, db, scope) if candidates else []
    vectors = await _embed_or_none(embedder, candidates + [content for _, content in pending])
    embeddings = vectors[:len(candidates)] if vectors else None
    pending_vectors = [(pid, content, v) for (pid, content), v in zip(pending, vectors[len(candidates):])] \
        if vectors else []
    fresh, dupes = await asyncio.to_thread(split_duplicates, db, scope, candidates, embeddings, pending_vectors)
    source = {"session_id": session_id} if session_id else {}
    created = await asyncio.to_thread(add_proposals, db, scope, fresh, source, agent)
    return {"created": created, "duplicates": dupes, "extracted": len(candidates)}


SaveFacts = Callable[[List[str], str, Dict[str, Any]], Awaitable[Dict[str, Any]]]


async def approve(db, proposal_id: int, content: Optional[str], save: SaveFacts) -> Dict[str, Any]:
    """Claim a pending proposal, save it as a memory through `save(facts, scope, source)`, and link the two.

    A failed save puts the proposal back to pending so it can be retried."""
    prop = await asyncio.to_thread(get_proposal, db, proposal_id)
    if prop is None:
        raise ProposalNotFound(proposal_id)
    text = redact_secrets((prop["content"] if content is None else content).strip())
    if not text:
        raise ValueError("approved content is empty")
    if not await asyncio.to_thread(decide, db, proposal_id, "approved"):
        raise ProposalConflict(f"proposal #{proposal_id} is no longer pending")
    source = {"proposal_id": proposal_id, "session_id": prop["source"].get("session_id"),
              "proposed_by": prop["created_by"]}
    try:
        res = await save([text], prop["scope"], source)
    except Exception:
        await asyncio.to_thread(_reopen, db, proposal_id)
        raise
    saved, skipped = res.get("saved_ids") or [], res.get("skipped") or []
    memory_id = saved[0] if saved else (skipped[0]["existing_id"] if skipped else None)
    await asyncio.to_thread(_link_memory, db, proposal_id, memory_id)
    return {**res, "proposal_id": proposal_id, "memory_id": memory_id}


async def reject(db, proposal_id: int) -> Dict[str, Any]:
    prop = await asyncio.to_thread(get_proposal, db, proposal_id)
    if prop is None:
        raise ProposalNotFound(proposal_id)
    if not await asyncio.to_thread(decide, db, proposal_id, "rejected"):
        raise ProposalConflict(f"proposal #{proposal_id} is no longer pending")
    return {"proposal_id": proposal_id, "status": "rejected"}
