import asyncio
from typing import Annotated, List, Literal, Optional, Dict, Any, Tuple
from contextlib import asynccontextmanager
from fastapi import FastAPI, Header, HTTPException, Request, Depends, status
from fastapi.responses import JSONResponse, HTMLResponse, Response, FileResponse
from starlette.background import BackgroundTask
from pathlib import Path
import logging
import re
import time
import httpx
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StrictInt, StringConstraints
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings

from config import HOST, PORT, TOKENS, RERANK_RRF_WEIGHT
from embedder import EmbedderClient, EmbeddingError, CircuitOpenError, is_input_rejected
from reranker import RerankerClient, RerankError, RERANK_CANDIDATES
from database import (
    BULK_KINDS,
    HANDOFF_KIND,
    MAX_OPEN_HANDOFFS,
    SupersedeError,
    clean_anchors,
    clean_closes_when,
    normalize_anchor_path,
    redact_secrets,
)
from usage import CHANGES_DAYS, LoggedDatabase, current_agent, current_source, summarize_boost_rerank
import os
import skills

MAX_FACTS, MAX_FACT_CHARS, MAX_K, MAX_QUERY_CHARS = 100, 20000, 50, 2000
MAX_PROFILE_KEY_CHARS, MAX_PROFILE_VALUE_CHARS = 64, 2000
DERIVED_PROFILE_KEY = "active_projects"
MAX_SOURCE_CHARS = 500
PACK_EPISODES = 5
PACK_TO_VERIFY = 3
# hooks/prompt_recall.py gives up after 3 s, so its recalls keep the fused order once this much has passed.
HOOK_RECALL_BUDGET = 2.5
RERANK_FAIR_SECONDS = 1.5  # a reranker silent for this long counts as failing
BACKFILL_INTERVAL = 60.0
BACKFILL_BATCH_SIZE = 32
DEFAULT_DELTA_LIMIT, MAX_DELTA_LIMIT = 50, 500
MAX_GET_IDS = 50
MAX_CHANGES_DAYS = 90
CONFLICT_HINT = (
    "Similar active memories exist in this scope; if your new fact replaces or "
    "contradicts one, call memory_forget(id, reason) on the outdated id."
)

# Initialize embedder & DB
embedder = EmbedderClient()
reranker = RerankerClient()
db = LoggedDatabase()
skills.ensure_schema(db)
log = logging.getLogger("memory-core")


class RedactTokenFilter(logging.Filter):
    """Keeps ?token=... query secrets out of uvicorn access logs."""
    def filter(self, record: logging.LogRecord) -> bool:
        record.args = tuple(re.sub(r"(token=)[^&\s\"]+", r"\1<redacted>", a) if isinstance(a, str) else a
                            for a in (record.args or ()))
        return True


logging.getLogger("uvicorn.access").addFilter(RedactTokenFilter())


async def embed_query_or_none(query: str) -> Optional[List[float]]:
    """Query embedding, or None when the embedding service is down (recall falls back to BM25)."""
    try:
        return await embedder.embed_query(query)
    except (httpx.HTTPError, EmbeddingError) as exc:
        log.warning("embedding unavailable, recall degraded to BM25-only: %r", exc)
        return None


def degraded_flag(q_emb: Optional[List[float]]) -> Dict[str, str]:
    """Marks a recall that ran on keywords alone, so callers can tell a weak match from a missing vector leg."""
    return {} if q_emb is not None else {"degraded": "bm25_only"}


def blend_rrf_into_rerank(candidates: List[Dict[str, Any]], ranked: List[Tuple[int, float]], k: int) -> List[Dict[str, Any]]:
    """Order by relevance plus a capped share of RRF, keeping rerank_score itself pure.

    Candidates arrive in boosted RRF order, where rrf_score carries the acted-scope boost and
    the verified trust bonus; sorting by relevance alone discarded both whenever the reranker
    was on. Normalizing by the top candidate bounds the RRF term to RERANK_RRF_WEIGHT, so a
    clear relevance margin still wins and the bonuses only decide near-ties. rerank_score
    stays the raw cross-encoder score because the prompt hook gates injection on it.
    """
    top_rrf = max((c.get("rrf_score", 0.0) for c in candidates), default=0.0)
    scored = [
        (score + RERANK_RRF_WEIGHT * (candidates[i].get("rrf_score", 0.0) / top_rrf if top_rrf > 0 else 0.0), i, score)
        for i, score in ranked
    ]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [{**candidates[i], "rerank_score": round(score, 4)} for _, i, score in scored[:k]]


async def rerank_before(deadline: Optional[float], query: str, documents: List[str]) -> List[Tuple[int, float]]:
    """Rerank, raising RerankError once time.perf_counter() passes the deadline (None waits for the client timeout).

    A miss counts toward the reranker's circuit breaker only when the reranker itself had RERANK_FAIR_SECONDS:
    then it is hanging, and later prompts should not wait for it. A shorter wait says nothing about its health."""
    if deadline is None:
        return await reranker.rerank(query, documents)
    budget = max(0.0, deadline - time.perf_counter())
    try:
        return await asyncio.wait_for(reranker.rerank(query, documents), budget)
    except asyncio.TimeoutError as exc:
        if budget >= RERANK_FAIR_SECONDS:
            reranker.record_failure()
        raise RerankError("the caller's deadline passed") from exc


async def recall_ranked(query: str, q_emb: Optional[List[float]], k: int, deadline: Optional[float] = None,
                        **filters: Any) -> List[Dict[str, Any]]:
    """Hybrid recall, reordered by the cross-encoder reranker when it is configured and healthy.

    Falls back to the fused RRF order when the reranker is off, fails, or misses the deadline."""
    if not reranker.enabled:
        return await asyncio.to_thread(db.recall, query=query, query_embedding=q_emb, k=k, **filters)
    start = time.perf_counter()
    with_promotions = getattr(db, "recall_candidates_with_promotions", None)
    if with_promotions:
        candidates, promoted = await asyncio.to_thread(
            with_promotions, query=query, query_embedding=q_emb, k=max(k, RERANK_CANDIDATES), **filters)
    else:
        candidates = await asyncio.to_thread(db.recall_candidates, query=query, query_embedding=q_emb,
                                             k=max(k, RERANK_CANDIDATES), **filters)
        promoted = {}
    boost_rerank = None
    try:
        ranked = await rerank_before(deadline, query, [c["content"] for c in candidates])
        results = blend_rrf_into_rerank(candidates, ranked, k)
        boost_rerank = summarize_boost_rerank(promoted, candidates, results, k)
    except RerankError as exc:
        log.warning("rerank unavailable, keeping RRF order: %s", exc)
        results = candidates[:k]
    await asyncio.to_thread(db.log_recall, results, query=query, query_embedding=q_emb, k=k,
                            latency_ms=(time.perf_counter() - start) * 1000,
                            boost_rerank=boost_rerank, **filters)
    return results


async def with_scope_hint(payload: Dict[str, Any], scope: Optional[str]) -> Dict[str, Any]:
    """Add scope_hint when the scope holds no memories of its own (a mistyped project name, usually)."""
    hint = await asyncio.to_thread(db.scope_hint, scope)
    return {**payload, "scope_hint": hint} if hint else payload


def mcp_author(agent_id: Optional[str]) -> str:
    """The token's identity, with a caller-supplied agent_id kept only as a sub-label."""
    token_agent = current_agent.get()
    if not agent_id or agent_id == token_agent:
        return token_agent
    return f"{token_agent}/{agent_id[:MAX_SOURCE_CHARS]}"


def source_ref(source: Optional[str]) -> Optional[Dict[str, str]]:
    """Provenance for a remembered fact, stored in the memories.source JSON column."""
    if not source or not source.strip():
        return None
    return {"ref": source.strip()[:MAX_SOURCE_CHARS]}


class Anchor(BaseModel):
    path: Annotated[str, StringConstraints(min_length=1, max_length=500)]
    contains: Optional[Annotated[str, StringConstraints(min_length=1, max_length=200)]] = None


def anchor_list(anchors: Optional[List[Anchor]]) -> Optional[List[Dict[str, str]]]:
    """Normalized anchors for the memories.source column; ValueError becomes a ToolError/422 at the edges."""
    cleaned = clean_anchors([a.model_dump(exclude_none=True) for a in anchors] if anchors else None)
    return cleaned or None


class CloseCondition(BaseModel):
    """One of {pr, repo?}, {commit}, or {path, contains?}; database.clean_closes_when checks the combination."""
    model_config = ConfigDict(extra="forbid")

    pr: Optional[StrictInt] = None
    repo: Optional[str] = None
    commit: Optional[str] = None
    path: Optional[str] = None
    contains: Optional[str] = None


def remember_source(source: Optional[str], anchors: Optional[List[Anchor]],
                    closes_when: Optional[List[CloseCondition]], kind: str) -> Optional[Dict[str, Any]]:
    """The memories.source value of a remember call; ValueError becomes a ToolError/422 at the edges."""
    conditions = clean_closes_when([c.model_dump(exclude_none=True) for c in closes_when] if closes_when else None)
    if conditions and kind != HANDOFF_KIND:
        raise ValueError(f"closes_when only applies to kind='{HANDOFF_KIND}'")
    cleaned_anchors = anchor_list(anchors)
    return {**(source_ref(source) or {}), **({"anchors": cleaned_anchors} if cleaned_anchors else {}),
            **({"closes_when": conditions} if conditions else {})} or None


def with_conflict_hint(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Attach a retirement nudge only when same-scope conflict candidates surfaced."""
    return {**payload, "conflict_hint": CONFLICT_HINT} if payload.get("conflict_candidates") else payload


async def build_context_pack(scope: str, query: Optional[str], k: int,
                             include_global: bool = True) -> Dict[str, Any]:
    """Profile, open handoffs, recent episodes, and the top memories for a scope in one bounded call."""
    start = time.perf_counter()
    k = max(1, min(k, MAX_K))
    scope = await asyncio.to_thread(db.resolve_scope, scope)
    waiting = await asyncio.to_thread(db.open_handoffs, scope, None)
    # Handoffs with close conditions go past the cap: the SessionStart hook can only close what it receives.
    handoffs = waiting[:MAX_OPEN_HANDOFFS] + [h for h in waiting[MAX_OPEN_HANDOFFS:] if h["source"].get("closes_when")]
    handoff_ids = {h["id"] for h in handoffs}
    has_query = bool(query and query.strip())
    degraded: Dict[str, str] = {}
    muted: List[int] = []
    snoozed = set(await asyncio.to_thread(db.snoozed_handoffs)) if hasattr(db, "snoozed_handoffs") else set()
    if has_query:
        clean_q = redact_secrets(query[:MAX_QUERY_CHARS])
        q_emb = await embed_query_or_none(clean_q)
        degraded = degraded_flag(q_emb)
        raw_memories = await recall_ranked(
            clean_q, q_emb, min(MAX_K, k + len(handoffs)),
            scope=scope, exclude_kinds=BULK_KINDS, include_global=include_global,
        )
        recalled_ids = {m["id"] for m in raw_memories}
        memories = [m for m in raw_memories if m["id"] not in handoff_ids][:k]
        pack_ids = [h["id"] for h in handoffs if h["id"] not in recalled_ids]
        served = sum(len(h["content"]) for h in handoffs if h["id"] not in recalled_ids)
    else:
        # Handoffs cut from the list above or snoozed must not come back as plain recent memories.
        hidden = {h["id"] for h in waiting} | snoozed
        # Hooks fetch packs over REST; an agent that asks through MCP sees everything.
        mutable = hasattr(db, "muted_ids") and current_source.get() != "mcp"
        quiet = (await asyncio.to_thread(db.muted_ids)) - hidden if mutable else set()
        raw_memories = await asyncio.to_thread(db.recent, scope, None, k + len(hidden) + len(quiet), include_global)
        muted = [m["id"] for m in raw_memories if m["id"] in quiet]
        hidden |= quiet
        memories = [m for m in raw_memories if m["id"] not in hidden][:k]
        pack_ids = [h["id"] for h in handoffs] + [m["id"] for m in memories]
        served = sum(len(h["content"]) for h in handoffs) + sum(len(m["content"]) for m in memories)

    episodes = await asyncio.to_thread(db.recent, scope, ["episode"], PACK_EPISODES, include_global)
    unchecked = await asyncio.to_thread(db.needs_check, scope, PACK_TO_VERIFY + len(snoozed), include_global=include_global)
    to_verify = [m for m in unchecked if m["id"] not in snoozed][:PACK_TO_VERIFY]
    log_pack = getattr(db, "log_context_pack", None)
    if log_pack is not None and pack_ids:
        await asyncio.to_thread(
            log_pack,
            scope=scope,
            k=k,
            ids=pack_ids,
            served_chars=served,
            latency_ms=(time.perf_counter() - start) * 1000,
            open_handoffs=len(handoffs),
            to_verify=len(to_verify),
        )
    return await with_scope_hint({
        "scope": scope,
        "profile": await asyncio.to_thread(db.get_profile),
        "open_handoffs": handoffs,
        "more_open_handoffs": len(waiting) - len(handoffs),
        "memories": memories,
        "muted_memories": muted,
        "recent_episodes": episodes,
        "to_verify": to_verify,
        "standing_answer": await asyncio.to_thread(db.standing_answer, scope) if scope else None,
        "newest_in_scope": await asyncio.to_thread(db.newest_in_scope, scope),
        **degraded,
    }, scope)


# Memory ids the embedder rejected as input; skipped until restart so one bad row cannot stall the queue.
backfill_rejected: set = set()


def too_big(exc: BaseException) -> bool:
    """A batch the embedder refused or could not finish in time; retrying row by row finds the culprit."""
    return is_input_rejected(exc) or isinstance(exc, httpx.TimeoutException)


async def embed_each(missing: List[Tuple[int, str]]) -> List[Tuple[int, List[float]]]:
    """Embed rows one at a time after a batch failed, setting aside the rows that fail alone."""
    pairs = []
    for mem_id, text in missing:
        try:
            pairs.append((mem_id, (await embedder.embed_passages([text], background=True))[0]))
        except httpx.HTTPError as exc:
            if not too_big(exc):
                raise
            log.warning("embedder rejected memory #%s; skipping it until restart: %r", mem_id, exc)
            backfill_rejected.add(mem_id)
    return pairs


async def backfill_embeddings_once() -> int:
    """Run one iteration of backfilling missing embeddings. Returns count of embeddings updated."""
    if getattr(embedder, "is_circuit_open", False):
        log.debug("Skipping backfill: circuit breaker is open")
        return 0

    try:
        missing: List[Tuple[int, str]] = await asyncio.to_thread(
            db.missing_embeddings, BACKFILL_BATCH_SIZE, tuple(backfill_rejected))
        if not missing:
            return 0

        try:
            embeddings = await embedder.embed_passages([text for _, text in missing], background=True)
            pairs = [(mem_id, emb) for (mem_id, _), emb in zip(missing, embeddings)]
        except httpx.HTTPError as exc:
            if not too_big(exc):
                raise
            pairs = await embed_each(missing)

        for mem_id, emb in pairs:
            await asyncio.to_thread(db.set_embedding, mem_id, emb)
        return len(pairs)
    except CircuitOpenError:
        log.debug("Skipping backfill: circuit breaker is open")
        return 0
    except (httpx.HTTPError, EmbeddingError) as exc:
        log.warning("Embedding backfill iteration failed: %r", exc)
        return 0
    except Exception as exc:
        log.warning("Unexpected error during embedding backfill: %r", exc)
        return 0


async def backfill_loop():
    """Background task running every BACKFILL_INTERVAL to backfill missing embeddings."""
    while True:
        try:
            await backfill_embeddings_once()
        except asyncio.CancelledError:
            break
        except Exception as exc:
            log.warning("Error in background backfill loop: %s", exc)

        try:
            await asyncio.sleep(BACKFILL_INTERVAL)
        except asyncio.CancelledError:
            break


# Initialize MCP Server
mcp = MCPServer("memory-core")

# --- MCP Resources & Tools ---

@mcp.resource("memory://profile")
def resource_profile() -> str:
    """Core profile block and active context"""
    prof = db.get_profile()
    if not prof:
        return "No profile set yet."
    return "\n".join(f"{k}: {v}" for k, v in prof.items())

@mcp.tool()
def memory_profile(key: Optional[str] = None, value: Optional[str] = None) -> Dict[str, str]:
    """Retrieve the core profile (owner, preferences, active_projects), or set one key first.

    active_projects is derived from the last 14 days of memory traffic, so it cannot be set.
    Args:
        key: Profile key to set, such as 'role' or 'timezone'; omit to only read
        value: New value for key (secrets are redacted before storage)
    """
    if key is not None:
        set_profile_entry(key, value)
    return db.get_profile()


def set_profile_entry(key: str, value: Optional[str]) -> None:
    key = key.strip()
    if not key or value is None or not value.strip():
        raise ValueError("profile key and value must both be non-empty")
    if key == DERIVED_PROFILE_KEY:
        raise ValueError(f"{DERIVED_PROFILE_KEY} is derived from recent activity and cannot be set")
    db.set_profile(key[:MAX_PROFILE_KEY_CHARS], value.strip()[:MAX_PROFILE_VALUE_CHARS])

@mcp.tool()
async def memory_recall(
    query: str,
    scope: str = "global",
    kinds: Optional[List[str]] = None,
    k: int = 8,
    include_superseded: bool = False
) -> Dict[str, Any]:
    """Recall relevant facts, episodes, procedures, handoffs, or document chunks.
    Performs hybrid BM25 + Vector search fused with Reciprocal Rank Fusion (RRF),
    then reorders the top candidates with a cross-encoder reranker when one is configured.
    Skips bulk kinds ('skill', 'doc_chunk') unless kinds names them or scope is 'skills-archive'.
    Each result carries age_days; newest_in_scope shows how fresh this scope's memory is.
    When the scope holds no memories of its own, scope_hint names look-alike scopes to retry with.

    Args:
        query: The search query or question
        scope: Target scope ('global', 'project:<name>', 'agent:<name>', or 'all')
        kinds: List of kinds to filter by (e.g. ['fact', 'procedure', 'doc_chunk'])
        k: Maximum number of ranked results to return (default 8)
        include_superseded: Also return retired facts with their retired_reason (correction history)
    """
    if not query.strip():
        return {"results": [], "count": 0}
    
    query, k = redact_secrets(query[:MAX_QUERY_CHARS]), max(1, min(k, MAX_K))
    scope = await asyncio.to_thread(db.resolve_scope, scope)
    # Generate query embedding with task instruction
    q_emb = await embed_query_or_none(query)
    results = await recall_ranked(query, q_emb, k, scope=scope, kinds=kinds,
                                  include_superseded=include_superseded)
    return await with_scope_hint({
        "results": results,
        "count": len(results),
        "scope": scope,
        "newest_in_scope": await asyncio.to_thread(db.newest_in_scope, scope),
        **degraded_flag(q_emb),
    }, scope)

@mcp.tool()
async def memory_remember(
    facts: List[str],
    kind: str = "fact",
    scope: str = "global",
    supersedes: Optional[int] = None,
    tags: Optional[List[str]] = None,
    agent_id: Optional[str] = None,
    source: Optional[str] = None,
    anchors: Optional[List[Anchor]] = None,
    closes_when: Optional[List[CloseCondition]] = None
) -> Dict[str, Any]:
    """Remember one or more atomic, standalone facts, handoffs, or procedures.
    Duplicates at similarity >= 0.90 in the same scope are skipped (not inserted) and reported. Redacts secrets automatically.
    Returns conflict_candidates when active memories in the same scope score 0.62-0.89 similarity so outdated facts can be retired.
    Use kind='handoff' only for unfinished follow-ups that still need action; store merged PR summaries, settled decisions,
    and gotchas as 'fact', 'decision', or 'procedure'. Give a handoff closes_when whenever a merged PR, a landed commit,
    or a file change would finish it, so it retires itself.

    Args:
        facts: List of short standalone sentences (one fact per string)
        kind: Kind of memory ('fact', 'decision', 'procedure', 'episode', 'core', or 'handoff' for unfinished follow-ups only)
        scope: Context scope ('global', 'project:<name>', etc.)
        supersedes: Optional ID of an older fact being replaced
        tags: Optional category tags
        agent_id: Identifier of the agent writing this memory
        source: Where the fact came from (URL, file path, commit, or "user said"), kept as provenance
        anchors: Files the facts describe, as {path, contains?} (path relative to the repo or absolute;
            contains is a substring the file must still hold). The SessionStart hook rechecks them
            locally and auto-verifies the fact while they hold. At most 3.
        closes_when: For kind='handoff' only: conditions that together mean the work is done, each one of
            {pr, repo?} (PR merged; repo is owner/name, default this repo), {commit} (sha is in the default
            branch), or {path, contains?} (file on the default branch, path from the repo root). The
            SessionStart hook retires the handoff once all hold. Each must be false now, and they must cover
            all of the work: omit closes_when if anything would remain, such as a deploy or a manual check.
            Applies to every fact in the call. To add it to an existing handoff, re-save with supersedes. At most 3.
    """
    if not facts:
        return {"saved_ids": [], "near_duplicates": [], "conflict_candidates": [], "count": 0}
    too_long = [i for i, f in enumerate(facts[:MAX_FACTS]) if len(f) > MAX_FACT_CHARS]
    if too_long:
        raise ToolError(f"facts {too_long} exceed {MAX_FACT_CHARS} characters; split them into atomic facts")
    try:
        source_data = remember_source(source, anchors, closes_when, kind)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc

    facts = [redact_secrets(f) for f in facts[:MAX_FACTS]]
    embedding_failed = False
    try:
        embeddings = await embedder.embed_passages(facts)
    except (httpx.HTTPError, EmbeddingError) as exc:
        log.warning("Embedding failed during memory_remember, saving with pending embeddings: %s", exc)
        embeddings = [None] * len(facts)
        embedding_failed = True

    res = await asyncio.to_thread(
        db.remember,
        facts=facts,
        embeddings=embeddings,
        kind=kind,
        scope=scope,
        supersedes=supersedes,
        tags=tags,
        source=source_data,
        created_by=mcp_author(agent_id)
    )
    if embedding_failed:
        res["embedding_pending"] = True
    return with_conflict_hint(res)

@mcp.tool()
def memory_forget(id: int, reason: str = "") -> Dict[str, Any]:
    """Soft-delete an outdated or erroneous memory fact (sets valid_to). Mistakes can be audited.
    
    Args:
        id: Memory fact ID to retire
        reason: Explanation for retiring this fact
    """
    success = db.forget(memory_id=id, reason=reason)
    return {"id": id, "retired": success, "reason": reason}

@mcp.tool()
def memory_verify(id: int, ok: bool = True, note: str = "") -> Dict[str, Any]:
    """Record whether a memory still holds after you checked it against the code or system.
    Call it on items from memory_context_pack's to_verify list, and whenever a recalled fact is confirmed or contradicted.

    Args:
        id: Memory ID you checked
        ok: True if the fact is still correct (stamps verified_at); False retires it
        note: What you checked, or what is true now when ok is False
    """
    return verify_memory(id, ok, note)


def verify_memory(memory_id: int, ok: bool, note: str) -> Dict[str, Any]:
    if ok:
        return {"id": memory_id, "verified": db.verify(memory_id, note)}
    reason = f"failed verification: {note}" if note else "failed verification"
    return {"id": memory_id, "retired": db.forget(memory_id, reason), "reason": reason}


@mcp.tool()
async def memory_search_docs(
    query: str,
    project: Optional[str] = None,
    k: int = 5
) -> Dict[str, Any]:
    """Search ingested document chunks (HANDOVER.md, READMEs, runbooks) by semantic meaning.
    
    Args:
        query: Search query
        project: Optional project filter
        k: Top chunks to return
    """
    if not query.strip():
        return {"results": [], "count": 0}
    query, k = redact_secrets(query[:MAX_QUERY_CHARS]), max(1, min(k, MAX_K))
    q_emb = await embed_query_or_none(query)
    results = await asyncio.to_thread(
        db.search_docs,
        query_embedding=q_emb,
        project=project,
        k=k,
        query=query
    )
    return {"results": results, "count": len(results), **degraded_flag(q_emb)}

@mcp.tool()
def memory_timeline(scope: str = "global", since: Optional[str] = None) -> List[Dict[str, Any]]:
    """Retrieve session episode summaries in chronological order.
    
    Args:
        scope: Scope to filter by ('global' or specific project)
        since: Optional ISO datetime string to filter episodes after a specific time
    """
    try:
        return db.get_timeline(scope=scope, since=since)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc

@mcp.tool()
async def memory_context_pack(
    scope: str = "global",
    query: Optional[str] = None,
    k: int = 8,
    include_global: bool = True,
) -> Dict[str, Any]:
    """One-call session bundle: profile, open_handoffs, top memories, and recent episodes for a scope.
    Call at session start and after context compaction instead of separate profile + recall calls.
    open_handoffs pins active kind='handoff' items for the scope; retire resolved ones with memory_forget.
    more_open_handoffs counts the ones left out; list them with memory_recall(kinds=['handoff']).
    to_verify lists facts unchecked for 30+ days (confirm or retire them with memory_verify).

    Args:
        scope: Target scope ('global', 'project:<name>', or 'all')
        query: Optional task description; ranks memories by relevance instead of recency
        k: Maximum memories to return alongside open_handoffs (default 8)
        include_global: Include 'global' memories alongside a project scope (default True)
    """
    return await build_context_pack(scope, query, k, include_global=include_global)

@mcp.tool()
def memory_delta(since: str, scope: str = "all", limit: int = DEFAULT_DELTA_LIMIT) -> Dict[str, Any]:
    """What changed since a time: memories added and memories retired (with the reason).
    Skips indexed skills and doc chunks. has_more_added / has_more_retired mean the list was cut at limit.

    Args:
        since: ISO 8601 time, e.g. '2026-11-01' or '2026-11-01T08:00:00Z'
        scope: 'all' (default), 'global', or 'project:<name>'
        limit: Maximum rows per list (default 50, max 500)
    """
    try:
        return db.delta(since=since, scope=scope, limit=max(1, min(limit, MAX_DELTA_LIMIT)))
    except ValueError as exc:
        raise ToolError(str(exc)) from exc

@mcp.tool()
def memory_get(ids: List[int]) -> Dict[str, Any]:
    """Full text of memories by id, e.g. the #ids in a startup brief whose lines end in [~N tok].
    Retired memories come back with valid_to and retired_reason set; unknown ids are listed under missing.

    Args:
        ids: Memory ids to fetch (1 to 50)
    """
    if not 1 <= len(ids) <= MAX_GET_IDS:
        raise ToolError(f"ids must hold 1 to {MAX_GET_IDS} memory ids")
    return db.get_many(ids)


# --- REST API & Pydantic Schemas ---

class RememberRequest(BaseModel):
    facts: List[Annotated[str, StringConstraints(max_length=MAX_FACT_CHARS)]] = Field(min_length=1, max_length=MAX_FACTS)
    kind: str = "fact"
    scope: str = "global"
    supersedes: Optional[int] = None
    tags: Optional[List[str]] = None
    source: Optional[Annotated[str, StringConstraints(max_length=MAX_SOURCE_CHARS)]] = None
    anchors: Optional[List[Anchor]] = Field(default=None, max_length=3)
    closes_when: Optional[List[CloseCondition]] = Field(default=None, max_length=3)
    dedup: bool = True

class RecallRequest(BaseModel):
    query: Annotated[str, StringConstraints(max_length=MAX_QUERY_CHARS)]
    scope: Optional[str] = "global"
    kinds: Optional[List[str]] = None
    k: int = Field(8, ge=1, le=MAX_K)
    include_superseded: bool = False
    include_global: bool = True

class ContextPackRequest(BaseModel):
    scope: str = "global"
    query: Optional[Annotated[str, StringConstraints(max_length=MAX_QUERY_CHARS)]] = None
    k: int = Field(8, ge=1, le=MAX_K)
    include_global: bool = True

class ProfileRequest(BaseModel):
    key: str
    value: str

class ScopeMergeRequest(BaseModel):
    source: Annotated[str, StringConstraints(min_length=3, max_length=MAX_SOURCE_CHARS)]
    target: Annotated[str, StringConstraints(min_length=3, max_length=MAX_SOURCE_CHARS)]

class ForgetRequest(BaseModel):
    id: int
    reason: str = ""

class RestoreRequest(BaseModel):
    id: int

MAX_USED_IDS = 100

class InjectedExposure(BaseModel):
    id: Annotated[int, Field(gt=0)]
    channel: Literal["session_start", "prompt_recall", "file_recall", "resume", "unknown"]
    rank: Annotated[int, Field(ge=1, le=1000)]
    at: Optional[AwareDatetime] = None


class UsedRequest(BaseModel):
    ids: Annotated[List[Annotated[int, Field(gt=0)]], Field(max_length=MAX_USED_IDS)]
    injected: Annotated[int, Field(ge=0, le=10_000)]
    session_id: Annotated[str, StringConstraints(max_length=128)] = ""
    injected_ids: Annotated[List[Annotated[int, Field(gt=0)]], Field(max_length=2 * MAX_USED_IDS)] = []
    injected_exposures: Annotated[List[InjectedExposure], Field(max_length=2 * MAX_USED_IDS)] = []
    signal: Annotated[int, Field(ge=1, le=100)] = 1

class VerifyRequest(BaseModel):
    id: int
    ok: bool = True
    note: Annotated[str, StringConstraints(max_length=MAX_SOURCE_CHARS)] = ""

class ReclassifyRequest(BaseModel):
    kind: Literal["fact", "handoff", "decision", "procedure", "episode", "core"]

class ClosesWhenRequest(BaseModel):
    closes_when: List[CloseCondition] = Field(min_length=1, max_length=3)

class SnoozeRequest(BaseModel):
    days: int = Field(7, ge=0, le=90)

class ConflictDismissRequest(BaseModel):
    older_id: Annotated[int, Field(gt=0)]
    newer_id: Annotated[int, Field(gt=0)]

class SkillSourceRequest(BaseModel):
    url: Annotated[str, StringConstraints(max_length=300)]

# Served at exactly /mcp; auth is enforced below, so Host-header rebinding checks are off.
mcp_app = mcp.streamable_http_app(
    streamable_http_path="/mcp",
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    backfill_task = asyncio.create_task(backfill_loop())
    try:
        async with mcp_app.router.lifespan_context(mcp_app):
            yield
    finally:
        backfill_task.cancel()
        try:
            await backfill_task
        except asyncio.CancelledError:
            pass
        await embedder.aclose()
        await reranker.aclose()


app = FastAPI(title="Memory Core API", version="1.0.0", lifespan=lifespan,
              docs_url=None, redoc_url=None, openapi_url=None)


@app.exception_handler(httpx.HTTPError)
@app.exception_handler(EmbeddingError)
async def embedding_unavailable(_: Request, exc: Exception):
    return JSONResponse({"detail": "embedding service unavailable"}, status_code=503)


@app.exception_handler(SupersedeError)
async def supersede_conflict(_: Request, exc: SupersedeError):
    return JSONResponse({"detail": str(exc)}, status_code=409)

# Callers may label automatic traffic (hooks, benchmark runs) so usage stats can tell it apart from deliberate agent calls.
TRAFFIC_SOURCES = {"hook", "eval"}


async def verify_token(authorization: Optional[str] = Header(None),
                       x_memory_source: Optional[str] = Header(None)) -> str:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid Bearer token"
        )
    token = authorization.split(" ")[1]
    if token not in TOKENS:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Unauthorized token"
        )
    current_agent.set(TOKENS[token])
    current_source.set(x_memory_source if x_memory_source in TRAFFIC_SOURCES else "rest")
    return TOKENS[token]

@app.get("/health")
def health():
    """Liveness plus search quality: "degraded" means recall is running on keywords alone."""
    embedding = embedder.status()
    cache_status = getattr(db, "acted_cache_status", None)
    return {"status": "ok" if embedding["ok"] else "degraded", "service": "memory-core",
            "embedder": embedding, "pending_embeddings": db.pending_embeddings(),
            "acted_cache": cache_status() if cache_status else {"boosted_scopes": []}}

@app.get("/api/v1/profile")
def get_profile_api(agent: str = Depends(verify_token)):
    return db.get_profile()

@app.post("/api/v1/profile")
def set_profile_api(req: ProfileRequest, agent: str = Depends(verify_token)):
    try:
        set_profile_entry(req.key, req.value)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return {"status": "ok", "key": req.key}

async def save_facts(facts: List[str], *, kind: str, scope: str, source: Optional[Dict[str, Any]],
                     created_by: str, supersedes: Optional[int] = None,
                     tags: Optional[List[str]] = None, dedup: bool = True) -> Dict[str, Any]:
    """The REST remember path: redact, embed (pending on failure), then store with dedup."""
    facts = [redact_secrets(f) for f in facts]
    embedding_failed = False
    try:
        embeddings = await embedder.embed_passages(facts)
    except (httpx.HTTPError, EmbeddingError) as exc:
        log.warning("Embedding failed during remember_api, saving with pending embeddings: %s", exc)
        embeddings = [None] * len(facts)
        embedding_failed = True

    res = await asyncio.to_thread(
        db.remember,
        facts=facts,
        embeddings=embeddings,
        kind=kind,
        scope=scope,
        supersedes=supersedes,
        tags=tags,
        source=source,
        created_by=created_by,
        dedup=dedup
    )
    if embedding_failed:
        res["embedding_pending"] = True
    return with_conflict_hint(res)


@app.post("/api/v1/remember")
async def remember_api(req: RememberRequest, agent: str = Depends(verify_token)):
    try:
        source = remember_source(req.source, req.anchors, req.closes_when, req.kind)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return await save_facts(req.facts, kind=req.kind, scope=req.scope, source=source,
                            created_by=agent, supersedes=req.supersedes, tags=req.tags, dedup=req.dedup)

@app.post("/api/v1/recall")
async def recall_api(req: RecallRequest, agent: str = Depends(verify_token)):
    deadline = time.perf_counter() + HOOK_RECALL_BUDGET if current_source.get() == "hook" else None
    query = redact_secrets(req.query)
    scope = await asyncio.to_thread(db.resolve_scope, req.scope)
    q_emb = await embed_query_or_none(query)
    results = await recall_ranked(query, q_emb, req.k, deadline, scope=scope, kinds=req.kinds,
                                  include_superseded=req.include_superseded,
                                  include_global=req.include_global)
    return await with_scope_hint({"results": results, "count": len(results), "scope": scope,
                                  "newest_in_scope": await asyncio.to_thread(db.newest_in_scope, scope),
                                  **degraded_flag(q_emb)},
                                 scope)


@app.post("/api/v1/context-pack")
async def context_pack_api(req: ContextPackRequest, agent: str = Depends(verify_token)):
    return await build_context_pack(req.scope, req.query, req.k, include_global=req.include_global)


@app.get("/api/v1/delta")
def delta_api(since: str, scope: str = "all", limit: int = DEFAULT_DELTA_LIMIT,
              agent: str = Depends(verify_token)):
    try:
        return db.delta(since=since, scope=scope, limit=max(1, min(limit, MAX_DELTA_LIMIT)))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

@app.get("/api/v1/changes")
def changes_api(days: int = CHANGES_DAYS, agent: str = Depends(verify_token)):
    return db.changes(days=min(max(days, 1), MAX_CHANGES_DAYS))


@app.post("/api/v1/restore")
def restore_api(req: RestoreRequest, agent: str = Depends(verify_token)):
    was = db.restore(req.id)
    if was is None:
        raise HTTPException(status_code=404, detail=f"memory #{req.id} is missing or not retired")
    return {"id": req.id, "restored": True, "was": was}


@app.post("/api/v1/used")
def used_api(req: UsedRequest, agent: str = Depends(verify_token)):
    """Record the memories a session acted on after they were injected into its context."""
    return {"logged": db.log_use(sorted(set(req.ids)), injected=req.injected, session_id=req.session_id,
                                 injected_ids=sorted(set(req.injected_ids)),
                                 injected_exposures=[e.model_dump(mode="json", exclude_none=True) for e in req.injected_exposures],
                                 signal=req.signal)}


@app.post("/api/v1/forget")
def forget_api(req: ForgetRequest, agent: str = Depends(verify_token)):
    res = db.forget(req.id, req.reason)
    return {"id": req.id, "retired": res}

@app.post("/api/v1/scopes/merge")
def merge_scopes_api(req: ScopeMergeRequest, agent: str = Depends(verify_token)):
    try:
        moved = db.merge_scope(req.source, req.target)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"source": req.source.strip(), "target": req.target.strip(), "moved": moved}

@app.post("/api/v1/verify")
def verify_api(req: VerifyRequest, agent: str = Depends(verify_token)):
    return verify_memory(req.id, req.ok, req.note)


@app.post("/api/v1/memory/{memory_id}/kind")
def reclassify_api(memory_id: int, req: ReclassifyRequest, agent: str = Depends(verify_token)):
    try:
        out = db.reclassify(memory_id, req.kind)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if out is None:
        raise HTTPException(status_code=404, detail=f"memory #{memory_id} is missing or retired")
    return out

@app.post("/api/v1/memory/{memory_id}/closes-when")
def closes_when_api(memory_id: int, req: ClosesWhenRequest, agent: str = Depends(verify_token)):
    """Attach the conditions the caller saw, so a newer suggestion can never slip in unseen."""
    try:
        out = db.attach_closes_when(memory_id, [c.model_dump(exclude_none=True) for c in req.closes_when])
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if out is None:
        raise HTTPException(status_code=404, detail=f"memory #{memory_id} is missing or retired")
    return out

@app.post("/api/v1/memory/{memory_id}/snooze")
def snooze_api(memory_id: int, req: SnoozeRequest, agent: str = Depends(verify_token)):
    try:
        out = db.snooze_handoff(memory_id, req.days)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if out is None:
        raise HTTPException(status_code=404, detail=f"memory #{memory_id} is missing or retired")
    return out

@app.get("/api/v1/handoffs/review")
def review_api(agent: str = Depends(verify_token)):
    return db.review_queue()

@app.post("/api/v1/conflicts/dismiss")
def dismiss_conflict_api(req: ConflictDismissRequest, agent: str = Depends(verify_token)):
    try:
        db.dismiss_conflict(req.older_id, req.newer_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"dismissed": True, "older_id": min(req.older_id, req.newer_id),
            "newer_id": max(req.older_id, req.newer_id)}

@app.get("/api/v1/anchors")
def anchors_api(scope: str, path: str, limit: int = 5, agent: str = Depends(verify_token)):
    resolved = db.resolve_scope(scope)
    norm = normalize_anchor_path(path)
    muted = db.muted_ids() if (current_source.get() == "hook" and hasattr(db, "muted_ids")) else ()
    results = db.by_anchor(resolved, norm, limit=min(max(limit, 1), 20), exclude_ids=muted)
    return {"scope": resolved, "path": norm, "results": results, "count": len(results)}

@app.get("/api/v1/browse")
def browse_api(scope: Optional[str] = None, kind: Optional[str] = None, state: str = "active",
               q: Optional[str] = None, limit: int = 25, offset: int = 0, agent: str = Depends(verify_token)):
    page = db.browse(scope=db.resolve_scope(scope), kind=kind, state=state, q=q, limit=min(max(limit, 1), 200), offset=max(offset, 0))
    hits = db.hit_map()
    acted = db.acted_map() if hasattr(db, "acted_map") else {}
    snoozed = db.snoozed_handoffs() if hasattr(db, "snoozed_handoffs") else {}
    muted = db.muted_ids() if hasattr(db, "muted_ids") else set()
    for item in page["items"]:
        item["muted"] = item["id"] in muted
        item["snoozed_until"] = snoozed.get(item["id"])
        item.update(hits.get(item["id"], {"hits": 0, "last_recalled": None}))
        item.update(acted.get(item["id"], {"injected": 0, "used": 0}))
        item["acted_rate"] = round(item["used"] / item["injected"], 4) if item["injected"] else None
    return page


@app.get("/api/v1/stats")
def stats_api(agent: str = Depends(verify_token)):
    return db.stats()


@app.get("/api/v1/usage")
def usage_api(days: int = 30, agent: str = Depends(verify_token)):
    return db.usage_stats(days=min(max(days, 1), 365))


@app.get("/api/v1/events")
def events_api(type: Optional[str] = None, agent_name: Optional[str] = None, limit: int = 50, offset: int = 0,
               agent: str = Depends(verify_token)):
    return db.events(type_=type, agent=agent_name, limit=min(max(limit, 1), 200), offset=max(offset, 0))


@app.get("/api/v1/memory/{memory_id}")
def memory_api(memory_id: int, agent: str = Depends(verify_token)):
    detail = db.memory_detail(memory_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="Memory not found")
    return detail


# --- Skill sources (GitHub repos indexed as archived skills) ---

def _skill_error(exc: Exception) -> HTTPException:
    if isinstance(exc, ValueError):
        return HTTPException(status_code=400, detail=str(exc))
    if isinstance(exc, skills.SourceNotFound):
        return HTTPException(status_code=404, detail=f"skill source not found: {exc}")
    return HTTPException(status_code=502, detail=str(exc))


SKILL_ERRORS = (ValueError, skills.SourceNotFound, skills.SkillSourceError)


@app.get("/api/v1/skills/sources")
def skill_sources_api(agent: str = Depends(verify_token)):
    return {"sources": skills.list_sources(db)}


@app.post("/api/v1/skills/sources")
async def add_skill_source_api(req: SkillSourceRequest, agent: str = Depends(verify_token)):
    try:
        return await skills.add_source(db, embedder, req.url, agent)
    except SKILL_ERRORS as exc:
        raise _skill_error(exc)


@app.post("/api/v1/skills/sources/{slug}/update")
async def update_skill_source_api(slug: str, agent: str = Depends(verify_token)):
    try:
        return await skills.update_source(db, embedder, slug, agent)
    except SKILL_ERRORS as exc:
        raise _skill_error(exc)


@app.delete("/api/v1/skills/sources/{slug}")
async def remove_skill_source_api(slug: str, agent: str = Depends(verify_token)):
    try:
        return await skills.remove_source(db, slug)
    except SKILL_ERRORS as exc:
        raise _skill_error(exc)


@app.get("/api/v1/skills/bundle")
async def skill_bundle_api(path: str, agent: str = Depends(verify_token)):
    """A .tar.gz of one skill folder; extract it into ~/.cache/memory-core/skills."""
    try:
        skill_dir = skills.resolve_skill_dir(path)
    except SKILL_ERRORS as exc:
        raise _skill_error(exc)
    out = await asyncio.to_thread(skills.build_bundle, skill_dir)
    return FileResponse(out, media_type="application/gzip", filename="skill.tar.gz",
                        background=BackgroundTask(os.unlink, out))

# Public shell; every data call from the page still needs a Bearer token.
@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard():
    return (Path(__file__).parent / "dashboard.html").read_text()


def bearer_guarded(inner):
    """ASGI wrapper that rejects requests without a valid Bearer token."""
    async def asgi(scope, receive, send):
        if scope["type"] == "http":
            headers = dict(scope["headers"])
            auth = headers.get(b"authorization", b"").decode()
            token = auth[7:] if auth.startswith("Bearer ") else None
            if not token:
                import urllib.parse
                qs = urllib.parse.parse_qs(scope.get("query_string", b"").decode())
                token = qs.get("token", [None])[0]
            if not (token and token in TOKENS):
                resp = JSONResponse({"detail": "Missing or invalid Bearer token"}, status_code=401)
                await resp(scope, receive, send)
                return
            current_agent.set(TOKENS[token])
            current_source.set("mcp")
        await inner(scope, receive, send)
    return asgi


# Mounted last so the REST routes above take precedence; MCP lives at /mcp.
app.mount("/", bearer_guarded(mcp_app))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host=HOST, port=PORT, reload=False)
