import asyncio
from typing import Annotated, List, Literal, Optional, Dict, Any, Tuple
from contextlib import asynccontextmanager
from fastapi import FastAPI, Header, HTTPException, Request, Depends, status
from fastapi.responses import JSONResponse, HTMLResponse, Response, FileResponse
from starlette.background import BackgroundTask
from pathlib import Path
import logging
import re
import httpx
from pydantic import BaseModel, Field, StringConstraints
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings

from config import HOST, PORT, TOKENS
from embedder import EmbedderClient, EmbeddingError, CircuitOpenError, is_input_rejected
from reranker import RerankerClient, RerankError, RERANK_CANDIDATES
from database import BULK_KINDS, redact_secrets, SupersedeError
from usage import LoggedDatabase, current_agent, current_source
import os
import capture
import skills

MAX_FACTS, MAX_FACT_CHARS, MAX_K, MAX_QUERY_CHARS = 100, 20000, 50, 2000
MAX_SOURCE_CHARS = 500
PACK_EPISODES = 5
PACK_TO_VERIFY = 3
PACK_INBOX = 3
BACKFILL_INTERVAL = 60.0
BACKFILL_BATCH_SIZE = 32
DEFAULT_DELTA_LIMIT, MAX_DELTA_LIMIT = 50, 500

# Initialize embedder & DB
embedder = EmbedderClient()
reranker = RerankerClient()
extractor = capture.ExtractorClient()
db = LoggedDatabase()
skills.ensure_schema(db)
capture.ensure_schema(db)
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
        log.warning("embedding unavailable, recall degraded to BM25-only: %s", exc)
        return None


async def recall_ranked(query: str, q_emb: Optional[List[float]], k: int, **filters: Any) -> List[Dict[str, Any]]:
    """Hybrid recall, reordered by the cross-encoder reranker when it is configured and healthy.

    Falls back to the fused RRF order when the reranker is off or fails."""
    if not reranker.enabled:
        return await asyncio.to_thread(db.recall, query=query, query_embedding=q_emb, k=k, **filters)
    candidates = await asyncio.to_thread(db.recall, query=query, query_embedding=q_emb,
                                         k=max(k, RERANK_CANDIDATES), **filters)
    try:
        ranked = await reranker.rerank(query, [c["content"] for c in candidates])
    except RerankError as exc:
        log.warning("rerank unavailable, keeping RRF order: %s", exc)
        return candidates[:k]
    return [{**candidates[i], "rerank_score": round(score, 4)} for i, score in ranked[:k]]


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


async def build_context_pack(scope: str, query: Optional[str], k: int) -> Dict[str, Any]:
    """Profile, recent episodes, and the top memories for a scope in one bounded call."""
    k = max(1, min(k, MAX_K))
    if query and query.strip():
        query = redact_secrets(query[:MAX_QUERY_CHARS])
        q_emb = await embed_query_or_none(query)
        memories = await recall_ranked(query, q_emb, k, scope=scope, exclude_kinds=BULK_KINDS)
    else:
        memories = await asyncio.to_thread(db.recent, scope, None, k)
    episodes = await asyncio.to_thread(db.recent, scope, ["episode"], PACK_EPISODES)
    return await with_scope_hint({
        "scope": scope,
        "profile": await asyncio.to_thread(db.get_profile),
        "memories": memories,
        "recent_episodes": episodes,
        "to_verify": await asyncio.to_thread(db.needs_check, scope, PACK_TO_VERIFY),
        "inbox": await asyncio.to_thread(capture.inbox_summary, db, scope, PACK_INBOX),
        "newest_in_scope": await asyncio.to_thread(db.newest_in_scope, scope),
    }, scope)


# Memory ids the embedder rejected as input; skipped until restart so one bad row cannot stall the queue.
backfill_rejected: set = set()


async def embed_each(missing: List[Tuple[int, str]]) -> List[Tuple[int, List[float]]]:
    """Embed rows one at a time after a batch was rejected, setting aside the rows that fail alone."""
    pairs = []
    for mem_id, text in missing:
        try:
            pairs.append((mem_id, (await embedder.embed_passages([text]))[0]))
        except httpx.HTTPStatusError as exc:
            if not is_input_rejected(exc):
                raise
            log.warning("embedder rejected memory #%s; skipping it until restart: %s", mem_id, exc)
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
            embeddings = await embedder.embed_passages([text for _, text in missing])
            pairs = [(mem_id, emb) for (mem_id, _), emb in zip(missing, embeddings)]
        except httpx.HTTPStatusError as exc:
            if not is_input_rejected(exc):
                raise
            pairs = await embed_each(missing)

        for mem_id, emb in pairs:
            await asyncio.to_thread(db.set_embedding, mem_id, emb)
        return len(pairs)
    except CircuitOpenError:
        log.debug("Skipping backfill: circuit breaker is open")
        return 0
    except (httpx.HTTPError, EmbeddingError) as exc:
        log.warning("Embedding backfill iteration failed: %s", exc)
        return 0
    except Exception as exc:
        log.warning("Unexpected error during embedding backfill: %s", exc)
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
def memory_profile() -> Dict[str, str]:
    """Retrieve the core profile, preferences, and active project settings."""
    return db.get_profile()

@mcp.tool()
async def memory_recall(
    query: str,
    scope: str = "global",
    kinds: Optional[List[str]] = None,
    k: int = 8,
    include_superseded: bool = False
) -> Dict[str, Any]:
    """Recall relevant facts, episodes, procedures, or document chunks.
    Performs hybrid BM25 + Vector search fused with Reciprocal Rank Fusion (RRF),
    then reorders the top candidates with a cross-encoder reranker when one is configured.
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
    # Generate query embedding with task instruction
    q_emb = await embed_query_or_none(query)
    results = await recall_ranked(query, q_emb, k, scope=scope, kinds=kinds,
                                  include_superseded=include_superseded)
    return await with_scope_hint({
        "results": results,
        "count": len(results),
        "scope": scope,
        "newest_in_scope": await asyncio.to_thread(db.newest_in_scope, scope)
    }, scope)

@mcp.tool()
async def memory_remember(
    facts: List[str],
    kind: str = "fact",
    scope: str = "global",
    supersedes: Optional[int] = None,
    tags: Optional[List[str]] = None,
    agent_id: Optional[str] = None,
    source: Optional[str] = None
) -> Dict[str, Any]:
    """Remember one or more atomic, standalone facts or procedures.
    Duplicates at similarity >= 0.90 in the same scope are skipped (not inserted) and reported. Redacts secrets automatically.
    
    Args:
        facts: List of short standalone sentences (one fact per string)
        kind: Kind of memory ('fact', 'procedure', 'episode', 'core')
        scope: Context scope ('global', 'project:<name>', etc.)
        supersedes: Optional ID of an older fact being replaced
        tags: Optional category tags
        agent_id: Identifier of the agent writing this memory
        source: Where the fact came from (URL, file path, commit, or "user said"), kept as provenance
    """
    if not facts:
        return {"saved_ids": [], "near_duplicates": [], "count": 0}
    too_long = [i for i, f in enumerate(facts[:MAX_FACTS]) if len(f) > MAX_FACT_CHARS]
    if too_long:
        raise ToolError(f"facts {too_long} exceed {MAX_FACT_CHARS} characters; split them into atomic facts")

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
        source=source_ref(source),
        created_by=mcp_author(agent_id)
    )
    if embedding_failed:
        res["embedding_pending"] = True
    return res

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
        return {"id": memory_id, "verified": db.verify(memory_id)}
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
    return {"results": results, "count": len(results)}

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
    k: int = 8
) -> Dict[str, Any]:
    """One-call session bundle: profile, top memories, and recent episodes for a scope.
    Call at session start and after context compaction instead of separate profile + recall calls.
    to_verify lists facts unchecked for 30+ days (confirm or retire them with memory_verify);
    inbox counts auto-captured facts waiting for the user's review (see memory_inbox).

    Args:
        scope: Target scope ('global', 'project:<name>', or 'all'); global memories are always included
        query: Optional task description; ranks memories by relevance instead of recency
        k: Maximum memories to return (default 8)
    """
    return await build_context_pack(scope, query, k)

@mcp.tool()
async def memory_inbox(
    action: Literal["list", "approve", "reject"] = "list",
    id: Optional[int] = None,
    content: Optional[str] = None,
    scope: Optional[str] = None,
    limit: int = capture.DEFAULT_LIST_LIMIT,
) -> Dict[str, Any]:
    """Review facts that auto-capture proposed from past sessions. They never reach recall until approved.
    Show the pending facts to the user and let them decide. Approve or reject only what the user
    confirmed in this conversation; never decide on your own judgment.

    Args:
        action: 'list' pending proposals (newest first), or 'approve' / 'reject' the proposal with this id
        id: Proposal ID, required for approve and reject
        content: Corrected wording to save instead of the proposal's own text (approve only)
        scope: Exact scope to list, e.g. 'project:memory-core'; omit to list every scope
        limit: Maximum proposals to list (default 50, max 200)
    """
    if action == "list":
        items = await asyncio.to_thread(capture.list_proposals, db, "pending", scope, limit)
        return {"items": items, "count": len(items)}
    if id is None:
        raise ToolError(f"{action} needs the proposal id")
    if content is not None and len(content) > MAX_FACT_CHARS:
        raise ToolError(f"content exceeds {MAX_FACT_CHARS} characters")
    try:
        if action == "reject":
            return await capture.reject(db, id)
        return await capture.approve(db, id, content, approval_saver(mcp_author(None)))
    except capture.ProposalNotFound as exc:
        raise ToolError(f"proposal #{id} not found") from exc
    except (capture.ProposalConflict, ValueError) as exc:
        raise ToolError(str(exc)) from exc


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


# --- REST API & Pydantic Schemas ---

class RememberRequest(BaseModel):
    facts: List[Annotated[str, StringConstraints(max_length=MAX_FACT_CHARS)]] = Field(min_length=1, max_length=MAX_FACTS)
    kind: str = "fact"
    scope: str = "global"
    supersedes: Optional[int] = None
    tags: Optional[List[str]] = None
    source: Optional[Annotated[str, StringConstraints(max_length=MAX_SOURCE_CHARS)]] = None

class RecallRequest(BaseModel):
    query: Annotated[str, StringConstraints(max_length=MAX_QUERY_CHARS)]
    scope: Optional[str] = "global"
    kinds: Optional[List[str]] = None
    k: int = Field(8, ge=1, le=MAX_K)
    include_superseded: bool = False

class ContextPackRequest(BaseModel):
    scope: str = "global"
    query: Optional[Annotated[str, StringConstraints(max_length=MAX_QUERY_CHARS)]] = None
    k: int = Field(8, ge=1, le=MAX_K)

class ProfileRequest(BaseModel):
    key: str
    value: str

class ForgetRequest(BaseModel):
    id: int
    reason: str = ""

class VerifyRequest(BaseModel):
    id: int
    ok: bool = True
    note: Annotated[str, StringConstraints(max_length=MAX_SOURCE_CHARS)] = ""

class SkillSourceRequest(BaseModel):
    url: Annotated[str, StringConstraints(max_length=300)]

class ProposeRequest(BaseModel):
    scope: Annotated[str, StringConstraints(min_length=1, max_length=MAX_SOURCE_CHARS)]
    text: Annotated[str, StringConstraints(min_length=1, max_length=capture.MAX_DIGEST_CHARS)]
    session_id: Optional[Annotated[str, StringConstraints(max_length=MAX_SOURCE_CHARS)]] = None

class ApproveRequest(BaseModel):
    content: Optional[Annotated[str, StringConstraints(max_length=MAX_FACT_CHARS)]] = None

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
        await extractor.aclose()


app = FastAPI(title="Memory Core API", version="1.0.0", lifespan=lifespan,
              docs_url=None, redoc_url=None, openapi_url=None)


@app.exception_handler(httpx.HTTPError)
@app.exception_handler(EmbeddingError)
async def embedding_unavailable(_: Request, exc: Exception):
    return JSONResponse({"detail": "embedding service unavailable"}, status_code=503)


@app.exception_handler(SupersedeError)
async def supersede_conflict(_: Request, exc: SupersedeError):
    return JSONResponse({"detail": str(exc)}, status_code=409)

async def verify_token(authorization: Optional[str] = Header(None)) -> str:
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
    current_source.set("rest")
    return TOKENS[token]

@app.get("/health")
def health():
    return {"status": "ok", "service": "memory-core"}

@app.get("/api/v1/profile")
def get_profile_api(agent: str = Depends(verify_token)):
    return db.get_profile()

@app.post("/api/v1/profile")
def set_profile_api(req: ProfileRequest, agent: str = Depends(verify_token)):
    db.set_profile(req.key, req.value)
    return {"status": "ok", "key": req.key}

async def save_facts(facts: List[str], *, kind: str, scope: str, source: Optional[Dict[str, Any]],
                     created_by: str, supersedes: Optional[int] = None,
                     tags: Optional[List[str]] = None) -> Dict[str, Any]:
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
        created_by=created_by
    )
    if embedding_failed:
        res["embedding_pending"] = True
    return res


@app.post("/api/v1/remember")
async def remember_api(req: RememberRequest, agent: str = Depends(verify_token)):
    return await save_facts(req.facts, kind=req.kind, scope=req.scope, source=source_ref(req.source),
                            created_by=agent, supersedes=req.supersedes, tags=req.tags)

@app.post("/api/v1/recall")
async def recall_api(req: RecallRequest, agent: str = Depends(verify_token)):
    query = redact_secrets(req.query)
    q_emb = await embed_query_or_none(query)
    results = await recall_ranked(query, q_emb, req.k, scope=req.scope, kinds=req.kinds,
                                  include_superseded=req.include_superseded)
    return await with_scope_hint({"results": results, "count": len(results),
                                  "newest_in_scope": await asyncio.to_thread(db.newest_in_scope, req.scope)},
                                 req.scope)


@app.post("/api/v1/context-pack")
async def context_pack_api(req: ContextPackRequest, agent: str = Depends(verify_token)):
    return await build_context_pack(req.scope, req.query, req.k)


@app.get("/api/v1/delta")
def delta_api(since: str, scope: str = "all", limit: int = DEFAULT_DELTA_LIMIT,
              agent: str = Depends(verify_token)):
    try:
        return db.delta(since=since, scope=scope, limit=max(1, min(limit, MAX_DELTA_LIMIT)))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

@app.post("/api/v1/forget")
def forget_api(req: ForgetRequest, agent: str = Depends(verify_token)):
    res = db.forget(req.id, req.reason)
    return {"id": req.id, "retired": res}

@app.post("/api/v1/verify")
def verify_api(req: VerifyRequest, agent: str = Depends(verify_token)):
    return verify_memory(req.id, req.ok, req.note)

@app.get("/api/v1/browse")
def browse_api(scope: Optional[str] = None, kind: Optional[str] = None, state: str = "active",
               q: Optional[str] = None, limit: int = 25, offset: int = 0, agent: str = Depends(verify_token)):
    page = db.browse(scope=scope, kind=kind, state=state, q=q, limit=min(max(limit, 1), 200), offset=max(offset, 0))
    hits = db.hit_map()
    for item in page["items"]:
        item.update(hits.get(item["id"], {"hits": 0, "last_recalled": None}))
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


# --- Auto-capture inbox (LLM-proposed facts awaiting human review) ---

def _proposal_error(exc: Exception) -> HTTPException:
    if isinstance(exc, capture.ProposalNotFound):
        return HTTPException(status_code=404, detail="Proposal not found")
    if isinstance(exc, capture.ProposalConflict):
        return HTTPException(status_code=409, detail=str(exc))
    return HTTPException(status_code=400, detail=str(exc))


PROPOSAL_ERRORS = (capture.ProposalNotFound, capture.ProposalConflict, ValueError)


@app.post("/api/v1/propose")
async def propose_api(req: ProposeRequest, agent: str = Depends(verify_token)):
    if not extractor.enabled:
        raise HTTPException(status_code=503,
                            detail="auto-capture is off: set OPENROUTER_API_KEY on the server to enable fact extraction")
    # Shielded so a client that times out (the SessionEnd hook) cannot cancel extraction halfway.
    task = asyncio.create_task(capture.propose(db, extractor, embedder, req.scope.strip(), req.text,
                                               req.session_id, agent))
    try:
        return await asyncio.shield(task)
    except capture.ExtractError as exc:
        log.warning("fact extraction failed: %s", exc)
        raise HTTPException(status_code=502, detail=f"fact extraction failed: {exc}")


@app.get("/api/v1/proposals")
def proposals_api(status: Literal["pending", "approved", "rejected"] = "pending", scope: Optional[str] = None,
                  limit: int = capture.DEFAULT_LIST_LIMIT, agent: str = Depends(verify_token)):
    return {"items": capture.list_proposals(db, status=status, scope=scope, limit=limit)}


def approval_saver(agent: str) -> capture.SaveFacts:
    """The save step for an approved proposal: the normal remember path, credited to the approving agent."""
    async def save(facts: List[str], scope: str, source: Dict[str, Any]) -> Dict[str, Any]:
        return await save_facts(facts, kind=capture.APPROVED_KIND, scope=scope, source=source, created_by=agent)
    return save


@app.post("/api/v1/proposals/{proposal_id}/approve")
async def approve_proposal_api(proposal_id: int, req: Optional[ApproveRequest] = None,
                               agent: str = Depends(verify_token)):
    try:
        return await capture.approve(db, proposal_id, req.content if req else None, approval_saver(agent))
    except PROPOSAL_ERRORS as exc:
        raise _proposal_error(exc)


@app.post("/api/v1/proposals/{proposal_id}/reject")
async def reject_proposal_api(proposal_id: int, agent: str = Depends(verify_token)):
    try:
        return await capture.reject(db, proposal_id)
    except PROPOSAL_ERRORS as exc:
        raise _proposal_error(exc)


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
