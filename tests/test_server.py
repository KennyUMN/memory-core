import asyncio
import os
import time
from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple
import pytest
import httpx
from httpx import ASGITransport

_test_db_path = Path("/tmp/test_server_init.db")
import config
config.DB_PATH = _test_db_path
import database
database.DB_PATH = _test_db_path
database.MemoryDatabase.__init__.__defaults__ = (_test_db_path,)

import server
from server import (
    app,
    memory_remember,
    memory_recall,
    backfill_embeddings_once,
    backfill_loop,
    BACKFILL_INTERVAL,
)
from embedder import EmbeddingError, CircuitOpenError
from usage import current_agent, current_source

pytestmark = pytest.mark.asyncio

VALID_TOKEN = "replace-with-a-long-random-token-for-claude-code"
AUTH_HEADER = {"Authorization": f"Bearer {VALID_TOKEN}"}


class FakeDatabase:
    def __init__(self):
        self.memories: List[Dict[str, Any]] = []
        self.remember_calls: List[Dict[str, Any]] = []
        self.recall_calls: List[Dict[str, Any]] = []
        self.search_docs_calls: List[Dict[str, Any]] = []
        self.set_embedding_calls: List[Tuple[int, List[float]]] = []
        self.missing: List[Tuple[int, str]] = []
        self.profiles: Dict[str, str] = {}
        self.forget_calls: List[Tuple[int, str]] = []
        self.verify_notes: List[Tuple[int, str]] = []

    def newest_in_scope(self, scope: Optional[str] = None) -> Optional[str]:
        return None

    def scope_hint(self, scope: Optional[str] = None) -> Optional[Dict[str, Any]]:
        return None

    def resolve_scope(self, scope: Optional[str]) -> Optional[str]:
        return scope

    def remember(
        self,
        facts: List[str],
        embeddings: List[Optional[List[float]]],
        kind: str = "fact",
        scope: str = "global",
        supersedes: Optional[int] = None,
        tags: Optional[List[str]] = None,
        source: Optional[Dict[str, Any]] = None,
        created_by: str = "system",
        duplicate_threshold: float = 0.90,
        dedup: bool = True
    ) -> Dict[str, Any]:
        self.remember_calls.append({
            "facts": facts,
            "embeddings": embeddings,
            "kind": kind,
            "scope": scope,
            "supersedes": supersedes,
            "tags": tags,
            "source": source,
            "created_by": created_by,
            "current_agent": current_agent.get(),
            "current_source": current_source.get(),
        })
        saved_ids = []
        pending_ids = []
        for fact, emb in zip(facts, embeddings):
            new_id = len(self.memories) + 1
            saved_ids.append(new_id)
            if emb is None:
                pending_ids.append(new_id)
            self.memories.append({"id": new_id, "content": fact, "embedding": emb})

        return {
            "saved_ids": saved_ids,
            "near_duplicates": [],
            "conflict_candidates": [],
            "skipped": [],
            "count": len(saved_ids),
            "pending_embedding_ids": pending_ids,
        }

    def recall(
        self,
        query: str,
        query_embedding: Optional[List[float]],
        scope: str = "global",
        kinds: Optional[List[str]] = None,
        k: int = 8,
        include_superseded: bool = False,
        exclude_kinds: Optional[Tuple[str, ...]] = None,
        include_global: bool = True,
    ) -> List[Dict[str, Any]]:
        self.recall_calls.append({
            "query": query,
            "query_embedding": query_embedding,
            "scope": scope,
            "kinds": kinds,
            "k": k,
            "exclude_kinds": exclude_kinds,
            "include_global": include_global,
            "current_agent": current_agent.get(),
            "current_source": current_source.get(),
        })
        return [{"id": 1, "content": "recalled fact", "rrf_score": 0.8}]

    def recall_candidates(self, query, query_embedding, scope="global", kinds=None, k=8,
                          include_superseded=False, exclude_kinds=None, include_global=True):
        """Candidate pool for the reranked path; records the call like recall() does."""
        self.recall_calls.append({
            "query": query,
            "query_embedding": query_embedding,
            "scope": scope,
            "kinds": kinds,
            "k": k,
            "exclude_kinds": exclude_kinds,
            "include_global": include_global,
            "current_agent": current_agent.get(),
            "current_source": current_source.get(),
        })
        return [{"id": 1, "content": "recalled fact", "rrf_score": 0.8}]

    def log_recall(self, results, **kwargs):
        self.logged_recall = {"results": results, **kwargs}

    def acted_cache_status(self) -> Dict[str, Any]:
        return {"boosted_scopes": ["project:x"], "boosted_rates": {"project:x": 0.77},
                "nearest_miss": {"injections": {"scope": "project:y", "detail": "18/20 injections"},
                                 "rate": {"scope": "project:z", "detail": "0.58 acted rate"}},
                "rates_cached_at": "2026-12-07T00:00:00+00:00",
                "newest_used_at": "2026-12-07T00:00:00+00:00"}

    def search_docs(
        self,
        query_embedding: Optional[List[float]],
        project: Optional[str] = None,
        k: int = 5,
        query: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        self.search_docs_calls.append({
            "query": query,
            "query_embedding": query_embedding,
            "project": project,
            "k": k,
        })
        return [{"id": 10, "content": "chunk text"}]

    def pending_embeddings(self) -> int:
        return len(self.missing)

    def missing_embeddings(self, limit: int = 32, exclude_ids=()) -> List[Tuple[int, str]]:
        return [m for m in self.missing if m[0] not in exclude_ids][:limit]

    def set_embedding(self, memory_id: int, embedding: List[float]) -> None:
        self.set_embedding_calls.append((memory_id, embedding))
        for mem in self.memories:
            if mem["id"] == memory_id:
                mem["embedding"] = embedding

    def get_profile(self) -> Dict[str, str]:
        return self.profiles

    def set_profile(self, key: str, value: str) -> None:
        self.profiles[key] = value

    def forget(self, memory_id: int, reason: str = "") -> bool:
        self.forget_calls.append((memory_id, reason))
        return True

    def verify(self, memory_id: int, note: str = "") -> bool:
        self.verify_notes.append((memory_id, note))
        return True


@pytest.fixture
def fake_db(monkeypatch):
    db = FakeDatabase()
    monkeypatch.setattr(server, "db", db)
    # Tests must not depend on a developer's OPENROUTER_API_KEY: reranked-path tests opt in.
    monkeypatch.setattr(server.reranker, "api_key", "")
    return db


async def test_remember_api_when_embedder_fails_returns_200_and_embedding_pending(fake_db, monkeypatch):
    async def mock_embed_fail(texts):
        raise httpx.ConnectError("Connection to embedding service failed")

    monkeypatch.setattr(server.embedder, "embed_passages", mock_embed_fail)

    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/remember",
            json={"facts": ["Fact 1", "Fact 2"], "kind": "fact", "scope": "project:test"},
            headers=AUTH_HEADER,
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["embedding_pending"] is True
    assert data["saved_ids"] == [1, 2]
    assert data["pending_embedding_ids"] == [1, 2]

    # Verify db was called with embeddings=[None, None]
    assert len(fake_db.remember_calls) == 1
    assert fake_db.remember_calls[0]["embeddings"] == [None, None]
    assert fake_db.remember_calls[0]["facts"] == ["Fact 1", "Fact 2"]


async def test_remember_api_when_embedder_succeeds(fake_db, monkeypatch):
    dummy_vecs = [[0.1] * 1024, [0.2] * 1024]

    async def mock_embed_success(texts):
        return dummy_vecs

    monkeypatch.setattr(server.embedder, "embed_passages", mock_embed_success)

    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/remember",
            json={"facts": ["Fact A", "Fact B"]},
            headers=AUTH_HEADER,
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["saved_ids"] == [1, 2]
    assert data.get("embedding_pending") is None or data.get("embedding_pending") is False
    assert fake_db.remember_calls[0]["embeddings"] == dummy_vecs


async def test_remember_api_stores_anchors_in_source(fake_db, monkeypatch):
    monkeypatch.setattr(server.embedder, "embed_passages", lambda texts: asyncio.sleep(0, [[0.1] * 1024]))

    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/remember",
            json={"facts": ["memory-core runs on port 8420"], "scope": "project:test",
                  "source": "config.py", "anchors": [{"path": "config.py", "contains": "8420"}]},
            headers=AUTH_HEADER,
        )
    assert resp.status_code == 200
    assert fake_db.remember_calls[-1]["source"] == {
        "ref": "config.py", "anchors": [{"path": "config.py", "contains": "8420"}]}

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/remember",
            json={"facts": ["bad anchor fact"], "anchors": [{"path": "a.py"}, {"path": "b.py"},
                                                             {"path": "c.py"}, {"path": "d.py"}]},
            headers=AUTH_HEADER,
        )
    assert resp.status_code == 422


async def test_verify_api_passes_the_note_through(fake_db):
    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post("/api/v1/verify",
                                 json={"id": 7, "ok": True, "note": "anchor check passed"},
                                 headers=AUTH_HEADER)
    assert resp.status_code == 200 and resp.json()["verified"] is True
    assert fake_db.verify_notes == [(7, "anchor check passed")]


async def test_mcp_memory_remember_when_embedder_fails(fake_db, monkeypatch):
    async def mock_embed_fail(texts):
        raise CircuitOpenError("Circuit open")

    monkeypatch.setattr(server.embedder, "embed_passages", mock_embed_fail)

    res = await memory_remember(facts=["Stand alone fact"], scope="global")
    assert res["embedding_pending"] is True
    assert res["saved_ids"] == [1]
    assert res["pending_embedding_ids"] == [1]
    assert fake_db.remember_calls[0]["embeddings"] == [None]


async def test_backfill_embeddings_once_fills_missing(fake_db, monkeypatch):
    fake_db.missing = [(42, "unembedded text 1"), (43, "unembedded text 2")]
    dummy_vecs = [[0.5] * 1024, [0.6] * 1024]

    async def mock_embed(texts, background=False):
        assert background
        assert texts == ["unembedded text 1", "unembedded text 2"]
        return dummy_vecs

    monkeypatch.setattr(server.embedder, "embed_passages", mock_embed)
    monkeypatch.setattr(server.embedder, "_circuit_open_until", 0.0)

    count = await backfill_embeddings_once()
    assert count == 2
    assert len(fake_db.set_embedding_calls) == 2
    assert fake_db.set_embedding_calls[0] == (42, dummy_vecs[0])
    assert fake_db.set_embedding_calls[1] == (43, dummy_vecs[1])


async def test_backfill_skips_quietly_when_circuit_open(fake_db, monkeypatch):
    fake_db.missing = [(99, "should not be embedded")]

    embed_called = False

    async def mock_embed(texts, background=False):
        nonlocal embed_called
        embed_called = True
        return [[0.1] * 1024]

    monkeypatch.setattr(server.embedder, "embed_passages", mock_embed)
    monkeypatch.setattr(server.embedder, "_circuit_open_until", time.monotonic() + 100.0)

    count = await backfill_embeddings_once()
    assert count == 0
    assert not embed_called
    assert len(fake_db.set_embedding_calls) == 0


async def test_backfill_error_handling_never_crashes(fake_db, monkeypatch):
    fake_db.missing = [(1, "text")]

    async def mock_embed_error(texts, background=False):
        raise httpx.ReadTimeout("Timeout reading embedding response")

    monkeypatch.setattr(server.embedder, "embed_passages", mock_embed_error)
    monkeypatch.setattr(server.embedder, "_circuit_open_until", 0.0)

    # Should catch error, log warning, and return 0 (not crash)
    count = await backfill_embeddings_once()
    assert count == 0


async def test_contextvar_propagation_through_to_thread(fake_db, monkeypatch):
    # Direct test: contextvars are propagated across asyncio.to_thread
    current_agent.set("special-agent")
    current_source.set("rest")

    def inspect_context():
        return current_agent.get(), current_source.get()

    agent_val, source_val = await asyncio.to_thread(inspect_context)
    assert agent_val == "special-agent"
    assert source_val == "rest"

    # End-to-end test via remember_api
    dummy_vecs = [[0.1] * 1024]
    monkeypatch.setattr(server.embedder, "embed_passages", lambda texts: asyncio.sleep(0, dummy_vecs))

    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/remember",
            json={"facts": ["Context fact"]},
            headers=AUTH_HEADER,
        )
    assert resp.status_code == 200
    assert fake_db.remember_calls[-1]["current_agent"] == "claude-code"
    assert fake_db.remember_calls[-1]["current_source"] == "rest"


async def test_recall_api_falls_back_to_bm25_when_embedder_fails(fake_db, monkeypatch):
    async def mock_embed_query_fail(query, **kwargs):
        raise EmbeddingError("embedder error")

    monkeypatch.setattr(server.embedder, "embed_query", mock_embed_query_fail)

    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/recall",
            json={"query": "test query"},
            headers=AUTH_HEADER,
        )

    assert resp.status_code == 200
    assert len(fake_db.recall_calls) == 1
    # query_embedding is None when embedder fails, allowing BM25 fallback
    assert fake_db.recall_calls[0]["query_embedding"] is None


async def test_recall_source_header_labels_hook_traffic_and_ignores_unknown_values(fake_db, monkeypatch):
    async def no_embedding(query, **kwargs):
        raise EmbeddingError("off")

    monkeypatch.setattr(server.embedder, "embed_query", no_embedding)
    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        for value in ("hook", "eval", "dashboard-admin", None):
            headers = {**AUTH_HEADER, **({"X-Memory-Source": value} if value else {})}
            resp = await client.post("/api/v1/recall", json={"query": "q"}, headers=headers)
            assert resp.status_code == 200
    assert [c["current_source"] for c in fake_db.recall_calls] == ["hook", "eval", "rest", "rest"]


async def test_lifespan_starts_and_cancels_cleanly(monkeypatch):
    aclose_called = False

    async def mock_aclose():
        nonlocal aclose_called
        aclose_called = True

    monkeypatch.setattr(server.embedder, "aclose", mock_aclose)

    async with server.lifespan(app):
        # Lifespan active
        pass

    assert aclose_called


async def test_memory_remember_docstring():
    doc = memory_remember.__doc__
    assert doc is not None
    assert "duplicates at similarity >= 0.90 in the same scope are skipped (not inserted) and reported" in doc.lower()


# --- audit fixes ---

def http_error(status: int) -> httpx.HTTPStatusError:
    req = httpx.Request("POST", "http://embedder")
    return httpx.HTTPStatusError(f"{status}", request=req, response=httpx.Response(status, request=req))


async def test_backfill_sets_aside_rows_the_embedder_rejects(fake_db, monkeypatch):
    fake_db.missing = [(1, "good one"), (2, "too long"), (3, "good two")]
    monkeypatch.setattr(server, "backfill_rejected", set())
    monkeypatch.setattr(server.embedder, "_circuit_open_until", 0.0)

    async def embed(texts, background=False):
        if "too long" in texts:
            raise http_error(413)
        return [[0.1] * 1024 for _ in texts]

    monkeypatch.setattr(server.embedder, "embed_passages", embed)
    assert await backfill_embeddings_once() == 2
    assert [mid for mid, _ in fake_db.set_embedding_calls] == [1, 3]
    assert server.backfill_rejected == {2}

    # The rejected row no longer blocks the queue.
    fake_db.missing = [(2, "too long"), (4, "good three")]
    assert await backfill_embeddings_once() == 1
    assert fake_db.set_embedding_calls[-1][0] == 4


async def test_mcp_remember_rejects_oversized_facts(fake_db):
    from mcp.server.mcpserver.exceptions import ToolError
    with pytest.raises(ToolError):
        await memory_remember(facts=["x" * (server.MAX_FACT_CHARS + 1)])
    assert fake_db.remember_calls == []


async def test_mcp_remember_attributes_to_token_identity(fake_db, monkeypatch):
    async def embed(texts):
        return [[0.1] * 1024 for _ in texts]
    monkeypatch.setattr(server.embedder, "embed_passages", embed)
    token = current_agent.set("claude-code")
    try:
        await memory_remember(facts=["a"])
        await memory_remember(facts=["b"], agent_id="claude-macbook")
        await memory_remember(facts=["c"], agent_id="claude-code")
    finally:
        current_agent.reset(token)
    assert [c["created_by"] for c in fake_db.remember_calls] == [
        "claude-code", "claude-code/claude-macbook", "claude-code"]


async def test_mcp_search_docs_clamps_k_and_skips_empty_query(fake_db, monkeypatch):
    async def no_embedding(query):
        return None
    monkeypatch.setattr(server, "embed_query_or_none", no_embedding)
    assert (await server.memory_search_docs(query="  "))["count"] == 0
    await server.memory_search_docs(query="runbook", k=-1)
    await server.memory_search_docs(query="runbook", k=10_000)
    assert [c["k"] for c in fake_db.search_docs_calls] == [1, server.MAX_K]


async def test_context_pack_query_excludes_bulk_kinds(tmp_path, monkeypatch):
    real = database.MemoryDatabase(tmp_path / "pack.db")
    real.remember(["deploy the homeserver with docker compose"], [None], kind="fact")
    for i in range(5):
        real.remember([f"skill: deploy helper {i} docker homeserver"], [None], kind="skill", scope="skills-archive")
    monkeypatch.setattr(server, "db", real)
    monkeypatch.setattr(server.reranker, "api_key", "")

    async def no_embedding(query):
        return None
    monkeypatch.setattr(server, "embed_query_or_none", no_embedding)
    pack = await server.build_context_pack("all", "deploy docker homeserver", 8)
    assert [m["kind"] for m in pack["memories"]] == ["fact"]


async def test_recall_mcp_and_rest_isolate_bulk_kinds_unless_requested(tmp_path, monkeypatch):
    real = database.MemoryDatabase(tmp_path / "recall_bulk.db")
    real.remember(["nextjs frontend conventions"], [None], scope="project:web", kind="fact")
    real.remember(["skill: frontend-design | nextjs frontend conventions"], [None], scope="skills-archive", kind="skill")
    monkeypatch.setattr(server, "db", real)
    monkeypatch.setattr(server.reranker, "api_key", "")

    async def no_embedding(query):
        return None
    monkeypatch.setattr(server, "embed_query_or_none", no_embedding)

    mcp_res = await memory_recall(query="nextjs frontend", scope="all", k=8)
    assert [r["kind"] for r in mcp_res["results"]] == ["fact"]

    mcp_skills = await memory_recall(query="nextjs frontend", scope="skills-archive", k=8)
    assert [r["kind"] for r in mcp_skills["results"]] == ["skill"]

    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        rest_all = (await client.post("/api/v1/recall", json={"query": "nextjs frontend", "scope": "all"}, headers=AUTH_HEADER)).json()
        rest_kind = (await client.post("/api/v1/recall", json={"query": "nextjs frontend", "scope": "all", "kinds": ["skill"]}, headers=AUTH_HEADER)).json()
    assert [r["kind"] for r in rest_all["results"]] == ["fact"]
    assert [r["kind"] for r in rest_kind["results"]] == ["skill"]


async def test_remember_surfaces_conflict_hint_when_conflict_candidates_exist(tmp_path, monkeypatch):
    from tests.test_database import make_embedding, make_near_embedding
    real = database.MemoryDatabase(tmp_path / "conflict_srv.db")
    base = make_embedding(88)
    old_id = real.remember(["API listens on port 8000."], [base], scope="project:api")["saved_ids"][0]
    monkeypatch.setattr(server, "db", real)

    v_new = make_near_embedding(base, target_sim=0.75, seed=89)
    async def mock_embed(texts):
        return [v_new for _ in texts]
    monkeypatch.setattr(server.embedder, "embed_passages", mock_embed)

    mcp_res = await memory_remember(facts=["API listens on port 8420."], scope="project:api")
    assert [c["existing_id"] for c in mcp_res["conflict_candidates"]] == [old_id]
    assert "memory_forget" in mcp_res["conflict_hint"]

    # Clean write in empty scope omits conflict_hint to save tokens.
    clean_res = await memory_remember(facts=["Fresh unrelated fact."], scope="project:fresh")
    assert clean_res["conflict_candidates"] == []
    assert "conflict_hint" not in clean_res


async def test_context_pack_pins_open_handoffs_supports_repo_only_and_logs_hits(tmp_path, monkeypatch):
    from usage import LoggedDatabase
    real = LoggedDatabase(tmp_path / "pack_handoffs.db")
    g_id = real.remember(["Global Tailscale IP is 100.69.70.66."], [None], scope="global", kind="fact")["saved_ids"][0]
    f_id = real.remember(["App runs on port 9000."], [None], scope="project:svc", kind="fact")["saved_ids"][0]
    h_id = real.remember(["OPEN: wire retry backoff on webhook."], [None], scope="project:svc", kind="handoff")["saved_ids"][0]
    monkeypatch.setattr(server, "db", real)

    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/context-pack",
            json={"scope": "project:svc", "k": 5, "include_global": False},
            headers=AUTH_HEADER,
        )
        assert resp.status_code == 200
        pack = resp.json()
        assert [h["id"] for h in pack["open_handoffs"]] == [h_id]
        # Handoff is not duplicated inside memories, and global is omitted when include_global=False.
        assert [m["id"] for m in pack["memories"]] == [f_id]
        assert g_id not in {m["id"] for m in pack["memories"]}

        # Empty scope with include_global=False logs no noisy context_pack event.
        empty = (await client.post(
            "/api/v1/context-pack",
            json={"scope": "project:empty", "k": 5, "include_global": False},
            headers=AUTH_HEADER,
        )).json()
        assert empty["open_handoffs"] == [] and empty["memories"] == []

    hits = real.hit_map()
    assert hits[h_id]["hits"] == 1 and hits[f_id]["hits"] == 1
    assert g_id not in hits
    assert real.events(type_="context_pack")["total"] == 1


async def test_memory_profile_sets_a_key_and_rejects_the_derived_one(fake_db):
    from server import memory_profile
    assert memory_profile(key=" role ", value=" student ") == {"role": "student"}
    for key, value in (("active_projects", "x"), ("role", "  "), ("", "x"), ("role", None)):
        with pytest.raises(ValueError):
            memory_profile(key=key, value=value)
    assert fake_db.profiles == {"role": "student"}


async def test_profile_api_rejects_setting_active_projects(fake_db):
    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        bad = await client.post("/api/v1/profile", json={"key": "active_projects", "value": "x"}, headers=AUTH_HEADER)
        ok = await client.post("/api/v1/profile", json={"key": "role", "value": "student"}, headers=AUTH_HEADER)
    assert bad.status_code == 422 and ok.status_code == 200
    assert fake_db.profiles == {"role": "student"}


async def test_health_reports_degraded_search_while_queries_cannot_be_embedded(fake_db, monkeypatch):
    fake_db.missing = [(5, "waiting"), (6, "also waiting")]
    monkeypatch.setattr(server.embedder, "_query_failing", True)
    monkeypatch.setattr(server.embedder, "last_error", "ReadTimeout: ")
    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        body = (await client.get("/health")).json()
    assert body["status"] == "degraded"
    assert body["embedder"]["last_error"] == "ReadTimeout: "
    assert body["pending_embeddings"] == 2
    assert body["acted_cache"]["boosted_scopes"] == ["project:x"]

    monkeypatch.setattr(server.embedder, "_query_failing", False)
    monkeypatch.setattr(server.embedder, "_circuit_open_until", 0.0)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        assert (await client.get("/health")).json()["status"] == "ok"


async def test_recall_marks_keyword_only_results_as_degraded(fake_db, monkeypatch):
    async def no_embedding(query, **kwargs):
        raise EmbeddingError("off")

    monkeypatch.setattr(server.embedder, "embed_query", no_embedding)
    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        rest = (await client.post("/api/v1/recall", json={"query": "q"}, headers=AUTH_HEADER)).json()
    assert rest["degraded"] == "bm25_only"
    assert (await memory_recall("q"))["degraded"] == "bm25_only"

    async def embedding(query, **kwargs):
        return [0.1] * 1024

    monkeypatch.setattr(server.embedder, "embed_query", embedding)
    assert "degraded" not in await memory_recall("q")


async def test_backfill_retries_a_timed_out_batch_row_by_row(fake_db, monkeypatch):
    fake_db.missing = [(1, "short"), (2, "huge"), (3, "short too")]
    monkeypatch.setattr(server, "backfill_rejected", set())
    monkeypatch.setattr(server.embedder, "_circuit_open_until", 0.0)

    async def embed(texts, background=False):
        if len(texts) > 1 or texts == ["huge"]:
            raise httpx.ReadTimeout("")
        return [[0.1] * 1024]

    monkeypatch.setattr(server.embedder, "embed_passages", embed)
    assert await backfill_embeddings_once() == 2
    assert [mid for mid, _ in fake_db.set_embedding_calls] == [1, 3]
    assert server.backfill_rejected == {2}


async def test_restore_api_returns_404_for_an_active_memory(tmp_path, monkeypatch):
    from usage import LoggedDatabase
    real = LoggedDatabase(tmp_path / "restore.db")
    monkeypatch.setattr(server, "db", real)
    mid = real.remember(["fact"], [None], scope="global")["saved_ids"][0]
    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        assert (await client.post("/api/v1/restore", json={"id": mid}, headers=AUTH_HEADER)).status_code == 404
        real.forget(mid, reason="wrong")
        body = (await client.post("/api/v1/restore", json={"id": mid}, headers=AUTH_HEADER)).json()
        assert body == {"id": mid, "restored": True, "was": "wrong"}
        changes = (await client.get("/api/v1/changes?days=7", headers=AUTH_HEADER)).json()
    assert changes["retired"] == [] and changes["restored"][0]["ids"] == [mid]


async def test_reclassify_api_validates_auth_kind_bulk_and_missing(tmp_path, monkeypatch):
    from usage import LoggedDatabase
    real = LoggedDatabase(tmp_path / "reclassify.db")
    monkeypatch.setattr(server, "db", real)
    hid = real.remember(["PR #22 added escrow"], [None], kind="handoff", scope="project:gearhub")["saved_ids"][0]
    sid = real.remember(["skill: x | y | path: z"], [None], kind="skill", scope="skills-archive")["saved_ids"][0]
    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        assert (await client.post(f"/api/v1/memory/{hid}/kind", json={"kind": "fact"})).status_code == 401
        assert (await client.post(f"/api/v1/memory/{hid}/kind", json={"kind": "skill"}, headers=AUTH_HEADER)).status_code == 422
        assert (await client.post(f"/api/v1/memory/{sid}/kind", json={"kind": "fact"}, headers=AUTH_HEADER)).status_code == 400
        assert (await client.post("/api/v1/memory/99999/kind", json={"kind": "fact"}, headers=AUTH_HEADER)).status_code == 404

        resp = await client.post(f"/api/v1/memory/{hid}/kind", json={"kind": "fact"}, headers=AUTH_HEADER)
        assert resp.status_code == 200
        assert resp.json() == {"id": hid, "scope": "project:gearhub", "old_kind": "handoff", "kind": "fact", "changed": True}
        assert real.open_handoffs("project:gearhub") == []
        changes = (await client.get("/api/v1/changes?days=7", headers=AUTH_HEADER)).json()
        assert changes["reclassified"][0]["ids"] == [hid]
        assert changes["reclassified"][0]["from"] == "handoff" and changes["reclassified"][0]["to"] == "fact"

        real.forget(hid, reason="done")
        assert (await client.post(f"/api/v1/memory/{hid}/kind", json={"kind": "decision"}, headers=AUTH_HEADER)).status_code == 404


async def test_recall_api_forwards_include_global_flag(fake_db, monkeypatch):
    monkeypatch.setattr(server.embedder, "embed_query", lambda q: asyncio.sleep(0, [0.1] * 1024))
    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        assert (await client.post("/api/v1/recall", json={"query": "deploy", "scope": "project:x"},
                                  headers=AUTH_HEADER)).status_code == 200
        assert (await client.post("/api/v1/recall", json={"query": "deploy", "scope": "project:x",
                                                          "include_global": False},
                                  headers=AUTH_HEADER)).status_code == 200
    assert [c["include_global"] for c in fake_db.recall_calls] == [True, False]
