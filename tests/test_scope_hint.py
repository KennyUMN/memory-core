import httpx
import pytest
from httpx import ASGITransport

import server
from database import similar_scopes
from embedder import EmbeddingError
from reranker import RerankerClient
from usage import LoggedDatabase

AUTH = {"Authorization": "Bearer replace-with-a-long-random-token-for-claude-code"}

KNOWN = {"global": 15, "skills-archive": 852, "project:bandar-tracker": 17, "project:BandarTracker": 2,
         "project:memory-core": 10, "project:proposal-skripsi": 8, "project:ai": 3}


def test_similar_scopes_matches_case_punctuation_and_substrings():
    assert similar_scopes("project:bandar", KNOWN) == ["project:bandar-tracker", "project:BandarTracker"]
    assert similar_scopes("project:bandartracker", KNOWN)[:2] == ["project:bandar-tracker", "project:BandarTracker"]
    assert similar_scopes("project:memory-core-setup", KNOWN) == ["project:memory-core"]
    assert similar_scopes("project:skripsi", KNOWN) == ["project:proposal-skripsi"]


def test_similar_scopes_skips_shared_scopes_itself_and_unrelated_names():
    assert similar_scopes("project:rakazo", KNOWN) == []
    assert similar_scopes("project:memory-core", KNOWN) == []
    assert similar_scopes("project:skills", KNOWN) == []
    assert similar_scopes("project:global", KNOWN) == []


def test_similar_scopes_needs_four_characters_for_a_substring_match():
    assert similar_scopes("project:a", KNOWN) == []


@pytest.fixture
def db(tmp_path, monkeypatch):
    real = LoggedDatabase(tmp_path / "hint.db")
    server.capture.ensure_schema(real)
    real.remember(["BandarTracker listens on port 8501."], [None], scope="project:bandar-tracker")
    real.remember(["The homeserver is reachable over Tailscale."], [None], scope="global")
    monkeypatch.setattr(server, "db", real)
    monkeypatch.setattr(server, "reranker", RerankerClient(api_key=""))

    async def down(query: str):
        raise EmbeddingError("down")
    monkeypatch.setattr(server.embedder, "embed_query", down)
    return real


def test_scope_hint_only_for_scopes_with_no_memories_of_their_own(db):
    hint = db.scope_hint("project:bandar")
    assert hint["similar_scopes"] == [{"scope": "project:bandar-tracker", "active": 1}]
    assert "project:bandar" in hint["message"]
    assert db.scope_hint("project:bandar-tracker") is None
    assert db.scope_hint("global") is None
    assert db.scope_hint("all") is None
    assert db.scope_hint(None) is None


def test_scope_hint_on_an_unrelated_empty_scope_still_says_it_is_empty(db):
    hint = db.scope_hint("project:rakazo")
    assert hint["similar_scopes"] == [] and "project:rakazo" in hint["message"]


async def post(path: str, body: dict) -> httpx.Response:
    async with httpx.AsyncClient(transport=ASGITransport(app=server.app), base_url="http://test") as client:
        return await client.post(path, headers=AUTH, json=body)


@pytest.mark.asyncio
async def test_recall_and_context_pack_carry_the_hint(db):
    r = await post("/api/v1/recall", {"query": "port", "scope": "project:bandar"})
    assert r.json()["scope_hint"]["similar_scopes"][0]["scope"] == "project:bandar-tracker"
    r = await post("/api/v1/recall", {"query": "port", "scope": "project:bandar-tracker"})
    assert "scope_hint" not in r.json()
    r = await post("/api/v1/context-pack", {"scope": "project:bandar"})
    assert r.json()["scope_hint"]["similar_scopes"][0]["scope"] == "project:bandar-tracker"


@pytest.mark.asyncio
async def test_mcp_recall_carries_the_hint(db):
    res = await server.memory_recall(query="port", scope="project:bandar")
    assert res["scope_hint"]["similar_scopes"][0]["scope"] == "project:bandar-tracker"
