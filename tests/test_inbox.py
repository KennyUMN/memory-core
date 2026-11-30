import json

import pytest
from mcp.server.mcpserver.exceptions import ToolError

import capture
import server
from embedder import EmbeddingError
from reranker import RerankerClient
from usage import LoggedDatabase, current_agent

pytestmark = pytest.mark.asyncio

SCOPE = "project:demo"


@pytest.fixture
def db(tmp_path, monkeypatch):
    real = LoggedDatabase(tmp_path / "inbox.db")
    capture.ensure_schema(real)
    monkeypatch.setattr(server, "db", real)
    monkeypatch.setattr(server, "reranker", RerankerClient(api_key=""))

    async def down(texts):
        raise EmbeddingError("down")
    monkeypatch.setattr(server.embedder, "embed_passages", down)
    current_agent.set("claude-test")
    return real


def queue(db, *facts, scope=SCOPE):
    return [p["id"] for p in capture.add_proposals(db, scope, list(facts), {"session_id": "s-9"}, "claude-test")]


async def test_list_shows_pending_proposals_newest_first(db):
    first, second = queue(db, "Port 8420 serves the API.", "Backups run at 03:00.")
    queue(db, "Unrelated fact.", scope="project:other")
    out = await server.memory_inbox(scope=SCOPE)
    assert [p["id"] for p in out["items"]] == [second, first] and out["count"] == 2
    assert (await server.memory_inbox())["count"] == 3


async def test_approve_saves_the_fact_under_the_token_agent(db):
    [pid] = queue(db, "Port 8420 serves the API.")
    out = await server.memory_inbox(action="approve", id=pid)
    detail = db.memory_detail(out["memory_id"])
    assert detail["content"] == "Port 8420 serves the API." and detail["scope"] == SCOPE
    assert detail["created_by"] == "claude-test"
    source = detail["source"] if isinstance(detail["source"], dict) else json.loads(detail["source"])
    assert source["proposal_id"] == pid
    assert capture.get_proposal(db, pid)["status"] == "approved"
    assert (await server.memory_inbox(scope=SCOPE))["count"] == 0


async def test_approve_with_content_saves_the_user_edit(db):
    [pid] = queue(db, "Port 8420 serves the API.")
    out = await server.memory_inbox(action="approve", id=pid, content="Port 8421 serves the API since December.")
    assert db.memory_detail(out["memory_id"])["content"] == "Port 8421 serves the API since December."


async def test_reject_saves_nothing(db):
    [pid] = queue(db, "A wrong guess.")
    out = await server.memory_inbox(action="reject", id=pid)
    assert out["status"] == "rejected"
    assert db.stats()["active"] == 0


async def test_decisions_need_a_pending_proposal_id(db):
    [pid] = queue(db, "Port 8420 serves the API.")
    with pytest.raises(ToolError, match="needs the proposal id"):
        await server.memory_inbox(action="approve")
    with pytest.raises(ToolError, match="#999 not found"):
        await server.memory_inbox(action="reject", id=999)
    await server.memory_inbox(action="reject", id=pid)
    with pytest.raises(ToolError, match="no longer pending"):
        await server.memory_inbox(action="approve", id=pid)


async def test_approve_rejects_oversized_content(db):
    [pid] = queue(db, "Port 8420 serves the API.")
    with pytest.raises(ToolError, match="exceeds"):
        await server.memory_inbox(action="approve", id=pid, content="x" * (server.MAX_FACT_CHARS + 1))
    assert capture.get_proposal(db, pid)["status"] == "pending"


async def test_context_pack_reports_the_scope_inbox(db):
    queue(db, "Old pending.", "New pending.")
    queue(db, "Elsewhere.", scope="project:other")
    pack = await server.build_context_pack(SCOPE, None, 8)
    assert pack["inbox"]["pending"] == 2
    assert [p["content"] for p in pack["inbox"]["newest"]] == ["New pending.", "Old pending."]
    assert (await server.build_context_pack("all", None, 8))["inbox"]["pending"] == 3
    assert (await server.build_context_pack("project:empty", None, 8))["inbox"] == {"pending": 0, "newest": []}
