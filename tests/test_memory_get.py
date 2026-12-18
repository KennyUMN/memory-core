import json

import pytest
from mcp.server.mcpserver.exceptions import ToolError

import server
from usage import LoggedDatabase

SCOPE = "project:memory-core"


@pytest.fixture
def db(tmp_path, monkeypatch):
    real = LoggedDatabase(tmp_path / "get.db")
    monkeypatch.setattr(server, "db", real)
    return real


def saved(db, facts, scope=SCOPE):
    return db.remember(facts, [None] * len(facts), scope=scope)["saved_ids"]


def test_get_many_returns_full_rows_in_request_order_and_names_missing_ids(db):
    first, second = saved(db, ["Deploys copy server.py to the homeserver with scp.",
                               "The homeserver runs memory-core under systemd."])
    db.forget(first, reason="moved to rsync")

    out = db.get_many([second, 9999, first, second])

    assert [m["id"] for m in out["memories"]] == [second, first]
    assert out["memories"][1]["retired_reason"] == "moved to rsync"
    assert out["memories"][0]["content"] == "The homeserver runs memory-core under systemd."
    assert out["missing"] == [9999]


def test_get_many_logs_a_get_event_with_served_chars(db):
    (mid,) = saved(db, ["The embedding server listens on port 8080."])
    db.get_many([mid])

    with db._get_conn() as conn:
        row = conn.execute("SELECT result_ids, served_chars FROM events WHERE type = 'get'").fetchone()
    assert json.loads(row["result_ids"]) == [mid]
    assert row["served_chars"] == len("The embedding server listens on port 8080.")


def test_memory_get_tool_returns_full_text(db):
    long_fact = "Rollback steps: " + "x" * 400
    (mid,) = saved(db, [long_fact])

    out = server.memory_get([mid])

    assert out["memories"][0]["content"] == long_fact
    assert out["missing"] == []


@pytest.mark.parametrize("ids", [[], list(range(1, server.MAX_GET_IDS + 2))])
def test_memory_get_tool_rejects_empty_or_oversized_requests(db, ids):
    with pytest.raises(ToolError):
        server.memory_get(ids)
