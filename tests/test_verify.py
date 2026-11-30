from datetime import datetime, timedelta, timezone

import pytest

import server
from usage import LoggedDatabase

OLD = (datetime.now(timezone.utc) - timedelta(days=90)).isoformat()


def save(db, text, scope="project:a", kind="fact"):
    return db.remember(facts=[text], embeddings=[None], scope=scope, kind=kind, created_by="test")["saved_ids"][0]


def age(db, memory_id, ts=OLD):
    with db._get_conn() as conn:
        conn.execute("UPDATE memories SET valid_from = ? WHERE id = ?", (ts, memory_id))


def test_verify_stamps_active_fact_and_logs_event(tmp_path):
    db = LoggedDatabase(tmp_path / "v.db")
    mid = save(db, "port is 8420")
    assert db.verify(mid) is True
    assert db.memory_detail(mid)["verified_at"]
    events = db.events(type_="verify")["items"]
    assert [e["result_ids"] for e in events] == [[mid]]


def test_verify_refuses_retired_or_missing_fact(tmp_path):
    db = LoggedDatabase(tmp_path / "v.db")
    mid = save(db, "port is 8000")
    db.forget(mid, "wrong")
    assert db.verify(mid) is False
    assert db.verify(99999) is False


def test_needs_check_returns_stale_unverified_facts_oldest_first(tmp_path):
    db = LoggedDatabase(tmp_path / "v.db")
    fresh = save(db, "fresh fact")
    older = save(db, "older fact")
    oldest = save(db, "oldest fact")
    checked = save(db, "checked fact")
    skill = save(db, "skill row", scope="skills-archive", kind="skill")
    other = save(db, "other project fact", scope="project:b")
    for mid, days in ((older, 60), (oldest, 120), (checked, 120), (skill, 120), (other, 120)):
        age(db, mid, (datetime.now(timezone.utc) - timedelta(days=days)).isoformat())
    db.verify(checked)

    ids = [r["id"] for r in db.needs_check("project:a", limit=5)]
    assert ids == [oldest, older]
    assert fresh not in ids


@pytest.mark.asyncio
async def test_mcp_verify_confirms_or_retires(tmp_path, monkeypatch):
    db = LoggedDatabase(tmp_path / "v.db")
    monkeypatch.setattr(server, "db", db)
    good, bad = save(db, "deploy uses scp"), save(db, "deploy uses rsync")

    assert server.memory_verify(good)["verified"] is True
    out = server.memory_verify(bad, ok=False, note="deploy switched to scp")
    assert out["retired"] is True
    assert db.memory_detail(bad)["retired_reason"] == "failed verification: deploy switched to scp"


@pytest.mark.asyncio
async def test_context_pack_lists_facts_to_verify(tmp_path, monkeypatch):
    db = LoggedDatabase(tmp_path / "v.db")
    server.capture.ensure_schema(db)
    monkeypatch.setattr(server, "db", db)
    stale = save(db, "stale fact")
    age(db, stale)
    pack = await server.build_context_pack("project:a", None, 8)
    assert [r["id"] for r in pack["to_verify"]] == [stale]
