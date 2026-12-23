import asyncio
import json
import math

import httpx
import pytest
from httpx import ASGITransport

import consolidate
import server
from database import GIT_BATON_TAG
from usage import LoggedDatabase, current_agent

SCOPE = "project:demo"
AUTH_HEADER = {"Authorization": "Bearer replace-with-a-long-random-token-for-claude-code"}


def unit_vec(angle: float) -> list[float]:
    return [math.cos(angle), math.sin(angle)] + [0.0] * 1022


def add(db, text, vec, kind="fact", scope=SCOPE, tags=None) -> int:
    return db.remember([text], [vec], kind=kind, scope=scope, tags=tags or [], dedup=False)["saved_ids"][0]


class FakeModel:
    def __init__(self, mapping=None, reply=None):
        self.mapping = mapping or {}
        self.reply = reply
        self.prompts = []

    async def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if self.reply is not None:
            return self.reply
        out = []
        for (oid, nid), (verdict, why) in self.mapping.items():
            if f"PAIR {oid}-{nid} " in prompt:
                out.append({"older_id": oid, "newer_id": nid, "verdict": verdict, "why": why})
        return json.dumps(out)


def run(db, model, **kw):
    return asyncio.run(consolidate.consolidate(db, model, **kw))


def test_supersede_old_and_duplicate_keep_older_retire_with_chronicle_undo(tmp_path):
    db = LoggedDatabase(tmp_path / "c.db")
    old_port = add(db, "Server listens on port 8000.", unit_vec(0.0))
    new_port = add(db, "Server listens on port 8420.", unit_vec(0.4))  # cos(0.4) ~ 0.92
    orig = add(db, "Deploys use make deploy over SSH.", unit_vec(1.5))
    dup = add(db, "Use make deploy over SSH to deploy.", unit_vec(1.8))  # cos(0.3) ~ 0.955

    model = FakeModel({
        (old_port, new_port): ("supersede_old", "port changed to 8420"),
        (orig, dup): ("duplicate_keep_older", "same deploy command"),
    })
    lines = run(db, model)

    assert db.memory_detail(old_port)["valid_to"] is not None
    assert "superseded by #" in db.memory_detail(old_port)["retired_reason"]
    assert db.memory_detail(new_port)["valid_to"] is None
    assert db.memory_detail(dup)["valid_to"] is not None
    assert "duplicate of #" in db.memory_detail(dup)["retired_reason"]
    assert db.memory_detail(orig)["valid_to"] is None
    assert any(f"retired older #{old_port} -> kept #{new_port}" in line for line in lines)
    assert any(f"retired newer #{dup} -> kept #{orig}" in line for line in lines)
    retired_by = {r["id"]: r["by"] for r in db.changes()["retired"]}
    assert retired_by[old_port] == "consolidate.py" and retired_by[dup] == "consolidate.py"
    assert current_agent.get() == "unknown"


def test_restored_memories_and_non_fact_kinds_are_skipped(tmp_path):
    db = LoggedDatabase(tmp_path / "skip.db")
    a = add(db, "First restored fact.", unit_vec(0.0))
    b = add(db, "Second overlapping fact.", unit_vec(0.2))
    db.forget(a, "consolidated: superseded")
    db.restore(a)

    # Handoffs, skills, cross-scope, and low-similarity pairs stay out.
    add(db, "Open handoff 1.", unit_vec(0.0), kind="handoff")
    add(db, "Open handoff 2.", unit_vec(0.1), kind="handoff")
    add(db, "Skill 1.", unit_vec(0.0), kind="skill")
    add(db, "Skill 2.", unit_vec(0.1), kind="skill")
    add(db, "Baton 1.", unit_vec(0.0), tags=[GIT_BATON_TAG])
    add(db, "Other scope.", unit_vec(0.0), scope="project:other")
    add(db, "Orthogonal fact.", unit_vec(math.pi / 2))

    assert consolidate.candidate_pairs(db) == []


def test_keep_both_caches_pair_until_force_and_ambiguous_queues_conflict(tmp_path):
    db = LoggedDatabase(tmp_path / "ambig.db")
    a = add(db, "Reranker runs on OpenRouter.", unit_vec(0.0))
    b = add(db, "Jay hosts a CPU reranker for testing.", unit_vec(0.3))
    c = add(db, "SQLite WAL mode enabled.", unit_vec(1.5))
    d = add(db, "SQLite backup runs nightly.", unit_vec(1.8))

    model = FakeModel({
        (a, b): ("ambiguous", "prod vs test reranker"),
        (c, d): ("keep_both", "distinct sqlite facts"),
    })
    lines = run(db, model)
    assert any(f"queued #{a} vs #{b}" in line for line in lines)
    assert any(f"keep both #{c} & #{d}" in line for line in lines)
    assert db.memory_detail(a)["valid_to"] is None and db.memory_detail(b)["valid_to"] is None

    # Both pairs are skipped on the next run; pending_conflicts holds the ambiguous pair.
    assert consolidate.candidate_pairs(db) == []
    [conflict] = db.review_queue()["conflicts"]
    assert (conflict["older_id"], conflict["newer_id"]) == (a, b) and conflict["why"] == "prod vs test reranker"

    # --force rechecks keep_both (c, d) but still skips already-queued (a, b).
    forced = [(p["older"]["id"], p["newer"]["id"]) for p in consolidate.candidate_pairs(db, force=True)]
    assert forced == [(c, d)]

    # Retiring one side clears the pending conflict automatically.
    db.forget(a, "resolved")
    assert db.review_queue()["conflicts"] == []


def test_transitive_chain_skips_pairs_referencing_already_retired_id(tmp_path):
    db = LoggedDatabase(tmp_path / "chain.db")
    m1 = add(db, "v1 fact.", unit_vec(0.0))
    m2 = add(db, "v2 fact.", unit_vec(0.1))
    m3 = add(db, "v3 fact.", unit_vec(0.2))

    # Highest similarity pairs are (m1, m2) and (m2, m3) (cos 0.1) before (m1, m3) (cos 0.2).
    # Retiring m2 in (m2, m3) must prevent (m1, m2) from retiring m1 based on the already-retired m2.
    model = FakeModel({
        (m2, m3): ("supersede_old", "v3 replaces v2"),
        (m1, m2): ("supersede_old", "v2 replaces v1"),
        (m1, m3): ("supersede_old", "v3 replaces v1"),
    })
    run(db, model)
    assert db.memory_detail(m3)["valid_to"] is None
    assert db.memory_detail(m2)["valid_to"] is not None
    assert db.memory_detail(m1)["valid_to"] is not None
    assert f"#{m3}" in db.memory_detail(m1)["retired_reason"]


def test_dry_run_bad_reply_and_missing_key(tmp_path, monkeypatch, capsys):
    db = LoggedDatabase(tmp_path / "dry.db")
    a = add(db, "Old fact.", unit_vec(0.0))
    b = add(db, "New fact.", unit_vec(0.2))

    lines = run(db, FakeModel({(a, b): ("supersede_old", "newer")}), dry_run=True)
    assert lines == [f"would retire older #{a} -> kept #{b} [{SCOPE}]: newer"]
    assert db.memory_detail(a)["valid_to"] is None and db.changes()["retired"] == []
    assert "if NEWER adds rationale or context, never pick this" in consolidate.PROMPT

    [err] = run(db, FakeModel(reply="not json"))
    assert err.startswith("error") and db.memory_detail(a)["valid_to"] is None

    monkeypatch.setattr(consolidate, "SYNTH_API_KEY", "")
    assert asyncio.run(consolidate.main([])) == 1
    assert "SYNTH_API_KEY" in capsys.readouterr().err


@pytest.mark.asyncio
async def test_dismiss_conflict_api_clears_queue_and_validates(tmp_path, monkeypatch):
    db = LoggedDatabase(tmp_path / "api.db")
    monkeypatch.setattr(server, "db", db)
    a = add(db, "Fact A.", unit_vec(0.0))
    b = add(db, "Fact B.", unit_vec(0.2))
    db.suggest_conflict(a, b, similarity=0.88, why="overlap", scope=SCOPE)

    async with httpx.AsyncClient(transport=ASGITransport(app=server.app), base_url="http://test") as client:
        assert (await client.post("/api/v1/conflicts/dismiss", json={"older_id": a, "newer_id": b})).status_code == 401
        assert (await client.post("/api/v1/conflicts/dismiss", headers=AUTH_HEADER,
                                  json={"older_id": a, "newer_id": a})).status_code == 400
        assert (await client.post("/api/v1/conflicts/dismiss", headers=AUTH_HEADER,
                                  json={"older_id": 0, "newer_id": b})).status_code == 422
        resp = await client.post("/api/v1/conflicts/dismiss", headers=AUTH_HEADER,
                                 json={"older_id": b, "newer_id": a})
        assert resp.status_code == 200 and resp.json() == {"dismissed": True, "older_id": a, "newer_id": b}
        review = (await client.get("/api/v1/handoffs/review", headers=AUTH_HEADER)).json()
    assert review["conflicts"] == []
    assert consolidate.candidate_pairs(db) == []
