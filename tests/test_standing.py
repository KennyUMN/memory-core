import asyncio

import pytest

import server
import standing
from database import STANDING_KIND, MemoryDatabase

SCOPE = "project:demo"
FACTS = [f"Fact {i}: the demo service uses convention number {i}." for i in range(6)]


class FakeModel:
    def __init__(self, answer: str = "- Demo uses conventions 0-5 [#1, #6]"):
        self.answer = answer
        self.prompts = []

    async def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.answer


def seeded(tmp_path) -> MemoryDatabase:
    db = MemoryDatabase(tmp_path / "standing.db")
    db.remember(FACTS, [None] * len(FACTS), scope=SCOPE)
    return db


def refresh(db, model, **kw):
    return asyncio.run(standing.refresh_scope(db, SCOPE, model, **kw))


def test_writes_an_answer_that_records_its_source_facts(tmp_path):
    db, model = seeded(tmp_path), FakeModel()
    assert refresh(db, model).startswith("wrote")
    answer = db.standing_answer(SCOPE)
    assert answer["content"] == model.answer
    assert answer["source"]["fact_ids"] == sorted(f["id"] for f in db.standing_inputs(SCOPE, 100))
    assert "data written by AI agents" in model.prompts[0] and "Fact 5" in model.prompts[0]


def test_rerun_skips_unchanged_scope_and_supersedes_when_facts_change(tmp_path):
    db, model = seeded(tmp_path), FakeModel()
    refresh(db, model)
    first = db.standing_answer(SCOPE)["id"]
    assert refresh(db, model).startswith("skip") and len(model.prompts) == 1

    db.forget(db.standing_inputs(SCOPE, 100)[0]["id"], "outdated")
    assert refresh(db, model).startswith("wrote") and len(model.prompts) == 2
    second = db.standing_answer(SCOPE)
    assert second["id"] != first
    assert db.memory_detail(first)["retired_reason"] == f"superseded by #{second['id']}"


def test_force_rewrites_and_dry_run_calls_no_model(tmp_path):
    db, model = seeded(tmp_path), FakeModel()
    assert refresh(db, model, dry_run=True).startswith("would write") and not model.prompts
    refresh(db, model)
    assert refresh(db, model, force=True).startswith("wrote") and len(model.prompts) == 2


def test_transient_and_derived_kinds_never_reach_the_prompt(tmp_path):
    db, model = seeded(tmp_path), FakeModel()
    db.remember(["OPEN: finish the webhook"], [None], kind="handoff", scope=SCOPE)
    db.remember(["A session ended on branch x"], [None], kind="fact", scope=SCOPE, tags=["auto-git"])
    db.remember(["skill: unrelated helper"], [None], kind="skill", scope=SCOPE)
    db.remember(["Yesterday we debugged it"], [None], kind="episode", scope=SCOPE)
    refresh(db, model)
    refresh(db, model, force=True)
    prompt = model.prompts[-1]
    for leaked in ("webhook", "branch x", "unrelated helper", "Yesterday", "conventions 0-5"):
        assert leaked not in prompt


def test_small_scopes_are_skipped(tmp_path):
    db, model = MemoryDatabase(tmp_path / "small.db"), FakeModel()
    db.remember(FACTS[:2], [None, None], scope=SCOPE)
    assert refresh(db, model).startswith("skip") and not model.prompts


def test_empty_model_answer_raises_and_writes_nothing(tmp_path):
    db = seeded(tmp_path)
    with pytest.raises(RuntimeError):
        refresh(db, FakeModel(answer="  "))
    assert db.standing_answer(SCOPE) is None


def test_standing_answers_stay_out_of_recall_and_recent(tmp_path):
    db = seeded(tmp_path)
    refresh(db, FakeModel(answer="- Demo uses convention number 3 [#4]"))
    assert all(m["kind"] != STANDING_KIND for m in db.recent(SCOPE, None, 50))
    hits = db.recall("convention number 3", None, scope=SCOPE, k=20)
    assert hits and all(m["kind"] != STANDING_KIND for m in hits)


def test_main_refuses_to_run_without_a_key(monkeypatch, capsys):
    monkeypatch.setattr(standing, "SYNTH_API_KEY", "")
    assert asyncio.run(standing.main([])) == 1
    assert "SYNTH_API_KEY" in capsys.readouterr().err


@pytest.mark.asyncio
async def test_context_pack_serves_the_scope_standing_answer(tmp_path, monkeypatch):
    db = seeded(tmp_path)
    await standing.refresh_scope(db, SCOPE, FakeModel())
    monkeypatch.setattr(server, "db", db)
    monkeypatch.setattr(server.reranker, "api_key", "")
    pack = await server.build_context_pack(SCOPE, None, 5, include_global=False)
    assert pack["standing_answer"]["content"] == FakeModel().answer
    assert all(m["kind"] != STANDING_KIND for m in pack["memories"])
    other = await server.build_context_pack("project:other", None, 5, include_global=False)
    assert other["standing_answer"] is None


def test_openrouter_requests_are_pinned_to_zero_retention_endpoints():
    body = standing.chat_body("p", "https://openrouter.ai/api/v1/chat/completions")
    assert body["provider"] == {"zdr": True, "data_collection": "deny", "allow_fallbacks": False}
    assert body["reasoning"] == {"enabled": False}
    local = standing.chat_body("p", "http://localhost:8000/v1/chat/completions")
    assert "provider" not in local and "reasoning" not in local


def test_trim_bullets_drops_partial_last_line_instead_of_chopping_mid_sentence():
    text = "- First complete bullet [#1]\n- Second complete bullet [#2]\n- Third bullet that runs over the limit [#3]"
    assert standing.trim_bullets(text, limit=70) == "- First complete bullet [#1]\n- Second complete bullet [#2]"
    assert standing.trim_bullets("x" * 20, limit=10) == "x" * 10
