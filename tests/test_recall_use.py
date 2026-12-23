import io
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest
from httpx import ASGITransport

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hooks"))
import recall_use  # noqa: E402
import session_end  # noqa: E402
from session_context import DATA_NOTICE  # noqa: E402

import server  # noqa: E402
from reranker import RerankError  # noqa: E402
from usage import MUTE_MIN_SESSIONS, MUTE_WINDOW_DAYS, LoggedDatabase, summarize_boost_rerank  # noqa: E402

AUTH = {"Authorization": "Bearer replace-with-a-long-random-token-for-claude-code"}


def injection(*ids):
    text = "memory-core recall for this prompt (project:x):\n  " + DATA_NOTICE + "\n" + "".join(
        f"  #{i} [project:x] fact {i}\n" for i in ids)
    return {"type": "attachment", "attachment": {"type": "hook_additional_context", "content": [text]}}


def said(text):
    return {"type": "assistant", "message": {"content": [{"type": "text", "text": text}]}}


def tool(name, input_):
    return {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": name, "input": input_}]}}


def saved(*ids):
    result = json.dumps({"saved_ids": list(ids)})
    return {"type": "user", "message": {"content": [{"type": "tool_result", "content": result}]}}


def transcript(*entries):
    return [json.dumps(e) for e in entries]


def test_counts_only_precise_use_after_injection():
    lines = transcript(
        said("Earlier note about #5 before anything was injected."),
        injection(5, 6, 7),
        said("Per #5 the deploy copies files. Also 10 tests and 7 retries."),
        tool("mcp__memory-core__memory_forget", {"id": 6, "reason": "stale"}),
        said("#999 is not something recall gave us."),
        saved(42),
        injection(42),
        said("Saved it as #42."),
    )
    used, injected = recall_use.used_ids(lines)
    assert used == [5, 6]
    assert injected == [5, 6, 7]


def test_actions_inside_scripts_and_supersedes_count():
    lines = transcript(
        injection(11, 12, 13),
        tool("REPL", {"code": "await tools['mcp__memory-core__memory_verify']({id: 11, ok: true})"}),
        tool("mcp__memory-core__memory_remember", {"facts": ["new"], "supersedes": 12}),
        tool("Bash", {"command": "echo id: 13"}),
    )
    assert recall_use.used_ids(lines)[0] == [11, 12]


def test_opening_the_full_text_counts_as_use():
    lines = transcript(
        injection(21, 22, 23, 24),
        tool("mcp__memory-core__memory_get", {"ids": [21, 99]}),
        tool("REPL", {"code": "await tools['mcp__memory-core__memory_get']({ids: [22]}); api('memory_get', '{\"ids\": [23]}')"}),
        tool("Bash", {"command": "echo ids: [24]"}),
    )
    assert recall_use.used_ids(lines)[0] == [21, 22, 23]


def agy(type_, source="MODEL", **fields):
    return {"type": type_, "source": source, **fields}


def agy_call(name, arguments):
    return {"name": "call_mcp_tool", "args": {"Arguments": json.dumps(arguments), "ServerName": '"memory-core"',
                                              "ToolName": json.dumps(name)}}


def agy_transcript():
    brief = injection(31, 32, 33, 34)["attachment"]["content"][0]
    return transcript(
        agy("SYSTEM_MESSAGE", "SYSTEM_SDK", content="injected by a PreInvocation hook:\n" + brief),
        agy("PLANNER_RESPONSE", tool_calls=[agy_call("memory_forget", {"id": 31, "reason": "done"}),
                                            agy_call("memory_get", {"ids": [32]})]),
        agy("GENERIC", content=json.dumps({"saved_ids": [34]})),
        agy("PLANNER_RESPONSE", content="Saved as #34."),
    )


def test_antigravity_transcripts_are_read_too():
    used, injected, exposures = recall_use.used_with_exposures(agy_transcript())
    assert (used, injected) == ([31, 32], [31, 32, 33])
    assert exposures[0] == {"id": 31, "channel": "prompt_recall", "rank": 1}


def test_antigravity_stop_reports_use_without_writing_a_baton(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.jsonl"
    path.write_text("\n".join(agy_transcript()))
    calls = []
    monkeypatch.setattr(session_end, "api", lambda *a: calls.append(a) or {})
    monkeypatch.setattr(session_end, "run", lambda *a: pytest.fail("a turn end must not write a baton"))
    monkeypatch.setenv("MEMORY_CORE_URL", "http://x")
    monkeypatch.setenv("MEMORY_CORE_TOKEN", "t")
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(
        {"hookEventName": "Stop", "conversationId": "c1", "transcriptPath": str(path), "cwd": str(tmp_path)})))
    assert session_end.main() == 0
    assert json.loads(capsys.readouterr().out) == {}
    assert [(c[2], c[3]["ids"], c[3]["session_id"]) for c in calls] == [("/api/v1/used", [31, 32], "c1")]


def test_a_later_report_replaces_the_sessions_earlier_one(db):
    db.log_use([], injected=1, session_id="s1", injected_ids=[1])
    db.log_use([], injected=1, session_id="s2", injected_ids=[1])
    db.log_use([1], injected=1, session_id="s1", injected_ids=[1])
    assert db.acted_map() == {1: {"injected": 2, "used": 1}}


def show(db, mid, sessions, used=(), signal=2, prefix="m"):
    for n in range(sessions):
        db.log_use(list(used), injected=1, session_id=f"{prefix}{n}", injected_ids=[mid], signal=signal)


def test_facts_shown_often_and_never_used_are_muted(db):
    show(db, 1, MUTE_MIN_SESSIONS - 1)
    assert db.muted_ids() == set()
    show(db, 1, 1, prefix="last")
    assert db.muted_ids() == {1}
    assert db.muted_ids(datetime.now(timezone.utc) + timedelta(days=MUTE_WINDOW_DAYS + 1)) == set()
    db.verify(1)
    assert db.muted_ids() == set()


def test_one_use_keeps_a_fact_unmuted(db):
    show(db, 1, MUTE_MIN_SESSIONS)
    show(db, 1, 1, used=[1], prefix="hit")
    assert db.muted_ids() == set()


def test_older_reports_and_guiding_kinds_never_mute(db):
    decision = db.remember(["always use uv"], [None], scope="project:x", kind="decision")["saved_ids"][0]
    show(db, 1, MUTE_MIN_SESSIONS, signal=1)
    show(db, decision, MUTE_MIN_SESSIONS, prefix="d")
    assert db.muted_ids() == set()


@pytest.mark.asyncio
async def test_briefs_skip_muted_facts_and_backfill_while_mcp_and_browse_still_show_them(db):
    fresh = db.remember(["two"], [None], scope="project:x")["saved_ids"][0]
    show(db, fresh, MUTE_MIN_SESSIONS)
    async with httpx.AsyncClient(transport=ASGITransport(app=server.app), base_url="http://test") as client:
        body = {"scope": "project:x", "k": 1, "include_global": False}
        pack = (await client.post("/api/v1/context-pack", headers=AUTH, json=body)).json()
        rows = (await client.get("/api/v1/browse?scope=project:x", headers=AUTH)).json()["items"]
    assert [m["id"] for m in pack["memories"]] == [1] and pack["muted_memories"] == [fresh]
    assert {r["id"]: r["muted"] for r in rows} == {1: False, fresh: True}
    token = server.current_source.set("mcp")
    try:
        asked = await server.build_context_pack("project:x", None, 1, include_global=False)
    finally:
        server.current_source.reset(token)
    assert [m["id"] for m in asked["memories"]] == [fresh]


def test_report_use_posts_counts_for_the_transcript(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_text("\n".join(transcript(injection(3, 4), said("Using #4."))) + "\nnot json\n")
    calls = []
    out = session_end.report_use(json.dumps({"transcript_path": str(path), "session_id": "abc"}),
                                 {"MEMORY_CORE_URL": "http://x", "MEMORY_CORE_TOKEN": "t"},
                                 post=lambda *a: calls.append(a) or {})
    assert out == "used 1 of 2"
    assert calls[0][2:] == ("/api/v1/used", {"ids": [4], "injected": 2, "session_id": "abc",
                                              "signal": 2, "injected_ids": [3, 4],
                                              "injected_exposures": [
                                                  {"id": 3, "channel": "prompt_recall", "rank": 1},
                                                  {"id": 4, "channel": "prompt_recall", "rank": 2},
                                              ]})


def test_report_use_stays_quiet_without_injections(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_text("\n".join(transcript(said("#4"))))
    calls = []
    env = {"MEMORY_CORE_URL": "http://x", "MEMORY_CORE_TOKEN": "t"}
    assert session_end.report_use(json.dumps({"transcript_path": str(path)}), env, post=lambda *a: calls.append(a)) == ""
    assert session_end.report_use(json.dumps({"transcript_path": str(tmp_path / "missing")}), env) == ""
    assert calls == []


@pytest.fixture
def db(tmp_path, monkeypatch):
    real = LoggedDatabase(tmp_path / "use.db")
    real.remember(["one"], [None], scope="project:x")
    monkeypatch.setattr(server, "db", real)
    return real


async def post_used(body):
    async with httpx.AsyncClient(transport=ASGITransport(app=server.app), base_url="http://test") as client:
        return await client.post("/api/v1/used", headers=AUTH, json=body)


@pytest.mark.asyncio
async def test_used_endpoint_logs_known_ids_and_counts_them(db):
    resp = await post_used({"ids": [1, 1, 999], "injected": 4, "session_id": "s1"})
    assert resp.status_code == 200
    assert resp.json() == {"logged": [1]}
    stats = db.usage_stats(days=1)
    assert (stats["used"], stats["injected"]) == (1, 4)


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [
    {"ids": ["x"], "injected": 1},
    {"ids": [0], "injected": 1},
    {"ids": list(range(1, 200)), "injected": 1},
    {"ids": [1], "injected": -1},
])
async def test_used_endpoint_rejects_bad_input(db, body):
    assert (await post_used(body)).status_code == 422


@pytest.mark.asyncio
async def test_used_breakdown_attributes_injections_by_scope_and_kind(db):
    other = db.remember(["two"], [None], scope="project:y", kind="handoff")["saved_ids"][0]
    assert other == 2
    resp = await post_used({"ids": [1], "injected": 2, "session_id": "s1", "injected_ids": [1, 2, 999]})
    assert resp.status_code == 200 and resp.json() == {"logged": [1]}
    stats = db.usage_stats(days=1)
    assert (stats["used"], stats["injected"]) == (1, 2)
    assert stats["acted_by_scope"] == {
        "project:x": {"injected": 1, "used": 1},
        "project:y": {"injected": 1, "used": 0},
    }
    assert stats["acted_by_kind"] == {
        "fact": {"injected": 1, "used": 1},
        "handoff": {"injected": 1, "used": 0},
    }


@pytest.mark.asyncio
async def test_acted_per_memory_and_map_count_injections_per_id(db):
    other = db.remember(["two"], [None], scope="project:y", kind="handoff")["saved_ids"][0]
    assert other == 2
    await post_used({"ids": [1], "injected": 2, "session_id": "s1", "injected_ids": [1, 2]})
    await post_used({"ids": [], "injected": 1, "session_id": "s2",
                     "injected_exposures": [{"id": 1, "channel": "prompt_recall", "rank": 2}]})
    stats = db.usage_stats(days=1)
    assert stats["acted_per_memory"] == {
        "1": {"injected": 2, "used": 1},
        "2": {"injected": 1, "used": 0},
    }
    assert db.acted_map()[1] == {"injected": 2, "used": 1}
    assert db.memory_detail(1)["injected"] == 2 and db.memory_detail(1)["used"] == 1


@pytest.mark.asyncio
async def test_used_breakdown_is_empty_for_count_only_reports(db):
    resp = await post_used({"ids": [1], "injected": 3, "session_id": "s1"})
    assert resp.status_code == 200
    stats = db.usage_stats(days=1)
    assert (stats["used"], stats["injected"]) == (1, 3)
    assert stats["acted_by_scope"] == {} and stats["acted_by_kind"] == {}


@pytest.mark.asyncio
async def test_used_breakdown_floors_at_a_30_day_window(db):
    resp = await post_used({"ids": [1], "injected": 1, "session_id": "s1", "injected_ids": [1]})
    assert resp.status_code == 200
    old_ts = (datetime.now(timezone.utc) - timedelta(days=20)).isoformat()
    with db._get_conn() as conn:
        conn.execute("UPDATE events SET ts = ? WHERE type = 'used'", (old_ts,))
    stats = db.usage_stats(days=7)
    assert (stats["used"], stats["injected"]) == (0, 0)  # aggregate stays in the requested window
    assert stats["acted_days"] == 30
    assert stats["acted_by_scope"] == {"project:x": {"injected": 1, "used": 1}}
    assert stats["acted_by_kind"] == {"fact": {"injected": 1, "used": 1}}


def test_acted_boost_is_inert_below_the_evidence_threshold(db):
    db.log_use([1], injected=1, injected_ids=[1])
    assert db.acted_scope_rates() == {}
    rows = [{"id": 1, "scope": "project:x", "rrf_score": 0.010}, {"id": 2, "scope": "global", "rrf_score": 0.012}]
    boosted = db.apply_acted_boost(rows)
    assert [r["id"] for r in boosted] == [1, 2]  # untouched, order and scores alike
    assert [r["rrf_score"] for r in boosted] == [0.010, 0.012]


def test_acted_boost_nudges_only_scopes_with_a_proven_rate(db):
    # 26 attributed injections in project:x, 20 acted on (~77%); global stays unproven.
    glob = db.remember(["g"], [None], scope="global")["saved_ids"][0]
    for _ in range(20):
        db.log_use([1], injected=1, injected_ids=[1])
    for _ in range(6):
        db.log_use([], injected=1, injected_ids=[1])
    rates = db.acted_scope_rates()
    assert rates["project:x"] == pytest.approx(20 / 26)
    assert "global" not in rates
    rows = [{"id": 1, "scope": "project:x", "rrf_score": 0.010},
            {"id": glob, "scope": "global", "rrf_score": 0.012},
            {"id": 3, "scope": "project:x", "rrf_score": 0.001}]
    boosted = db.apply_acted_boost(rows)
    # 0.010 + 0.004 = 0.014 edges past the unproven 0.012; the weak project:x row stays last.
    assert [r["id"] for r in boosted] == [1, glob, 3]
    assert boosted[0]["rrf_score"] == pytest.approx(0.014)
    assert boosted[1]["rrf_score"] == pytest.approx(0.012)


def test_recall_logs_the_boosted_order_agents_received(db):
    for _ in range(20):
        db.log_use([1], injected=1, injected_ids=[1])
    emb = [1.0] + [0.0] * 1023
    a = db.remember(["alpha fact about deployments"], [emb], scope="project:x")["saved_ids"][0]
    b = db.remember(["beta fact about deployments more words here"], [emb], scope="global")["saved_ids"][0]
    results = db.recall("deployments", emb, scope=None, k=2)
    with db._get_conn() as conn:
        logged = conn.execute(
            "SELECT result_ids FROM events WHERE type = 'recall' ORDER BY id DESC LIMIT 1").fetchone()[0]
    assert json.loads(logged)[:2] == [r["id"] for r in results]
    assert {a, b} == {r["id"] for r in results}


def test_acted_scope_rates_are_cached_until_new_evidence_arrives(db):
    for _ in range(20):
        db.log_use([1], injected=1, injected_ids=[1])
    first = db.acted_scope_rates()
    assert first == {"project:x": 1.0}
    cached = db._acted_rates_caches[30]
    assert db.acted_scope_rates() == first
    assert db._acted_rates_caches[30] is cached  # same entry object, no recompute
    db.log_use([], injected=1, injected_ids=[1])  # fresh evidence must bust the cache at once
    assert db.acted_scope_rates()["project:x"] == pytest.approx(20 / 21)


def test_acted_rates_cache_keeps_windows_independent(db):
    for _ in range(20):
        db.log_use([1], injected=1, injected_ids=[1])
    db.acted_scope_rates(30)
    entry30 = db._acted_rates_caches[30]
    db.acted_scope_rates(7)
    assert db._acted_rates_caches[30] is entry30  # the 7-day call did not evict the 30-day entry
    assert db._acted_rates_caches[7][3] == {"project:x": 1.0}


def test_acted_cache_status_reports_liveness_and_boosted_scopes(db):
    cold = db.acted_cache_status()  # never computes: a cold health poll stays cheap and empty
    assert cold == {"boosted_scopes": [], "boosted_rates": {}, "nearest_miss": None,
                    "rates_cached_at": None, "newest_used_at": None}
    for _ in range(20):
        db.log_use([1], injected=1, injected_ids=[1])
    db.acted_scope_rates()
    status = db.acted_cache_status()
    assert status["boosted_scopes"] == ["project:x"]
    assert status["boosted_rates"] == {"project:x": 1.0}
    assert status["rates_cached_at"] is not None and status["newest_used_at"] is not None


def test_acted_cache_status_always_reports_the_30_day_window(db):
    for _ in range(20):
        db.log_use([1], injected=1, injected_ids=[1])
    db.acted_scope_rates(30)  # warm the window health reports; status itself never computes
    db.acted_scope_rates(7)  # a stray narrow-window call must not skew health reporting
    status = db.acted_cache_status()
    assert status["boosted_scopes"] == ["project:x"]
    db.acted_scope_rates(90)
    assert db.acted_cache_status()["boosted_scopes"] == ["project:x"]


def test_acted_rates_cache_is_bounded_and_keeps_the_30_day_entry(db):
    for _ in range(20):
        db.log_use([1], injected=1, injected_ids=[1])
    db.acted_scope_rates(30)
    entry30 = db._acted_rates_caches[30]
    for w in (7, 13, 21, 45, 60, 90):
        db.acted_scope_rates(w)
    assert 30 in db._acted_rates_caches and db._acted_rates_caches[30] is entry30
    assert len(db._acted_rates_caches) <= 4


def test_acted_cache_status_names_the_nearest_miss(db):
    other = db.remember(["two"], [None], scope="project:y")["saved_ids"][0]
    for _ in range(20):
        db.log_use([1], injected=1, injected_ids=[1])  # project:x boosted at 100%
    for _ in range(18):
        db.log_use([other], injected=1, injected_ids=[other])  # project:y: 18/20 injections
    db.acted_scope_rates(30)
    status = db.acted_cache_status()
    assert status["boosted_scopes"] == ["project:x"]
    assert status["nearest_miss"] == {"injections": {"scope": "project:y", "detail": "18/20 injections"}}
    for _ in range(2):
        db.log_use([], injected=1, injected_ids=[other])  # now 18/20 acted = 90% rate, clears both
    db.acted_scope_rates(30)  # newer evidence busts the cached window on the next rates call
    status = db.acted_cache_status()
    assert status["boosted_scopes"] == ["project:x", "project:y"]
    assert status["nearest_miss"] is None


def test_acted_cache_status_reports_both_nearest_misses(db):
    near_inj = db.remember(["two"], [None], scope="project:y")["saved_ids"][0]
    near_rate = db.remember(["three"], [None], scope="project:z")["saved_ids"][0]
    for _ in range(20):
        db.log_use([1], injected=1, injected_ids=[1])  # project:x boosted
    for _ in range(19):
        db.log_use([near_inj], injected=1, injected_ids=[near_inj])  # 19/20 injections, 100%
    for _ in range(11):
        db.log_use([near_rate], injected=1, injected_ids=[near_rate])
    for _ in range(9):
        db.log_use([], injected=1, injected_ids=[near_rate])  # 20 injections, 11/20 = 55% acted
    db.acted_scope_rates(30)
    status = db.acted_cache_status()
    assert status["nearest_miss"] == {
        "injections": {"scope": "project:y", "detail": "19/20 injections"},
        "rate": {"scope": "project:z", "detail": "0.55 acted rate"},
    }


def test_log_use_survives_reusing_one_list_for_both_batches(db):
    same = [1]
    assert db.log_use(same, injected=1, injected_ids=same) == [1]
    with db._get_conn() as conn:
        detail = conn.execute(
            "SELECT json_extract(detail, '$.injected_ids') FROM events WHERE type = 'used' ORDER BY id DESC LIMIT 1"
        ).fetchone()[0]
    assert json.loads(detail) == [1]


def test_usage_stats_marks_boosted_scopes(db):
    for _ in range(20):
        db.log_use([1], injected=1, injected_ids=[1])
    for _ in range(6):
        db.log_use([], injected=1, injected_ids=[1])
    stats = db.usage_stats(days=1)
    assert stats["acted_boosted_scopes"] == ["project:x"]
    db.log_use([], injected=1, injected_ids=[1])
    db.log_use([], injected=1, injected_ids=[1])
    db.log_use([], injected=1, injected_ids=[1])  # 20/29 ≈ 69% still clears; add more misses below
    for _ in range(8):
        db.log_use([], injected=1, injected_ids=[1])
    assert db.usage_stats(days=1)["acted_boosted_scopes"] == []  # 20/37 ≈ 54% drops out


@pytest.mark.asyncio
async def test_used_with_no_known_ids_still_logs_the_empty_injection_list(db):
    # A session that acted on missing ids but did inject known ones must still record attribution.
    resp = await post_used({"ids": [999], "injected": 1, "session_id": "s1", "injected_ids": [1]})
    assert resp.status_code == 200 and resp.json() == {"logged": []}
    stats = db.usage_stats(days=1)
    assert stats["acted_by_scope"] == {"project:x": {"injected": 1, "used": 0}}


def test_used_with_exposures_tags_channel_and_per_block_rank():
    startup = (
        f"memory-core (project:x):\n  {DATA_NOTICE}\n"
        "- Open handoffs:\n  #10 handoff\n"
        "- Active repo memories:\n  #20 active one\n"
    )
    combined_resume_and_recall = (
        f"memory-core resume context (project:x):\n  {DATA_NOTICE}\n"
        "  Open handoffs:\n  #30 [handoff] resume item\n"
        f"memory-core recall for this prompt (project:x):\n  {DATA_NOTICE}\n"
        "  #40 [project:x] recall top\n  #20 [project:x] duplicate keeps first exposure\n"
    )
    lines = transcript(
        {"type": "attachment", "attachment": {"content": [startup]}},
        {"type": "attachment", "attachment": {"content": [combined_resume_and_recall]}},
        said("Used #10 and #40."),
        saved(30),
    )
    used, injected, exposures = recall_use.used_with_exposures(lines)
    assert used == [10, 40]
    assert injected == [10, 20, 40]
    assert exposures == [
        {"id": 10, "channel": "session_start", "rank": 1},
        {"id": 20, "channel": "session_start", "rank": 2},
        {"id": 40, "channel": "prompt_recall", "rank": 1},
    ]


def test_report_use_keeps_exposures_aligned_with_stride_sampled_ids(tmp_path):
    ids = list(range(1, 251))
    path = tmp_path / "big.jsonl"
    path.write_text("\n".join(transcript(injection(*ids), said("Used #1."))))
    calls = []
    session_end.report_use(json.dumps({"transcript_path": str(path), "session_id": "big"}),
                           {"MEMORY_CORE_URL": "http://x", "MEMORY_CORE_TOKEN": "t"},
                           post=lambda *a: calls.append(a) or {})
    body = calls[0][3]
    assert len(body["injected_ids"]) == 2 * session_end.MAX_USED_IDS
    assert [e["id"] for e in body["injected_exposures"]] == body["injected_ids"]
    assert body["injected_exposures"][0] == {"id": 1, "channel": "prompt_recall", "rank": 1}


@pytest.mark.asyncio
async def test_used_endpoint_attributes_channel_and_rank_buckets(db):
    m2 = db.remember(["two"], [None], scope="project:x")["saved_ids"][0]
    m3 = db.remember(["three"], [None], scope="project:x")["saved_ids"][0]
    m4 = db.remember(["four"], [None], scope="project:x")["saved_ids"][0]
    resp = await post_used({
        "ids": [1, m3],
        "injected": 4,
        "session_id": "s1",
        "injected_ids": [1, m2, m3, m4, 999],
        "injected_exposures": [
            {"id": 1, "channel": "session_start", "rank": 1},
            {"id": m2, "channel": "session_start", "rank": 5},
            {"id": m3, "channel": "prompt_recall", "rank": 2},
            {"id": m4, "channel": "resume", "rank": 3},
            {"id": 999, "channel": "resume", "rank": 1},
        ],
    })
    assert resp.status_code == 200 and resp.json() == {"logged": [1, m3]}
    stats = db.usage_stats(days=1)
    assert stats["acted_by_channel"] == {
        "session_start": {"injected": 2, "used": 1},
        "prompt_recall": {"injected": 1, "used": 1},
        "resume": {"injected": 1, "used": 0},
    }
    assert stats["acted_by_rank"] == {
        "rank 1": {"injected": 1, "used": 1},
        "rank 4+": {"injected": 1, "used": 0},
        "rank 2": {"injected": 1, "used": 1},
        "rank 3": {"injected": 1, "used": 0},
    }


@pytest.mark.asyncio
async def test_used_endpoint_rejects_bad_exposure_payloads(db):
    assert (await post_used({"ids": [], "injected": 1, "injected_exposures": [
        {"id": 1, "channel": "bogus", "rank": 1},
    ]})).status_code == 422
    assert (await post_used({"ids": [], "injected": 1, "injected_exposures": [
        {"id": 1, "channel": "resume", "rank": 0},
    ]})).status_code == 422


@pytest.mark.asyncio
async def test_used_exposures_without_injected_ids_still_populate_attribution(db):
    resp = await post_used({
        "ids": [1],
        "injected": 1,
        "session_id": "s1",
        "injected_exposures": [{"id": 1, "channel": "prompt_recall", "rank": 1}],
    })
    assert resp.status_code == 200
    stats = db.usage_stats(days=1)
    assert stats["acted_by_scope"] == {"project:x": {"injected": 1, "used": 1}}
    assert stats["acted_by_channel"] == {"prompt_recall": {"injected": 1, "used": 1}}
    assert stats["acted_by_rank"] == {"rank 1": {"injected": 1, "used": 1}}


def test_summarize_boost_rerank_counts_survived_and_overwritten_top_k_promotions():
    boosted = [{"id": 2}, {"id": 1}, {"id": 3}, {"id": 4}]
    # id 2 promoted from rank 1 -> 0 (in top-2); id 4 promoted from rank 3 -> 2 (outside top-2)
    assert summarize_boost_rerank({4: 3}, boosted, [{"id": 1}, {"id": 2}], k=2) is None
    assert summarize_boost_rerank({2: 1}, boosted, [{"id": 2}, {"id": 1}], k=2) == {
        "promoted": 1, "survived": 1, "overwritten": 0,
    }
    assert summarize_boost_rerank({2: 1}, boosted, [{"id": 1}, {"id": 2}], k=2) == {
        "promoted": 1, "survived": 0, "overwritten": 1,
    }
    assert summarize_boost_rerank({2: 1}, boosted, [{"id": 1}, {"id": 3}], k=2) == {
        "promoted": 1, "survived": 0, "overwritten": 1,
    }


@pytest.mark.asyncio
async def test_recall_ranked_logs_boost_overwrite_and_aggregates_in_usage_stats(db, monkeypatch):
    # Prove project:x so apply_acted_boost nudges its row past global in candidate order.
    for _ in range(20):
        db.log_use([1], injected=1, injected_ids=[1])
    emb = [1.0] + [0.0] * 1023
    glob_id = db.remember(["deploy checklist alpha"], [emb], scope="global")["saved_ids"][0]
    proj_id = db.remember(["deploy checklist beta"], [emb], scope="project:x")["saved_ids"][0]
    base_rows = [
        {"id": glob_id, "scope": "global", "content": "deploy checklist alpha", "similarity": 0.9, "rrf_score": 0.012},
        {"id": proj_id, "scope": "project:x", "content": "deploy checklist beta", "similarity": 0.9, "rrf_score": 0.010},
    ]
    monkeypatch.setattr(LoggedDatabase, "recall_candidates_with_promotions",
                        lambda self, *a, **kw: self.apply_acted_boost_with_promotions(base_rows))
    monkeypatch.setattr(server.reranker, "api_key", "test-key")

    # 1. A clear cross-encoder margin still wins: the RRF blend only breaks near-ties, so a
    # 0.55 relevance gap overwrites the boost exactly as before.
    async def overwrite_rerank(_query, _docs):
        return [(1, 0.95), (0, 0.40)]
    monkeypatch.setattr(server.reranker, "rerank", overwrite_rerank)
    res1 = await server.recall_ranked("deploy", emb, k=2, scope=None)
    assert [r["id"] for r in res1] == [glob_id, proj_id]

    # 1b. A near-tie now survives: boosted RRF order breaks the tie instead of pure relevance.
    # Gap 0.002 < weight(0.05) * rrf-share diff (0.05 * 0.002/0.014 = 0.0071).
    async def near_tie_rerank(_query, _docs):
        return [(1, 0.502), (0, 0.500)]
    monkeypatch.setattr(server.reranker, "rerank", near_tie_rerank)
    res_tie = await server.recall_ranked("deploy", emb, k=2, scope=None)
    assert [r["id"] for r in res_tie] == [proj_id, glob_id]
    assert res_tie[0]["rerank_score"] == 0.5

    # 2. Cross-encoder agrees with the boost (keeps proj on top), also while degraded to BM25.
    async def keep_rerank(_query, _docs):
        return [(0, 0.95), (1, 0.40)]
    monkeypatch.setattr(server.reranker, "rerank", keep_rerank)
    res2 = await server.recall_ranked("deploy", None, k=2, scope=None)
    assert [r["id"] for r in res2] == [proj_id, glob_id]

    # 3. Reranker error falls back to RRF without logging a false overwrite/survival.
    async def failing_rerank(_query, _docs):
        raise RerankError("down")
    monkeypatch.setattr(server.reranker, "rerank", failing_rerank)
    await server.recall_ranked("deploy", emb, k=2, scope=None)

    stats = db.usage_stats(days=1)
    assert stats["boost_rerank"] == {"recalls": 3, "promoted": 3, "survived": 2, "overwritten": 1}
    with db._get_conn() as conn:
        details = [json.loads(r[0]) if r[0] else None for r in conn.execute(
            "SELECT detail FROM events WHERE type = 'recall' ORDER BY id")]
    assert details[0] == {"boost_rerank": {"promoted": 1, "survived": 0, "overwritten": 1}}
    assert details[1] == {"boost_rerank": {"promoted": 1, "survived": 1, "overwritten": 0}}
    assert details[2] == {"degraded": "bm25_only", "boost_rerank": {"promoted": 1, "survived": 1, "overwritten": 0}}
    assert details[3] == {}


def test_exposures_carry_the_time_of_their_first_injection():
    lines = transcript(
        {**injection(1), "timestamp": "2026-12-23T01:02:03.456Z"},
        {**injection(1, 2), "timestamp": "2026-12-23T02:00:00.000Z"},
        {**injection(3), "timestamp": "yesterday"},
        agy("SYSTEM_MESSAGE", "SYSTEM_SDK", content=injection(4)["attachment"]["content"][0], created_at="2026-12-23T03:00:00Z"),
    )
    exposures = recall_use.used_with_exposures(lines)[2]
    assert [e.get("at") for e in exposures] == ["2026-12-23T01:02:03.456Z", "2026-12-23T02:00:00.000Z", None, "2026-12-23T03:00:00Z"]
    assert "at" not in exposures[2]


@pytest.mark.asyncio
async def test_used_endpoint_stores_injection_times_and_rejects_bad_ones(db):
    exposure = {"id": 1, "channel": "resume", "rank": 1}
    body = {"ids": [], "injected": 1, "injected_exposures": [{**exposure, "at": "2026-12-23T01:02:03Z"}]}
    assert (await post_used(body)).status_code == 200
    stored = db.events(type_="used")["items"][0]["detail"]["injected_exposures"]
    assert stored == [{**exposure, "at": "2026-12-23T01:02:03Z"}]
    body["injected_exposures"] = [{**exposure, "at": "soon"}]
    assert (await post_used(body)).status_code == 422


def test_memory_detail_lists_the_sessions_that_received_it(db):
    other = db.remember(["two"], [None], scope="project:x")["saved_ids"][0]
    at = "2026-12-23T01:02:03Z"
    db.log_use([1], injected=1, session_id="s1", injected_ids=[1],
               injected_exposures=[{"id": 1, "channel": "resume", "rank": 2, "at": at}])
    db.log_use([], injected=2, session_id="s2", injected_ids=[1, other])
    db.log_use([other], injected=1, session_id="s3", injected_ids=[other])
    detail = db.memory_detail(1)
    assert [(s["session_id"], s["used"], s["channel"], s["rank"], s["at"], s["position"]) for s in detail["sessions"]] == [
        ("s2", False, None, None, None, 1), ("s1", True, "resume", 2, at, 2)]
    assert all(e["type"] != "used" for e in detail["events"])


def test_standing_brief_exposures_and_cited_fact_attribution():
    startup = (
        f"memory-core (project:x):\n  {DATA_NOTICE}\n"
        "- Open handoffs for this repo:\n  #90 open work\n"
        "- Standing brief (summary of 5 repo facts, 2026-12-22):\n"
        "  #300 - Deploy uses make deploy [#10, #11]\n"
        "    - Nightly cron runs at 19:45 UTC [#12]\n"
        "- Not checked for 30+ days:\n  #12 [project:x] stale fact\n"
    )
    legacy = (
        f"memory-core (project:y):\n  {DATA_NOTICE}\n"
        "- Standing brief #301 (summary of 2 repo facts, 2026-12-22): - Old summary [#13]\n"
    )
    # Acting on cited #10 (via memory_get) credits #300; #10/#11/#13 are never inflated into injected.
    lines = transcript(
        {"type": "attachment", "attachment": {"content": [startup]}},
        tool("mcp__memory-core__memory_get", {"ids": [10]}),
        {"type": "attachment", "attachment": {"content": [legacy]}},
        said("Checked #13."),
    )
    used, injected, exposures = recall_use.used_with_exposures(lines)
    assert injected == [12, 90, 300, 301]
    assert used == [300, 301]
    assert exposures == [
        {"id": 12, "channel": "session_start", "rank": 3},
        {"id": 90, "channel": "session_start", "rank": 1},
        {"id": 300, "channel": "session_start", "rank": 2},
        {"id": 301, "channel": "session_start", "rank": 1},
    ]

    # When #12 was separately injected, acting on #12 credits #12 only, not the standing brief #300.
    separate = transcript(
        {"type": "attachment", "attachment": {"content": [startup]}},
        said("Verified #12."),
    )
    assert recall_use.used_ids(separate) == ([12], [12, 90, 300])
