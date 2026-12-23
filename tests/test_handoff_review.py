import uuid
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from httpx import ASGITransport

import server
from database import GIT_BATON_TAG, MAX_OPEN_HANDOFFS
from handoff_review import IGNORED_AFTER, REVIEW_AGE_DAYS, SNOOZE_GRACE_DAYS
from usage import LoggedDatabase

SCOPE = "project:demo"
AUTH_HEADER = {"Authorization": "Bearer replace-with-a-long-random-token-for-claude-code"}
PR = [{"pr": 22}]


@pytest.fixture
def db(tmp_path):
    return LoggedDatabase(tmp_path / "review.db")


def ago(days):
    return (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()


def handoff(db, content, days_old=0, tags=None, source=None, kind="handoff", scope=SCOPE):
    mid = db.remember([content], [None], kind=kind, scope=scope, tags=tags or [], source=source)["saved_ids"][0]
    with db._get_conn() as conn:
        conn.execute("UPDATE memories SET valid_from = ? WHERE id = ?", (ago(days_old), mid))
    return mid


def inject(db, mid, times, used=False):
    for _ in range(times):
        db.log_use([mid] if used else [], injected=1, session_id=uuid.uuid4().hex, injected_ids=[mid])


def open_ids(db, **kw):
    return [h["id"] for h in db.open_handoffs(SCOPE, **kw)]


def set_snooze_end(db, days_ago):
    with db._get_conn() as conn:
        conn.execute("UPDATE events SET detail = json_set(detail, '$.until', ?) WHERE type = 'handoff_snoozed'",
                     (ago(days_ago),))


def client():
    return httpx.AsyncClient(transport=ASGITransport(app=server.app), base_url="http://test", headers=AUTH_HEADER)


def test_ignored_handoffs_sink_below_older_ones_but_batons_and_used_ones_do_not(db):
    older = handoff(db, "Open: older but never shown.", 9)
    baton = handoff(db, "A session ended on branch x", 3, tags=[GIT_BATON_TAG])
    acted = handoff(db, "Open: shown and worked on.", 2)
    ignored = handoff(db, "Open: shown and skipped.", 1)
    inject(db, ignored, IGNORED_AFTER - 1)
    inject(db, baton, IGNORED_AFTER)
    inject(db, acted, IGNORED_AFTER, used=True)
    assert open_ids(db) == [ignored, acted, baton, older]
    inject(db, ignored, 1)
    assert open_ids(db) == [acted, baton, older, ignored]
    assert open_ids(db, limit=3) == [acted, baton, older]


def test_a_snooze_hides_a_handoff_until_it_expires_by_itself(db):
    mid = handoff(db, "Open: wait for the vendor.", 20)
    newer = handoff(db, "Open: something newer.", 1)
    inject(db, mid, IGNORED_AFTER)
    assert db.snooze_handoff(mid, 7)["id"] == mid
    assert open_ids(db) == [newer] and list(db.snoozed_handoffs()) == [mid]
    queue = db.review_queue()
    assert queue["items"] == [] and [s["id"] for s in queue["snoozed"]] == [mid]

    set_snooze_end(db, 1)
    third = handoff(db, "Open: older than the snoozed one.", 30)
    assert open_ids(db) == [newer, mid, third] and db.snoozed_handoffs() == {}  # normal place during the grace week
    set_snooze_end(db, SNOOZE_GRACE_DAYS + 1)
    assert open_ids(db) == [newer, third, mid]


def test_zero_days_ends_a_snooze_and_only_open_manual_handoffs_can_be_snoozed(db):
    mid = handoff(db, "Open: wait.")
    db.snooze_handoff(mid, 7)
    db.snooze_handoff(mid, 0)
    assert open_ids(db) == [mid]
    for other in (handoff(db, "A plain fact.", kind="fact"), handoff(db, "A session ended", tags=[GIT_BATON_TAG])):
        with pytest.raises(ValueError):
            db.snooze_handoff(other, 7)
    db.forget(mid, "done")
    assert db.snooze_handoff(mid, 7) is None and db.snooze_handoff(99999, 7) is None


def test_a_suggestion_changes_nothing_until_accepted_and_is_offered_once(db):
    mid = handoff(db, "Open: merge PR #22.")
    db.suggest_closes_when(mid, [{"pr": 21}], scope=SCOPE)
    db.suggest_closes_when(mid, PR, scope=SCOPE)
    [item] = db.review_queue()["items"]
    assert item["id"] == mid and item["suggestion"] == PR
    assert "closes_when" not in db.memory_detail(mid)["source"]

    assert db.attach_closes_when(mid, item["suggestion"]) == {"id": mid, "scope": SCOPE, "closes_when": PR}
    assert db.memory_detail(mid)["source"]["closes_when"] == PR and db.review_queue()["items"] == []

    # Undoing the automatic close drops the condition; the same suggestion must not be pushed again.
    db.forget(mid, "closes_when met: PR #22 merged")
    db.restore(mid)
    db.suggest_closes_when(mid, PR, scope=SCOPE)
    assert "closes_when" not in db.memory_detail(mid)["source"] and db.review_queue()["items"] == []


def test_attach_keeps_other_source_fields_and_rejects_bad_input(db):
    mid = handoff(db, "Open: merge PR #22.", source={"ref": "user said"})
    db.attach_closes_when(mid, PR)
    assert db.memory_detail(mid)["source"] == {"ref": "user said", "closes_when": PR}
    fact = handoff(db, "A fact.", kind="fact")
    for target, conditions in ((mid, []), (mid, [{"commit": "nope"}]), (fact, PR)):
        with pytest.raises(ValueError):
            db.attach_closes_when(target, conditions)
    db.forget(mid, "done")
    assert db.attach_closes_when(mid, PR) is None


def test_queue_lists_suggested_then_ignored_then_old_and_leaves_the_rest_out(db):
    old = handoff(db, "Open: old.", REVIEW_AGE_DAYS + 1)
    ignored = handoff(db, "Open: ignored.", 2)
    suggested = handoff(db, "Open: merge PR #22.", 1)
    handoff(db, "Open: fresh.", 1)
    handoff(db, "A session ended", 40, tags=[GIT_BATON_TAG])
    inject(db, ignored, IGNORED_AFTER)
    db.suggest_closes_when(suggested, PR)
    items = db.review_queue()["items"]
    assert [i["id"] for i in items] == [suggested, ignored, old]
    assert [i["ignored"] for i in items] == [False, True, False] and items[1]["injected"] == IGNORED_AFTER


@pytest.mark.asyncio
async def test_review_api_accepts_snoozes_and_validates(db, monkeypatch):
    monkeypatch.setattr(server, "db", db)
    mid = handoff(db, "Open: merge PR #22.", 20)
    fact = handoff(db, "A fact.", kind="fact")
    db.suggest_closes_when(mid, PR)
    async with client() as c:
        for method, path in (("GET", "/api/v1/handoffs/review"), ("POST", f"/api/v1/memory/{mid}/snooze"),
                             ("POST", f"/api/v1/memory/{mid}/closes-when")):
            assert (await c.request(method, path, json={}, headers={"Authorization": ""})).status_code == 401
        [item] = (await c.get("/api/v1/handoffs/review")).json()["items"]
        accept = {"closes_when": item["suggestion"]}
        for path, body, status in (
                (f"{fact}/closes-when", accept, 400), ("99999/closes-when", accept, 404),
                (f"{mid}/closes-when", {"closes_when": []}, 422), (f"{mid}/closes-when", accept, 200),
                (f"{fact}/snooze", {}, 400), ("99999/snooze", {}, 404), (f"{mid}/snooze", {"days": 91}, 422),
                (f"{mid}/snooze", {}, 200)):
            assert (await c.post(f"/api/v1/memory/{path}", json=body)).status_code == status, path
        assert db.memory_detail(mid)["source"]["closes_when"] == PR
        rows = (await c.get("/api/v1/browse", params={"scope": SCOPE})).json()["items"]
        assert {r["id"]: bool(r["snoozed_until"]) for r in rows} == {mid: True, fact: False}


@pytest.mark.asyncio
async def test_pack_counts_handoffs_past_the_cap_and_never_leaks_hidden_ones(db, monkeypatch):
    monkeypatch.setattr(server, "db", db)
    fact = handoff(db, "The app runs on port 9000.", 50, kind="fact")
    conditional = handoff(db, "Open: merge PR #22.", 40, source={"closes_when": PR})
    ids = [handoff(db, f"Open: step {i} of the rollout.", 30 - i) for i in range(MAX_OPEN_HANDOFFS + 2)]
    snoozed = ids.pop()
    db.snooze_handoff(snoozed, 7)
    db.snooze_handoff(handoff(db, "Open: wait for the vendor.", 60), 7)
    async with client() as c:
        pack = (await c.post("/api/v1/context-pack", json={"scope": SCOPE, "k": 5, "include_global": False})).json()
    assert [h["id"] for h in pack["open_handoffs"]] == [*ids[::-1][:MAX_OPEN_HANDOFFS], conditional]
    assert pack["more_open_handoffs"] == 1
    assert [m["id"] for m in pack["memories"]] == [fact]
    assert [m["id"] for m in pack["to_verify"]] == [fact, conditional, ids[0]]


@pytest.mark.asyncio
async def test_repo_pack_lists_only_its_own_unchecked_facts(db, monkeypatch):
    monkeypatch.setattr(server, "db", db)
    shared = handoff(db, "Global homeserver address.", 90, kind="fact", scope="global")
    own = handoff(db, "The app runs on port 9000.", 60, kind="fact")
    async with client() as c:
        async def to_verify(include_global):
            body = {"scope": SCOPE, "k": 5, "include_global": include_global}
            return [m["id"] for m in (await c.post("/api/v1/context-pack", json=body)).json()["to_verify"]]
        assert await to_verify(False) == [own]
        assert await to_verify(True) == [shared, own]
