"""Runs the dashboard's own functions in Node, with no DOM and no server."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

DASHBOARD = Path(__file__).resolve().parent.parent / "dashboard.html"
STUBS = """
const NOW = Date.parse("2026-12-23T00:00:00Z");
Date.now = () => NOW;
const toMs = (s) => Date.parse(s), fmtN = String, clip = (s) => s, fmtAbs = String;
const plural = (n, one, many) => (n === 1 ? one : many);
"""

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")


def script():
    return re.search(r"<script>\n(.*)</script>", DASHBOARD.read_text(), re.S).group(1)


def top_level(name):
    """Source of one top-level function or const of the dashboard script."""
    pattern = rf"^(?:(?:async )?function {name}\(.*?^\}}$|const {name} = [^\n]*;$|function {name}\([^\n]*\}}$)"
    found = re.search(pattern, script(), re.S | re.M)
    assert found, f"dashboard.html has no top-level {name}"
    return found.group(0)


def run(names, body, before=""):
    code = "\n".join([STUBS, before, *map(top_level, names), f"(async () => {{ {body} }})();"])
    done = subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_script_parses(tmp_path):
    path = tmp_path / "dashboard.js"
    path.write_text(script())
    done = subprocess.run(["node", "--check", str(path)], capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stderr


def test_folded_retirements_keep_an_undo_for_each_memory():
    retired = [{"id": i, "scope": "global", "content": f"c{i}", "retired_reason": "handoff resolved", "by": "me",
                "valid_to": f"2026-12-2{i}T00:00:00Z"} for i in (3, 2, 1)]
    rows = run(["changeRows", "retiredRow", "whyLine"],
               f"console.log(JSON.stringify(changeRows({json.dumps({'retired': retired})})))",
               before="const CHANGE_GROUP_MIN = 3;")
    assert len(rows) == 1 and rows[0]["text"] == "3 memories retired"
    assert [m["undo"] for m in rows[0]["members"]] == [3, 2, 1]


def test_replacement_keeps_anchors_tags_and_close_conditions():
    memory = {"id": 7, "kind": "handoff", "scope": "project:x", "tags": ["a"],
              "source": {"ref": "old", "anchors": [{"path": "a.py"}], "closes_when": [{"pr": 2}]}}
    body = run(["replacementBody"], f"console.log(JSON.stringify(replacementBody({json.dumps(memory)}, 'new')))")
    assert body["anchors"] == [{"path": "a.py"}] and body["closes_when"] == [{"pr": 2}]
    assert body["tags"] == ["a"] and body["supersedes"] == 7 and body["facts"] == ["new"]

    plain = run(["replacementBody"],
                "console.log(JSON.stringify(replacementBody({id: 1, kind: 'fact', scope: 'global', source: {}}, 'n')))")
    assert plain["anchors"] is None and plain["closes_when"] is None and plain["tags"] is None


def test_restoring_finds_the_card_that_replaced_it_through_a_chain():
    cards = {2: {"id": 2, "valid_to": "x", "retired_reason": "superseded by #3"}, 3: {"id": 3, "valid_to": None},
             4: {"id": 4, "valid_to": "x", "retired_reason": "wrong"}}
    before = f"const CARDS = {json.dumps(cards)}; const api = async (p) => CARDS[p.split('/').pop()];"
    out = run(["heldReplacement"], """console.log(JSON.stringify([
        await heldReplacement('superseded by #2'), await heldReplacement('superseded by #4'),
        await heldReplacement('consolidated: superseded by #3 (port moved)'),
        await heldReplacement('handoff resolved'), await heldReplacement(null)]))""", before)
    assert out == [3, None, None, None, None]


def test_queue_orders_handoffs_then_scopes_then_most_returned_facts():
    old, new = "2026-10-01T00:00:00Z", "2026-12-22T00:00:00Z"
    held = [{"id": 1, "kind": "fact", "scope": "global", "valid_from": old, "hits": 1},
            {"id": 2, "kind": "fact", "scope": "global", "valid_from": old, "hits": 9},
            {"id": 3, "kind": "fact", "scope": "global", "valid_from": new, "hits": 50},
            {"id": 4, "kind": "standing_answer", "scope": "global", "valid_from": old, "hits": 0},
            {"id": 5, "kind": "fact", "scope": "global", "valid_from": old, "valid_to": new},
            {"id": 6, "kind": "handoff", "scope": "global", "valid_from": new},
            {"id": 8, "kind": "handoff", "scope": "global", "valid_from": new}]
    names = ["BULK_SCOPES", "BULK_KINDS", "isBulk", "ageDays", "isOpenHandoff", "needsVerify", "deskQueue"]
    pinned = "new Map([['h8', {key: 'h8', type: 'handoff', m: {id: 8}}], ['h9', {key: 'h9', type: 'handoff', m: {id: 9}}]])"
    keys = run(names, f"""console.log(JSON.stringify(deskQueue({{items: [{{id: 6}}]}},
        [{{source: 'project:a', target: 'project:b'}}], {json.dumps(held)}, {pinned}).map((x) => x.key)))""",
               before="const DAY_MS = 86400e3, STALE_DAYS = 30;")
    assert keys == ["h8", "h6", "sproject:a>project:b", "v2", "v1"]


def trace(event, cards=()):
    before = f"const CARDS = new Map({json.dumps([[c['id'], c] for c in cards])});"
    return run(["CHANNELS", "sessionTrace"],
               f"console.log(JSON.stringify(sessionTrace({json.dumps(event)}, CARDS)))", before)


def test_session_groups_injected_cards_by_channel_and_marks_the_used_ones():
    exposures = [{"id": 1, "channel": "prompt_recall", "rank": 1}, {"id": 2, "channel": "session_start", "rank": 2},
                 {"id": 3, "channel": "session_start", "rank": 1}, {"id": 4, "channel": "new_hook", "rank": 1}]
    event = {"result_ids": [1, 3], "detail": {"injected": 4, "injected_ids": [1, 2, 3, 4], "injected_exposures": exposures}}
    cards = [{"id": 1, "scope": "global"}, {"id": 2, "scope": "project:x"}, {"id": 3, "scope": "global"}]
    out = trace(event, cards)
    assert [(g["label"], g["used"], [r["id"] for r in g["rows"]]) for g in out["groups"]] == [
        ("Session start", 1, [3, 2]), ("Prompt recall", 1, [1]), ("new_hook", 0, [4])]
    assert [r["used"] for g in out["groups"] for r in g["rows"]] == [True, False, True, False]
    assert (out["injected"], out["used"], out["unlisted"], out["scope"]) == (4, 2, 0, "project:x")


def test_session_report_without_every_id_says_how_many_are_missing():
    sampled = trace({"result_ids": [9], "detail": {"injected": 300, "injected_ids": [1, 2]}})
    assert [r["id"] for g in sampled["groups"] for r in g["rows"]] == [1, 2, 9]
    assert (sampled["injected"], sampled["used"], sampled["unlisted"], sampled["scope"]) == (300, 1, 297, None)
    assert trace({"result_ids": [], "detail": None}) == {"groups": [], "injected": 0, "used": 0, "unlisted": 0, "scope": None}


def test_session_with_times_replays_each_injection_in_order():
    early, late = "2026-12-23T01:00:00Z", "2026-12-23T02:00:00Z"
    exposures = [{"id": 1, "channel": "prompt_recall", "rank": 1, "at": late}, {"id": 2, "channel": "session_start", "rank": 1, "at": early},
                 {"id": 3, "channel": "prompt_recall", "rank": 1, "at": early}, {"id": 4, "channel": "prompt_recall", "rank": 2, "at": late},
                 {"id": 5, "channel": "session_start", "rank": 9}]
    out = trace({"result_ids": [4], "detail": {"injected": 5, "injected_ids": [1, 2, 3, 4, 5], "injected_exposures": exposures}})
    assert [(g["at"], g["label"], [r["id"] for r in g["rows"]]) for g in out["groups"]] == [
        (early, "Session start", [2]), (early, "Prompt recall", [3]), (late, "Prompt recall", [1, 4]), (None, "Session start", [5])]


def test_queue_includes_active_conflicts_and_session_labels_file_recall():
    held = [
        {"id": 1, "kind": "fact", "scope": "project:a", "valid_from": "2026-12-20T00:00:00Z", "hits": 0},
        {"id": 2, "kind": "fact", "scope": "project:a", "valid_from": "2026-12-21T00:00:00Z", "hits": 0},
        {"id": 3, "kind": "fact", "scope": "project:a", "valid_from": "2026-12-21T00:00:00Z", "valid_to": "2026-12-22T00:00:00Z"},
    ]
    names = ["BULK_SCOPES", "BULK_KINDS", "isBulk", "ageDays", "isOpenHandoff", "needsVerify", "deskQueue"]
    review = {"items": [], "conflicts": [{"older_id": 1, "newer_id": 2}, {"older_id": 1, "newer_id": 3}]}
    keys = run(names, f"""console.log(JSON.stringify(deskQueue({json.dumps(review)},
        [{{source: 'project:x', target: 'project:y'}}], {json.dumps(held)}, new Map()).map((x) => x.key)))""",
               before="const DAY_MS = 86400e3, STALE_DAYS = 30;")
    assert keys == ["c1_2", "sproject:x>project:y"]

    out = trace({"result_ids": [1], "detail": {"injected": 1, "injected_ids": [1],
                 "injected_exposures": [{"id": 1, "channel": "file_recall", "rank": 1}]}})
    assert [(g["label"], g["used"]) for g in out["groups"]] == [("File recall", 1)]

    summaries = run(["TYPES", "summary"], """console.log(JSON.stringify({
        types: [TYPES.consolidate_checked, TYPES.consolidation_suggested, TYPES.consolidation_dismissed],
        lines: [
            summary({type: 'consolidate_checked', detail: {pairs: [[1, 2], [3, 4]]}}),
            summary({type: 'consolidation_suggested', detail: {older_id: 1, newer_id: 2, why: 'overlap'}}),
            summary({type: 'consolidation_dismissed', detail: {older_id: 1, newer_id: 2}}),
        ]
    }))""", before="const fmtScore = String, conditionText = String, sessionTrace = () => ({used: 0, injected: 0});")
    assert summaries["types"] == ["consolidate", "conflict", "keep both"]
    assert summaries["lines"] == [
        "Checked 2 overlapping pairs",
        "Queued conflict #1 vs #2: overlap",
        "Kept both #1 and #2",
    ]
