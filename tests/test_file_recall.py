import importlib.util
import io
import json
import subprocess
import sys
import urllib.error
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest
from httpx import ASGITransport

import backfill_anchors
import server
from database import MemoryDatabase, extract_file_anchors
from usage import MUTE_MIN_SESSIONS, LoggedDatabase

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hooks"))
import recall_use  # noqa: E402
import session_context  # noqa: E402

HOOK_PATH = Path(__file__).resolve().parent.parent / "hooks" / "file_recall.py"
spec = importlib.util.spec_from_file_location("file_recall", HOOK_PATH)
hook = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hook)

SCOPE = "project:demo"
ENV = {"MEMORY_CORE_URL": "http://memory.test:8420", "MEMORY_CORE_TOKEN": "tok"}
AUTH_HEADER = {"Authorization": "Bearer replace-with-a-long-random-token-for-claude-code"}


def test_extract_file_anchors_finds_repo_paths_and_skips_urls_absolute_domains_and_backups():
    text = (
        "Check hooks/session_context.py and ./api/app.py (plus server.py). "
        "Skip https://github.com/org/repo/blob/main/remote.py, "
        "/Users/kennyvws/projects/demo/abs.py, ~/.gemini/config/hooks.json, "
        "../outside.py, skills.py.orig, config.json.example, App.tsx.snap, "
        "openrouter.ai, kennyvws.dev, v1.2, and os.path."
    )
    assert extract_file_anchors(text) == [
        {"path": "hooks/session_context.py"},
        {"path": "api/app.py"},
        {"path": "server.py"},
    ]


def test_remember_auto_anchors_stay_separate_from_explicit_anchors_and_never_auto_verify(tmp_path):
    db = MemoryDatabase(tmp_path / "auto.db")
    ids = db.remember(
        ["In hooks/session_context.py budget is 3200 chars.", "No file path here."],
        [None, None],
        kind="fact",
        scope=SCOPE,
    )["saved_ids"]
    auto_row = db.memory_detail(ids[0])
    assert auto_row["source"] == {"auto_anchors": [{"path": "hooks/session_context.py"}]}
    assert db.memory_detail(ids[1])["source"] == {}

    # Auto-anchors must never trigger SessionStart silent auto-verification on existing files.
    (tmp_path / "hooks").mkdir()
    (tmp_path / "hooks" / "session_context.py").write_text("MAX_CONTEXT_CHARS = 9999\n")
    verified_calls = []
    out = session_context.verify_anchored(str(tmp_path), {"to_verify": [auto_row]},
                                          lambda mid, note: verified_calls.append(mid) or {"verified": True})
    assert verified_calls == [] and [f["id"] for f in out["to_verify"]] == [ids[0]]

    # Explicit anchors are preserved; global scope and handoffs are never auto-anchored.
    explicit = db.remember(["Touches server.py."], [None], scope=SCOPE,
                           source={"anchors": [{"path": "config.py", "contains": "PORT"}]})["saved_ids"][0]
    assert db.memory_detail(explicit)["source"] == {"anchors": [{"path": "config.py", "contains": "PORT"}]}

    glob = db.remember(["Global note naming server.py."], [None], scope="global")["saved_ids"][0]
    handoff = db.remember(["Open: edit server.py tomorrow."], [None], kind="handoff", scope=SCOPE)["saved_ids"][0]
    assert db.memory_detail(glob)["source"] == {}
    assert db.memory_detail(handoff)["source"] == {}


def test_backfill_anchors_updates_unanchored_rows_only(tmp_path):
    db = MemoryDatabase(tmp_path / "bf.db")
    unanchored = db.remember(["Fix backend/run_pipeline.py retry loop."], [None],
                             scope=SCOPE, auto_anchor=False)["saved_ids"][0]
    kept = db.remember(["Keep custom anchor on server.py."], [None], scope=SCOPE,
                       source={"anchors": [{"path": "custom.py"}]})["saved_ids"][0]
    db.remember(["Global server.py note."], [None], scope="global", auto_anchor=False)
    db.remember(["Open: edit server.py."], [None], kind="handoff", scope=SCOPE, auto_anchor=False)

    assert len(backfill_anchors.backfill(db, dry_run=True)) == 1
    assert db.memory_detail(unanchored)["source"] == {}

    updates = backfill_anchors.backfill(db)
    assert updates == [{"id": unanchored, "scope": SCOPE, "anchors": [{"path": "backend/run_pipeline.py"}]}]
    assert db.memory_detail(unanchored)["source"] == {"auto_anchors": [{"path": "backend/run_pipeline.py"}]}
    assert db.memory_detail(kept)["source"]["anchors"] == [{"path": "custom.py"}]
    assert backfill_anchors.backfill(db) == []


def test_by_anchor_ranks_exact_before_prefix_and_suffix_with_strict_boundaries(tmp_path):
    db = MemoryDatabase(tmp_path / "lookup.db")
    suffix_fact = db.remember(["Suffix note."], [None], scope=SCOPE,
                              source={"anchors": [{"path": "app.py"}]})["saved_ids"][0]
    prefix_fact = db.remember(["Dir note."], [None], scope=SCOPE,
                              source={"anchors": [{"path": "api"}]})["saved_ids"][0]
    exact_auto = db.remember(["Exact auto note on api/app.py."], [None], scope=SCOPE, kind="fact")["saved_ids"][0]
    exact_fact = db.remember(["Exact fact."], [None], scope=SCOPE, kind="fact",
                             source={"anchors": [{"path": "api/app.py"}]})["saved_ids"][0]
    exact_dec = db.remember(["Exact decision."], [None], scope=SCOPE, kind="decision",
                            source={"anchors": [{"path": "api/app.py"}]})["saved_ids"][0]
    db.remember(["Wrong boundary."], [None], scope=SCOPE,
                source={"anchors": [{"path": "webapp.py"}]})
    db.remember(["Subdir readme note."], [None], scope=SCOPE,
                source={"anchors": [{"path": "docs/README.md"}]})
    db.remember(["External abs readme."], [None], scope=SCOPE,
                source={"anchors": [{"path": "/Users/kenny/.config/README.md"}]})

    results = db.by_anchor(SCOPE, "api/app.py")
    assert [r["id"] for r in results] == [exact_dec, exact_fact, exact_auto, prefix_fact, suffix_fact]
    assert db.by_anchor(SCOPE, "other/webapp.py")[0]["content"] == "Wrong boundary."
    assert all(r["id"] != suffix_fact for r in db.by_anchor(SCOPE, "other/webapp.py"))
    # Subdirectory and absolute anchors must never bleed into a root file of the same basename.
    assert db.by_anchor(SCOPE, "README.md") == []


@pytest.mark.asyncio
async def test_anchors_api_respects_auth_and_hook_muting(tmp_path, monkeypatch):
    db = LoggedDatabase(tmp_path / "api.db")
    monkeypatch.setattr(server, "db", db)
    muted = db.remember(["Muted note on server.py."], [None], scope=SCOPE)["saved_ids"][0]
    live = db.remember(["Live note on server.py."], [None], scope=SCOPE)["saved_ids"][0]
    for i in range(MUTE_MIN_SESSIONS):
        db.log_use([], injected=1, session_id=f"s{i}", injected_ids=[muted], signal=2)

    async with httpx.AsyncClient(transport=ASGITransport(app=server.app), base_url="http://test") as client:
        assert (await client.get("/api/v1/anchors", params={"scope": SCOPE, "path": "server.py"})).status_code == 401
        rest = (await client.get("/api/v1/anchors", headers=AUTH_HEADER,
                                 params={"scope": SCOPE, "path": "server.py"})).json()
        hook_res = (await client.get("/api/v1/anchors", headers={**AUTH_HEADER, "X-Memory-Source": "hook"},
                                     params={"scope": SCOPE, "path": "server.py"})).json()
    assert [r["id"] for r in rest["results"]] == [live, muted]
    assert [r["id"] for r in hook_res["results"]] == [live]


def git_repo(tmp_path):
    repo = tmp_path / "demo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    return repo


def pre_tool_stdin(cwd, file_path, tool="Read", session_id="s1"):
    return json.dumps({
        "hook_event_name": "PreToolUse",
        "session_id": session_id,
        "cwd": str(cwd),
        "tool_name": tool,
        "tool_input": {"file_path": str(file_path)},
    })


def test_file_recall_hook_injects_once_per_file_and_shares_seen_ids(tmp_path, monkeypatch):
    monkeypatch.setattr(hook.seen_ids, "SEEN_DIR", tmp_path / "seen")
    repo = git_repo(tmp_path)
    target = repo / "hooks" / "app.py"
    target.parent.mkdir()
    target.write_text("PORT = 9000\n")
    old = (datetime.now(timezone.utc) - timedelta(days=45)).isoformat()
    calls = []

    def fake_get(url, token, path):
        calls.append(path)
        return {
            "scope": SCOPE,
            "path": "hooks/app.py",
            "results": [
                {"id": 10, "kind": "decision", "scope": SCOPE, "content": "Keep PORT at 8420.",
                 "valid_from": old, "source": {"anchors": [{"path": "hooks/app.py", "contains": "8420"}]}},
                {"id": 11, "kind": "fact", "scope": SCOPE, "content": "Already shown earlier."},
            ],
        }

    hook.seen_ids.add("s1", {11})
    text = hook.run(pre_tool_stdin(repo, target), ENV, get=fake_get)
    assert len(calls) == 1 and "path=hooks%2Fapp.py" in calls[0]
    assert "memory-core notes for hooks/app.py (project:demo):" in text
    assert "#10 [decision] [unchecked 45d] [anchor moved: hooks/app.py] Keep PORT at 8420." in text
    assert "#11" not in text
    assert hook.seen_ids.load("s1") == {10, 11}

    # Reading the same file again in the same session makes zero HTTP calls.
    assert hook.run(pre_tool_stdin(repo, target, tool="Edit"), ENV, get=fake_get) == ""
    assert len(calls) == 1

    # Compaction resets both seen_ids and the seen-files cache so re-opening the file re-injects.
    hook.seen_ids.reset("s1")
    reinjected = hook.run(pre_tool_stdin(repo, target), ENV, get=fake_get)
    assert len(calls) == 2 and "#10" in reinjected and "#11" in reinjected

    # Seen IDs do not starve unseen anchored notes when limit expands past ANCHOR_LIMIT.
    hook.seen_ids.reset("s3")
    hook.seen_ids.add("s3", {1, 2, 3})
    unseen_calls = []

    def padded_get(url, token, path):
        unseen_calls.append(path)
        return {
            "scope": SCOPE,
            "results": [
                {"id": 1, "kind": "fact", "scope": SCOPE, "content": "seen 1"},
                {"id": 2, "kind": "fact", "scope": SCOPE, "content": "seen 2"},
                {"id": 3, "kind": "fact", "scope": SCOPE, "content": "seen 3"},
                {"id": 4, "kind": "fact", "scope": SCOPE, "content": "Unseen fourth note."},
            ],
        }

    padded = hook.run(pre_tool_stdin(repo, target, session_id="s3"), ENV, get=padded_get)
    assert "limit=6" in unseen_calls[0] and "#4 [fact] Unseen fourth note." in padded

    # Non-file tools, outside files, and ignored directories skip the server.
    outside = tmp_path / "outside.py"
    outside.write_text("x = 1\n")
    vendor = repo / "node_modules" / "pkg" / "index.js"
    vendor.parent.mkdir(parents=True)
    vendor.write_text("module.exports = 1;\n")
    assert hook.run(pre_tool_stdin(repo, target, tool="Bash", session_id="s2"), ENV, get=fake_get) == ""
    assert hook.run(pre_tool_stdin(repo, outside, session_id="s2"), ENV, get=fake_get) == ""
    assert hook.run(pre_tool_stdin(repo, vendor, session_id="s2"), ENV, get=fake_get) == ""
    assert len(calls) == 2


def test_file_recall_main_emits_pre_tool_use_and_fails_open(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(hook.seen_ids, "SEEN_DIR", tmp_path / "seen")
    repo = git_repo(tmp_path)
    target = repo / "server.py"
    target.write_text("app = 1\n")
    monkeypatch.setenv("MEMORY_CORE_URL", ENV["MEMORY_CORE_URL"])
    monkeypatch.setenv("MEMORY_CORE_TOKEN", ENV["MEMORY_CORE_TOKEN"])

    # Unreachable server fails open and does not mark the file seen.
    def fail(*args):
        raise urllib.error.URLError("down")

    monkeypatch.setattr(hook, "fetch", fail)
    monkeypatch.setattr(sys, "stdin", io.StringIO(pre_tool_stdin(repo, target)))
    assert hook.main() == 0 and capsys.readouterr().out == ""

    monkeypatch.setattr(hook, "fetch", lambda *a: {
        "scope": SCOPE, "results": [{"id": 5, "kind": "fact", "scope": SCOPE, "content": "Note on server.py."}],
    })
    monkeypatch.setattr(sys, "stdin", io.StringIO(pre_tool_stdin(repo, target)))
    assert hook.main() == 0
    out = json.loads(capsys.readouterr().out)["hookSpecificOutput"]
    assert out["hookEventName"] == "PreToolUse" and "#5 [fact] Note on server.py." in out["additionalContext"]


@pytest.mark.asyncio
async def test_recall_use_and_used_endpoint_attribute_file_recall_channel(tmp_path, monkeypatch):
    db = LoggedDatabase(tmp_path / "use.db")
    m1 = db.remember(["Note on server.py."], [None], scope=SCOPE)["saved_ids"][0]
    monkeypatch.setattr(server, "db", db)

    note = hook.render("server.py", SCOPE, [{"id": m1, "kind": "fact", "content": "Note on server.py."}])
    lines = [
        json.dumps({"type": "attachment", "attachment": {"content": [note]}}),
        json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": f"Following #{m1}."}]}}),
    ]
    used, injected, exposures = recall_use.used_with_exposures(lines)
    assert (used, injected) == ([m1], [m1])
    assert exposures == [{"id": m1, "channel": "file_recall", "rank": 1}]

    async with httpx.AsyncClient(transport=ASGITransport(app=server.app), base_url="http://test") as client:
        resp = await client.post("/api/v1/used", headers=AUTH_HEADER, json={
            "ids": used, "injected": len(injected), "session_id": "s-file",
            "signal": 2, "injected_ids": injected, "injected_exposures": exposures,
        })
    assert resp.status_code == 200
    assert db.usage_stats(days=1)["acted_by_channel"] == {"file_recall": {"injected": 1, "used": 1}}
