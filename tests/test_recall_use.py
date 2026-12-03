import json
import sys
from pathlib import Path

import httpx
import pytest
from httpx import ASGITransport

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hooks"))
import recall_use  # noqa: E402
import session_end  # noqa: E402
from session_context import DATA_NOTICE  # noqa: E402

import server  # noqa: E402
from usage import LoggedDatabase  # noqa: E402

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


def test_report_use_posts_counts_for_the_transcript(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_text("\n".join(transcript(injection(3, 4), said("Using #4."))) + "\nnot json\n")
    calls = []
    out = session_end.report_use(json.dumps({"transcript_path": str(path), "session_id": "abc"}),
                                 {"MEMORY_CORE_URL": "http://x", "MEMORY_CORE_TOKEN": "t"},
                                 post=lambda *a: calls.append(a) or {})
    assert out == "used 1 of 2"
    assert calls[0][2:] == ("/api/v1/used", {"ids": [4], "injected": 2, "session_id": "abc"})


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
