import importlib.util
import io
import json
import subprocess
import urllib.error
from pathlib import Path

import pytest

HOOK_PATH = Path(__file__).resolve().parent.parent / "hooks" / "capture_session.py"
spec = importlib.util.spec_from_file_location("capture_session", HOOK_PATH)
hook = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hook)

LONG = "We picked SQLite WAL mode because the backup job reads while agents write. " * 10


def write_transcript(path: Path, entries) -> Path:
    path.write_text("\n".join(json.dumps(e) for e in entries) + "\n")
    return path


def entries():
    return [
        {"type": "user", "message": {"role": "user", "content": "Why is recall slow?"}},
        {"type": "assistant", "message": {"content": [
            {"type": "thinking", "thinking": "secret musings"},
            {"type": "text", "text": "The FTS join was a subquery."},
            {"type": "tool_use", "name": "Bash", "input": {"command": "ls"}}]}},
        {"type": "user", "message": {"content": [{"type": "tool_result", "content": "file list"}]}},
        {"type": "user", "isMeta": True, "message": {"content": "meta caveat"}},
        {"type": "user", "message": {"content": "<command-name>/clear</command-name>"}},
        {"type": "summary", "summary": "ignored"},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": LONG}]}},
    ]


def test_build_digest_keeps_only_user_and_assistant_text(tmp_path):
    digest = hook.build_digest(write_transcript(tmp_path / "t.jsonl", entries()))
    assert digest.startswith("User: Why is recall slow?\n\nAssistant: The FTS join was a subquery.")
    for noise in ("secret musings", "tool_use", "file list", "meta caveat", "/clear", "ignored"):
        assert noise not in digest


def test_build_digest_keeps_the_tail(tmp_path):
    digest = hook.build_digest(write_transcript(tmp_path / "t.jsonl", entries()), max_chars=50)
    assert len(digest) == 50 and digest == ("Assistant: " + LONG.strip())[-50:]


def test_build_digest_skips_corrupt_lines(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_text('{"type": "user", "message": {"content": "hello"}}\nnot json\n')
    assert hook.build_digest(path) == "User: hello"


def git(*args, cwd):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def test_project_scope_uses_the_main_repo_name_even_in_a_worktree(tmp_path):
    repo = tmp_path / "My-Repo"
    repo.mkdir()
    git("init", "-q", cwd=repo)
    git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "--allow-empty", "-m", "init", cwd=repo)
    (repo / "sub").mkdir()
    assert hook.project_scope(str(repo / "sub")) == "project:my-repo"
    git("worktree", "add", "-q", str(tmp_path / "wt-agent"), cwd=repo)
    assert hook.project_scope(str(tmp_path / "wt-agent")) == "project:my-repo"
    assert hook.project_scope(str(tmp_path)) is None


def test_run_posts_scope_digest_and_session(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(hook, "project_scope", lambda cwd: "project:demo")
    monkeypatch.setattr(hook, "post", lambda url, token, payload: sent.append((url, token, payload)))
    t = write_transcript(tmp_path / "t.jsonl", entries())
    stdin = json.dumps({"transcript_path": str(t), "cwd": str(tmp_path), "session_id": "abc"})
    assert hook.run(stdin, {"MEMORY_CORE_URL": "http://mc", "MEMORY_CORE_TOKEN": "tok"})
    url, token, payload = sent[0]
    assert (url, token, payload["scope"], payload["session_id"]) == ("http://mc", "tok", "project:demo", "abc")
    assert "FTS join" in payload["text"]


def test_run_sends_nothing_without_env_or_for_short_sessions(tmp_path, monkeypatch):
    monkeypatch.setattr(hook, "project_scope", lambda cwd: "project:demo")
    monkeypatch.setattr(hook, "post", lambda *a: pytest.fail("must not post"))
    short = write_transcript(tmp_path / "s.jsonl", [{"type": "user", "message": {"content": "hi"}}])
    stdin = json.dumps({"transcript_path": str(short), "cwd": str(tmp_path)})
    assert not hook.run(stdin, {})
    assert not hook.run(stdin, {"MEMORY_CORE_URL": "http://mc", "MEMORY_CORE_TOKEN": "tok"})


@pytest.mark.parametrize("stdin", ["", "not json", json.dumps({"transcript_path": "/nope.jsonl", "cwd": "/"})])
def test_main_always_exits_zero(stdin, monkeypatch):
    monkeypatch.setenv("MEMORY_CORE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("MEMORY_CORE_TOKEN", "tok")
    monkeypatch.setattr("sys.stdin", io.StringIO(stdin))
    assert hook.main() == 0


def stdin_for_a_real_session(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMORY_CORE_URL", "http://mc")
    monkeypatch.setenv("MEMORY_CORE_TOKEN", "tok")
    monkeypatch.setattr(hook, "project_scope", lambda cwd: "project:demo")
    t = write_transcript(tmp_path / "t.jsonl", entries())
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({"transcript_path": str(t), "cwd": str(tmp_path)})))


def test_a_reply_timeout_says_the_server_is_still_working(tmp_path, monkeypatch, capsys):
    stdin_for_a_real_session(tmp_path, monkeypatch)

    def slow(*args):
        raise TimeoutError("timed out")  # urllib raises it bare once the request was sent
    monkeypatch.setattr(hook, "post", slow)
    assert hook.main() == 0
    err = capsys.readouterr().err
    assert "still extracting" in err and "skipped" not in err


def test_a_connect_timeout_still_reports_a_skip(tmp_path, monkeypatch, capsys):
    stdin_for_a_real_session(tmp_path, monkeypatch)

    def unreachable(*args):
        raise urllib.error.URLError(TimeoutError("timed out"))  # nothing reached the server
    monkeypatch.setattr(hook, "post", unreachable)
    assert hook.main() == 0
    assert "capture skipped" in capsys.readouterr().err
