import importlib.util
import io
import json
import subprocess
import sys
import urllib.error
from pathlib import Path

HOOKS = Path(__file__).resolve().parent.parent / "hooks"


def load(name):
    spec = importlib.util.spec_from_file_location(name, HOOKS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


end = load("session_end")
start = load("session_context")
baton = load("git_baton")

URL = "http://memory.test:8420"
ENV = {"MEMORY_CORE_URL": URL, "MEMORY_CORE_TOKEN": "tok"}


def git(*args, cwd):
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *args], cwd=cwd, check=True, capture_output=True)


def pushed_repo(tmp_path, name="Demo"):
    """A clone whose main branch is committed and pushed to a local bare remote."""
    git("init", "-q", "--bare", "-b", "main", str(tmp_path / "remote.git"), cwd=tmp_path)
    repo = tmp_path / name
    git("clone", "-q", str(tmp_path / "remote.git"), str(repo), cwd=tmp_path)
    git("checkout", "-q", "-b", "main", cwd=repo)
    (repo / "a.py").write_text("x = 1\n")
    git("add", ".", cwd=repo)
    git("commit", "-q", "-m", "init", cwd=repo)
    git("push", "-q", "origin", "main", cwd=repo)
    return repo


class FakeServer:
    """Records POSTs and serves browse results for the hook's GET."""

    def __init__(self, items=(), fail=False):
        self.items, self.fail, self.posts = list(items), fail, []

    def post(self, url, token, path, body):
        if self.fail:
            raise urllib.error.URLError("unreachable")
        self.posts.append((path, body))
        return {}

    def fetch(self, url, token, path):
        assert path.startswith("/api/v1/browse?") and "kind=handoff" in path and "scope=project%3Ademo" in path
        return {"items": self.items}


def run_end(repo, server):
    return end.run(json.dumps({"cwd": str(repo)}), ENV, server.post, server.fetch)


def test_git_state_reads_dirty_files_and_unpushed_commits(tmp_path):
    repo = pushed_repo(tmp_path)
    assert baton.git_state(str(repo)) == {"branch": "main", "sha": baton._git(str(repo), "rev-parse", "--short", "HEAD"),
                                          "dirty": [], "unpushed": 0}
    (repo / "b.py").write_text("y = 2\n")
    git("commit", "-q", "--allow-empty", "-m", "wip", cwd=repo)
    state = baton.git_state(str(repo))
    assert state["dirty"] == ["b.py"] and state["unpushed"] == 1 and not baton.is_clean(state)


def test_repo_without_a_remote_has_nothing_to_push(tmp_path):
    repo = tmp_path / "local"
    repo.mkdir()
    git("init", "-q", cwd=repo)
    git("commit", "-q", "--allow-empty", "-m", "init", cwd=repo)
    assert baton.is_clean(baton.git_state(str(repo)))


def test_baton_text_names_files_and_commits_and_stays_short():
    state = {"branch": "feat/x", "sha": "abc1234", "dirty": [f"dir/{'n' * 90}{i}.py" for i in range(6)], "unpushed": 2}
    text = baton.baton_text(state)
    assert "branch feat/x at abc1234" in text and "6 uncommitted file(s)" in text and "+2 more" in text
    assert "2 commit(s) on no remote" in text and len(text) < 500


def test_session_end_saves_a_baton_for_unfinished_work(tmp_path):
    repo = pushed_repo(tmp_path)
    (repo / "b.py").write_text("y = 2\n")
    server = FakeServer()
    assert run_end(repo, server) == "saved"
    [(path, body)] = server.posts
    assert path == "/api/v1/remember" and body["kind"] == "handoff" and body["scope"] == "project:demo"
    assert body["tags"] == ["auto-git", "branch:main"] and body["dedup"] is False
    assert "1 uncommitted file(s) (b.py)" in body["facts"][0] and body["source"].startswith("git:main@")


def test_session_end_replaces_a_changed_baton_and_skips_an_unchanged_one(tmp_path):
    repo = pushed_repo(tmp_path)
    (repo / "b.py").write_text("y = 2\n")
    text = baton.baton_text(baton.git_state(str(repo)))
    other_branch = {"id": 8, "content": "old", "tags": ["auto-git", "branch:dev"]}
    same = FakeServer([{"id": 7, "content": text, "tags": ["auto-git", "branch:main"]}, other_branch])
    assert run_end(repo, same) == "" and same.posts == []

    stale = FakeServer([{"id": 7, "content": "older text", "tags": ["auto-git", "branch:main"]}, other_branch])
    assert run_end(repo, stale) == "saved"
    assert [p for p, _ in stale.posts] == ["/api/v1/forget", "/api/v1/remember"]
    assert stale.posts[0][1]["id"] == 7


def test_session_end_retires_the_baton_once_the_branch_is_clean_and_pushed(tmp_path):
    repo = pushed_repo(tmp_path)
    server = FakeServer([{"id": 7, "content": "old", "tags": ["auto-git", "branch:main"]}])
    assert run_end(repo, server) == "retired 1"
    assert server.posts == [("/api/v1/forget", {"id": 7, "reason": "branch main is clean and pushed"})]
    quiet = FakeServer()
    assert run_end(repo, quiet) == "" and quiet.posts == []


def test_session_end_main_always_exits_zero(tmp_path, monkeypatch, capsys):
    repo = pushed_repo(tmp_path)
    (repo / "b.py").write_text("y = 2\n")
    failing = FakeServer(fail=True)
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"cwd": str(repo)})))
    monkeypatch.setattr(end, "api", failing.post)
    monkeypatch.setattr(end, "get", lambda *a: {"items": []})
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)
    assert end.main() == 0
    assert "memory-core baton skipped" in capsys.readouterr().err
    assert end.run(json.dumps({"cwd": str(repo)}), {}, failing.post, failing.fetch) == ""


def baton_pack(*handoffs):
    return {"scope": "project:demo", "open_handoffs": list(handoffs), "memories": [], "to_verify": []}


MAIN_BATON = {"id": 7, "scope": "project:demo", "content": "A session ended on branch main.", "tags": ["auto-git", "branch:main"]}
NOTE = {"id": 9, "scope": "project:demo", "content": "OPEN: finish webhook retry.", "tags": []}


def test_session_start_retires_batons_for_a_clean_branch_and_keeps_other_handoffs(tmp_path):
    repo = pushed_repo(tmp_path)
    forgot = []
    pack = start.retire_clean_batons(str(repo), baton_pack(MAIN_BATON, NOTE), lambda i, r: forgot.append(i))
    assert forgot == [7] and pack["open_handoffs"] == [NOTE]


def test_session_start_keeps_the_baton_while_work_is_unfinished_or_the_server_is_down(tmp_path):
    repo = pushed_repo(tmp_path)

    def down(i, r):
        raise urllib.error.URLError("unreachable")
    assert start.retire_clean_batons(str(repo), baton_pack(MAIN_BATON), down)["open_handoffs"] == [MAIN_BATON]
    (repo / "b.py").write_text("y = 2\n")
    forgot = []
    assert start.retire_clean_batons(str(repo), baton_pack(MAIN_BATON), forgot.append)["open_handoffs"] == [MAIN_BATON]
    assert forgot == []


def test_session_start_brief_drops_a_retired_baton(tmp_path):
    repo = pushed_repo(tmp_path)
    calls = []

    def api(url, token, path, body):
        calls.append(path)
        return baton_pack(MAIN_BATON) if path == "/api/v1/context-pack" else {"retired": True}
    assert start.run(json.dumps({"cwd": str(repo)}), ENV, api) == ""
    assert calls == ["/api/v1/context-pack", "/api/v1/forget"]
