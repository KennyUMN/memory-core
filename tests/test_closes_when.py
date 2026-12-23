"""Self-closing handoffs: validation, storage, the session-start check, and Undo."""
import importlib.util
import json
import subprocess
import sys
import time
import urllib.error
from pathlib import Path

import pytest

import database
import server
from usage import LoggedDatabase

HOOK_PATH = Path(__file__).resolve().parent.parent / "hooks" / "session_context.py"
spec = importlib.util.spec_from_file_location("session_context_closes_when", HOOK_PATH)
hook = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hook)
closing = hook.closes_when

SCOPE = "project:demo"
ENV = {"MEMORY_CORE_URL": "http://memory.test:8420", "MEMORY_CORE_TOKEN": "tok"}


def save(db, closes_when, kind="handoff"):
    return db.remember(facts=["Open: finish the webhook retry."], embeddings=[None], scope=SCOPE, kind=kind,
                       source={"closes_when": closes_when})["saved_ids"][0]


# ---- validation and storage ------------------------------------------------

def test_conditions_are_normalized_and_reach_open_handoffs(tmp_path):
    db = LoggedDatabase(tmp_path / "c.db")
    save(db, [{"pr": 22, "repo": "KennyUMN/memory-core"}, {"commit": " ABC1234 "}, {"path": "./src/a.py", "contains": "x"}])
    [handoff] = db.open_handoffs(SCOPE)
    assert handoff["source"]["closes_when"] == [
        {"pr": 22, "repo": "KennyUMN/memory-core"}, {"commit": "abc1234"}, {"path": "src/a.py", "contains": "x"}]


@pytest.mark.parametrize("closes_when", [
    "PR #22",
    [{"pr": 1}, {"pr": 2}, {"pr": 3}, {"pr": 4}],
    [{}],
    ["pr"],
    [{"pr": 22, "commit": "abc1234"}],
    [{"pr": 22, "contains": "x"}],
    [{"pr": 0}],
    [{"pr": True}],
    [{"pr": "22"}],
    [{"pr": 22, "repo": "--web"}],
    [{"pr": 22, "repo": "evil.example/owner/name"}],
    [{"commit": "main"}],
    [{"commit": "--help"}],
    [{"path": "/etc/passwd"}],
    [{"path": "../other/a.py"}],
    [{"path": "~/notes.md"}],
    [{"path": "."}],
    [{"path": "a.py", "contains": ""}],
    [{"path": "a.py", "shell": "rm"}],
])
def test_malformed_conditions_are_rejected(tmp_path, closes_when):
    with pytest.raises(ValueError):
        save(LoggedDatabase(tmp_path / "c.db"), closes_when)


def test_conditions_are_only_for_handoffs(tmp_path):
    with pytest.raises(ValueError, match="handoff"):
        save(LoggedDatabase(tmp_path / "c.db"), [{"pr": 22}], kind="fact")


def test_undo_of_an_automatic_close_drops_the_conditions(tmp_path):
    db = LoggedDatabase(tmp_path / "c.db")
    auto, manual = save(db, [{"pr": 22}]), save(db, [{"pr": 23}])
    db.forget(auto, closing.REASON_PREFIX + "PR #22 merged")
    db.forget(manual, "done")
    assert db.restore(auto) == "closes_when met: PR #22 merged" and db.restore(manual) == "done"
    sources = {h["id"]: h["source"] for h in db.open_handoffs(SCOPE)}
    assert sources == {auto: {}, manual: {"closes_when": [{"pr": 23}]}}
    assert closing.REASON_PREFIX == database.CLOSES_WHEN_REASON


@pytest.mark.asyncio
async def test_mcp_and_rest_store_conditions_and_reject_bad_ones(tmp_path, monkeypatch):
    db = LoggedDatabase(tmp_path / "c.db")
    monkeypatch.setattr(server, "db", db)

    async def embed(texts):
        return [None] * len(texts)

    monkeypatch.setattr(server.embedder, "embed_passages", embed)
    await server.memory_remember(["Open: merge it."], kind="handoff", scope=SCOPE, source="user said",
                                 closes_when=[server.CloseCondition(pr=22)])
    assert db.open_handoffs(SCOPE)[0]["source"] == {"ref": "user said", "closes_when": [{"pr": 22}]}
    with pytest.raises(server.ToolError, match="handoff"):
        await server.memory_remember(["Port is 8420."], scope=SCOPE, closes_when=[server.CloseCondition(pr=22)])

    req = server.RememberRequest(facts=["Open: land it."], kind="handoff", scope=SCOPE, closes_when=[{"commit": "abc1234"}])
    await server.remember_api(req, agent="test")
    assert db.open_handoffs(SCOPE)[0]["source"] == {"closes_when": [{"commit": "abc1234"}]}
    bad = server.RememberRequest(facts=["Open: x."], kind="handoff", scope=SCOPE, closes_when=[{"pr": 1, "commit": "abc1234"}])
    with pytest.raises(server.HTTPException) as err:
        await server.remember_api(bad, agent="test")
    assert err.value.status_code == 422
    with pytest.raises(ValueError):
        server.CloseCondition(merged_pr=22)


@pytest.mark.parametrize("pr", [True, "22", 22.0])
def test_the_api_does_not_coerce_pr_numbers(pr):
    with pytest.raises(ValueError):
        server.CloseCondition(pr=pr)


# ---- session-start check ---------------------------------------------------

def git(*args, cwd):
    out = subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *args], cwd=cwd, check=True,
                         capture_output=True, text=True)
    return out.stdout.strip()


def commit(repo, name, text):
    (repo / name).write_text(text)
    git("add", ".", cwd=repo)
    git("commit", "-q", "-m", name, cwd=repo)
    return git("rev-parse", "HEAD", cwd=repo)


@pytest.fixture
def repo(tmp_path):
    """A clone named Demo whose main branch is pushed to a local bare remote."""
    git("init", "-q", "--bare", "-b", "main", str(tmp_path / "remote.git"), cwd=tmp_path)
    path = tmp_path / "Demo"
    git("clone", "-q", str(tmp_path / "remote.git"), str(path), cwd=tmp_path)
    git("checkout", "-q", "-b", "main", cwd=path)
    commit(path, "config.py", "PORT = 8420\n")
    git("push", "-q", "origin", "main", cwd=path)
    return path


@pytest.fixture
def gh(tmp_path, monkeypatch):
    """A stand-in `gh` on PATH: PR 22 is merged, 23 is open, 24 was closed unmerged, anything else fails.

    The budgets are widened because macOS can take seconds to start a newly written script under load."""
    monkeypatch.setattr(closing, "GH_BUDGET", 30.0)
    monkeypatch.setattr(closing, "CHECK_BUDGET", 60.0)
    folder = tmp_path / "bin"
    folder.mkdir()
    script = folder / "gh"
    script.write_text('#!/bin/sh\necho "$@" >> "$(dirname "$0")/calls"\n'
                      'case "$3" in 22) echo MERGED;; 23) echo OPEN;; 24) echo CLOSED;; *) exit 1;; esac\n')
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{folder}:/usr/bin:/bin:" + str(Path(sys.executable).parent))
    return folder / "calls"


def handoff(mid, *conditions, scope=SCOPE):
    return {"id": mid, "scope": scope, "content": f"OPEN {mid}: finish it.", "source": {"closes_when": list(conditions)}}


def close(repo, *handoffs):
    forgot = []
    pack = hook.retire_met_handoffs(str(repo), SCOPE, {"open_handoffs": list(handoffs)},
                                    lambda mid, reason: forgot.append((mid, reason)))
    return forgot, [h["id"] for h in pack["open_handoffs"]]


def test_file_and_commit_conditions_close_on_the_default_branch(repo):
    sha = git("rev-parse", "HEAD", cwd=repo)
    forgot, kept = close(repo, handoff(1, {"path": "config.py", "contains": "8420"}), handoff(2, {"commit": sha[:10]}),
                         handoff(3, {"path": "config.py"}), handoff(4, {"path": "config.py", "contains": "9999"}),
                         handoff(5, {"path": "missing.py"}))
    assert forgot == [(1, "closes_when met: config.py contains '8420' in origin/main"),
                      (2, f"closes_when met: commit {sha[:10]} is in origin/main"),
                      (3, "closes_when met: config.py exists in origin/main")]
    assert kept == [4, 5]


def test_unmerged_and_uncommitted_work_does_not_close(repo):
    git("checkout", "-q", "-b", "feat/x", cwd=repo)
    sha = commit(repo, "retry.py", "RETRIES = 3\n")
    (repo / "config.py").write_text("PORT = 9000\n")
    waiting = [handoff(1, {"commit": sha}), handoff(2, {"path": "retry.py"}),
               handoff(3, {"path": "config.py", "contains": "9000"})]
    assert close(repo, *waiting) == ([], [1, 2, 3])

    git("push", "-q", "origin", "feat/x:main", cwd=repo)
    git("fetch", "-q", cwd=repo)
    forgot, kept = close(repo, *waiting)
    assert [mid for mid, _ in forgot] == [1, 2] and kept == [3]


def test_paths_resolve_from_the_repo_root_in_a_subdirectory(repo):
    (repo / "sub").mkdir()
    assert close(repo / "sub", handoff(1, {"path": "config.py"}))[1] == []


def test_only_a_merged_pr_closes_a_handoff(repo, gh):
    forgot, kept = close(repo, handoff(1, {"pr": 22}), handoff(2, {"pr": 23}), handoff(3, {"pr": 24}),
                         handoff(4, {"pr": 99}), handoff(5, {"pr": 22, "repo": "o/other"}))
    assert forgot == [(1, "closes_when met: PR #22 merged"), (5, "closes_when met: PR o/other#22 merged")]
    assert kept == [2, 3, 4]
    calls = gh.read_text().splitlines()
    assert len(calls) == 5 and sum("--repo o/other" in c for c in calls) == 1


def test_every_condition_must_hold(repo, gh):
    port = {"path": "config.py", "contains": "8420"}
    forgot, kept = close(repo, handoff(1, {"pr": 22}, port), handoff(2, {"pr": 23}, port))
    assert forgot == [(1, "closes_when met: PR #22 merged; config.py contains '8420' in origin/main")] and kept == [2]


def test_missing_or_slow_gh_keeps_the_handoff(repo, gh, monkeypatch):
    gh.parent.joinpath("gh").write_text("#!/bin/sh\nexec sleep 60\n")
    monkeypatch.setattr(closing, "GH_BUDGET", 0.5)
    start = time.monotonic()
    forgot, kept = close(repo, handoff(1, {"pr": 22}), handoff(2, {"pr": 23}), handoff(3, {"path": "config.py"}))
    assert [mid for mid, _ in forgot] == [3] and kept == [1, 2]
    assert time.monotonic() - start < 30

    real_run = subprocess.run

    def without_gh(cmd, **kwargs):
        if cmd[0] == "gh":
            raise FileNotFoundError("gh")
        return real_run(cmd, **kwargs)

    monkeypatch.setattr(closing.subprocess, "run", without_gh)
    assert close(repo, handoff(1, {"pr": 22})) == ([], [1])


def test_a_repo_without_a_remote_decides_nothing_locally(tmp_path):
    local = tmp_path / "local"
    local.mkdir()
    git("init", "-q", "-b", "main", cwd=local)
    sha = commit(local, "a.py", "x\n")
    assert close(local, handoff(1, {"commit": sha}), handoff(2, {"path": "a.py"})) == ([], [1, 2])


@pytest.mark.parametrize("closes_when", [
    "PR #22", [], ["pr"], [{}], [{"pr": "22"}], [{"pr": True}], [{"pr": 22, "repo": "--web"}], [{"commit": "HEAD"}],
    [{"commit": 1234567}], [{"path": 3}], [{"path": "config.py", "contains": 8420}], [{"path": "config.py"}, "junk"],
])
def test_malformed_stored_conditions_never_close(repo, gh, closes_when):
    bad = {"id": 1, "scope": SCOPE, "content": "x", "source": {"closes_when": closes_when}}
    assert close(repo, bad) == ([], [1])


def test_other_scopes_and_unreachable_servers_are_left_alone(repo):
    assert close(repo, handoff(1, {"path": "config.py"}, scope="project:other")) == ([], [1])

    def down(mid, reason):
        raise urllib.error.URLError("down")

    pack = hook.retire_met_handoffs(str(repo), SCOPE, {"open_handoffs": [handoff(1, {"path": "config.py"})]}, down)
    assert [h["id"] for h in pack["open_handoffs"]] == [1]


def test_session_start_retires_met_handoffs_before_rendering(repo):
    calls = []

    def api(url, token, path, body):
        calls.append((path, body))
        return {"scope": SCOPE, "memories": [], "to_verify": [], "open_handoffs": [
            handoff(91, {"path": "config.py", "contains": "8420"}), handoff(92, {"path": "nope.py"})]}

    text = hook.run(json.dumps({"cwd": str(repo)}), ENV, api)
    assert calls[1:] == [("/api/v1/forget", {"id": 91, "reason": "closes_when met: config.py contains '8420' in origin/main"})]
    assert "#92" in text and "#91" not in text
