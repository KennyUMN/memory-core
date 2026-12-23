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


def test_git_state_reads_changed_files_and_unpushed_commits(tmp_path):
    repo = pushed_repo(tmp_path)
    state = baton.git_state(str(repo))
    assert (state["branch"], state["dirty"], state["untracked"], state["unpushed"]) == ("main", [], [], 0)
    assert state["checkout"].startswith(state["host"] + ":") and baton.is_clean(state)
    (repo / "a.py").write_text("x = 2\n")
    (repo / "notes.txt").write_text("scratch\n")
    git("commit", "-q", "--allow-empty", "-m", "wip", cwd=repo)
    state = baton.git_state(str(repo))
    assert state["dirty"] == ["a.py"] and state["untracked"] == ["notes.txt"] and state["unpushed"] == 1
    assert not baton.is_clean(state)


def test_untracked_files_alone_never_leave_a_baton(tmp_path):
    repo = pushed_repo(tmp_path)
    (repo / "notes.txt").write_text("scratch\n")
    assert baton.is_clean(baton.git_state(str(repo)))
    server = FakeServer()
    assert run_end(repo, server) == "" and server.posts == []


def test_repo_without_a_remote_has_nothing_to_push(tmp_path):
    repo = tmp_path / "local"
    repo.mkdir()
    git("init", "-q", cwd=repo)
    git("commit", "-q", "--allow-empty", "-m", "init", cwd=repo)
    assert baton.is_clean(baton.git_state(str(repo)))


def test_baton_text_names_files_and_commits_and_stays_short():
    state = {"branch": "feat/x", "sha": "abc1234", "host": "mac", "dirty": [f"dir/{'n' * 90}{i}.py" for i in range(6)],
             "untracked": ["notes.txt"], "unpushed": 2}
    text = baton.baton_text(state)
    assert "A session on mac ended on branch feat/x at abc1234" in text and "+2 more" in text
    assert "6 uncommitted file(s)" in text and "2 commit(s) on no remote and 1 untracked file(s)." in text
    assert len(text) < 500
    assert "with 1 commit(s) on no remote." in baton.baton_text({**state, "dirty": [], "untracked": [], "unpushed": 1})


def test_session_end_saves_a_baton_for_unfinished_work(tmp_path):
    repo = pushed_repo(tmp_path)
    (repo / "a.py").write_text("x = 2\n")
    server = FakeServer()
    assert run_end(repo, server) == "saved"
    [(path, body)] = server.posts
    assert path == "/api/v1/remember" and body["kind"] == "handoff" and body["scope"] == "project:demo"
    assert body["tags"] == baton.baton_tags(baton.git_state(str(repo))) and body["dedup"] is False
    assert body["tags"][:2] == ["auto-git", "branch:main"] and body["tags"][2].startswith("checkout:")
    assert "1 uncommitted file(s) (a.py)" in body["facts"][0] and body["source"].startswith("git:main@")


def test_session_end_replaces_a_changed_baton_and_skips_an_unchanged_one(tmp_path):
    repo = pushed_repo(tmp_path)
    (repo / "a.py").write_text("x = 2\n")
    state = baton.git_state(str(repo))
    text, tags = baton.baton_text(state), baton.baton_tags(state)
    other_branch = {"id": 8, "content": "old", "tags": [*tags[:1], "branch:dev", tags[2]]}
    same = FakeServer([{"id": 7, "content": text, "tags": tags}, other_branch])
    assert run_end(repo, same) == "" and same.posts == []

    stale = FakeServer([{"id": 7, "content": "older text", "tags": tags}, other_branch])
    assert run_end(repo, stale) == "saved"
    assert [p for p, _ in stale.posts] == ["/api/v1/forget", "/api/v1/remember"]
    assert stale.posts[0][1]["id"] == 7


def own_tags(repo):
    return baton.baton_tags(baton.git_state(str(repo)))


OTHER_CHECKOUT = ["auto-git", "branch:main", "checkout:laptop:0badc0de"]


def test_session_end_retires_the_baton_once_the_branch_is_clean_and_pushed(tmp_path):
    repo = pushed_repo(tmp_path)
    server = FakeServer([{"id": 7, "content": "old", "tags": own_tags(repo)}])
    assert run_end(repo, server) == "retired 1"
    assert server.posts == [("/api/v1/forget", {"id": 7, "reason": "branch main is clean and pushed"})]
    quiet = FakeServer()
    assert run_end(repo, quiet) == "" and quiet.posts == []


def test_batons_from_another_checkout_are_never_retired_or_replaced(tmp_path):
    repo = pushed_repo(tmp_path)
    theirs = {"id": 5, "scope": "project:demo", "content": "A session on laptop ended on branch main.", "tags": OTHER_CHECKOUT}
    clean = FakeServer([theirs])
    assert run_end(repo, clean) == "" and clean.posts == []
    (repo / "a.py").write_text("x = 2\n")
    dirty = FakeServer([theirs])
    assert run_end(repo, dirty) == "saved" and [p for p, _ in dirty.posts] == ["/api/v1/remember"]
    (repo / "a.py").write_text("x = 1\n")
    forgot = []
    pack = start.retire_clean_batons(str(repo), baton_pack(theirs), lambda i, r: forgot.append(i))
    assert forgot == [] and pack["open_handoffs"] == [theirs]


def test_session_end_main_always_exits_zero(tmp_path, monkeypatch, capsys):
    repo = pushed_repo(tmp_path)
    (repo / "a.py").write_text("x = 2\n")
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


NOTE = {"id": 9, "scope": "project:demo", "content": "OPEN: finish webhook retry.", "tags": []}


def main_baton(repo):
    return {"id": 7, "scope": "project:demo", "content": "A session ended on branch main.", "tags": own_tags(repo)}


def test_session_start_retires_batons_for_a_clean_branch_and_keeps_other_handoffs(tmp_path):
    repo = pushed_repo(tmp_path)
    forgot = []
    pack = start.retire_clean_batons(str(repo), baton_pack(main_baton(repo), NOTE), lambda i, r: forgot.append(i))
    assert forgot == [7] and pack["open_handoffs"] == [NOTE]


def test_session_start_keeps_the_baton_while_work_is_unfinished_or_the_server_is_down(tmp_path):
    repo = pushed_repo(tmp_path)
    MAIN_BATON = main_baton(repo)

    def down(i, r):
        raise urllib.error.URLError("unreachable")
    assert start.retire_clean_batons(str(repo), baton_pack(MAIN_BATON), down)["open_handoffs"] == [MAIN_BATON]
    (repo / "a.py").write_text("x = 2\n")
    forgot = []
    assert start.retire_clean_batons(str(repo), baton_pack(MAIN_BATON), forgot.append)["open_handoffs"] == [MAIN_BATON]
    assert forgot == []


def test_session_start_brief_drops_a_retired_baton(tmp_path):
    repo = pushed_repo(tmp_path)
    MAIN_BATON = main_baton(repo)
    calls = []

    def api(url, token, path, body):
        calls.append(path)
        return baton_pack(MAIN_BATON) if path == "/api/v1/context-pack" else {"retired": True}
    assert start.run(json.dumps({"cwd": str(repo)}), ENV, api) == ""
    assert calls == ["/api/v1/context-pack", "/api/v1/forget"]


def test_brief_labels_batons_left_on_another_host():
    mine = {"id": 7, "scope": "project:demo", "content": "A session on mac ended on branch main.",
            "tags": ["auto-git", "branch:main", "checkout:mac:1234abcd"]}
    theirs = {"id": 5, "scope": "project:demo", "content": "A session on laptop ended on branch main.", "tags": OTHER_CHECKOUT}
    text = start.render("project:demo", baton_pack(mine, theirs, NOTE), host="mac")
    assert "#5 [WIP on laptop: continue it there or coordinate; do not redo it here]" in text
    assert "#7 A session on mac" in text and "#9 OPEN" in text and text.count("WIP on") == 1
    assert "WIP on" not in start.render("project:demo", baton_pack(theirs), host=None)
    assert baton.baton_host(NOTE) is None and baton.baton_host(theirs) == "laptop"


def test_retire_reasons_match_what_the_dashboard_counts():
    import database
    assert database.GIT_BATON_TAG == baton.BATON_TAG
    assert database.baton_outcome("2026-12-02", baton.clean_reason("feat/x")) == "closed"
    assert database.baton_outcome("2026-12-02", baton.REPLACED_REASON) == "replaced"
    assert database.baton_outcome("2026-12-02", "handoff resolved") == "dismissed"
    assert database.baton_outcome(None, None) == "open"


def feature_commit_merged(repo):
    """A commit made on a feature branch, merged into main with a merge commit, and pushed."""
    git("checkout", "-q", "-b", "feat/x", cwd=repo)
    (repo / "b.py").write_text("y = 1\n")
    git("add", ".", cwd=repo)
    git("commit", "-q", "-m", "feature", cwd=repo)
    sha = baton.git_state(str(repo))["sha"]
    git("checkout", "-q", "main", cwd=repo)
    git("merge", "-q", "--no-ff", "-m", "merge feat/x", "feat/x", cwd=repo)
    git("push", "-q", "origin", "main", cwd=repo)
    return sha


def commit_baton(sha, mid=4, tags=None, extra=""):
    content = (f"A session on laptop ended on branch feat/x at {sha} with {extra}1 commit(s) on no remote. "
               "Check this work before starting something new.")
    return {"id": mid, "scope": "project:demo", "content": content, "tags": tags or OTHER_CHECKOUT}


def test_session_start_retires_a_baton_whose_commit_landed_in_the_default_branch(tmp_path):
    repo = pushed_repo(tmp_path)
    sha = feature_commit_merged(repo)
    (repo / "a.py").write_text("x = 2\n")  # unfinished work here must not block the merged check
    forgot = []
    pack = start.retire_clean_batons(str(repo), baton_pack(commit_baton(sha), NOTE), lambda i, r: forgot.append((i, r)))
    assert forgot == [(4, f"commit {sha} is merged into origin/main")] and pack["open_handoffs"] == [NOTE]
    tagged = commit_baton("0000000", tags=OTHER_CHECKOUT + [f"commit:{sha}"])
    assert start.retire_clean_batons(str(repo), baton_pack(tagged), lambda i, r: None)["open_handoffs"] == []


def test_batons_stay_open_until_their_commit_lands(tmp_path):
    repo = pushed_repo(tmp_path)
    git("commit", "-q", "--allow-empty", "-m", "local only", cwd=repo)
    unpushed = baton.git_state(str(repo))["sha"]
    keep = [commit_baton(unpushed), commit_baton("deadbee", mid=5),
            commit_baton(unpushed, mid=6, extra="1 uncommitted file(s) (a.py), "), NOTE]
    forgot = []
    pack = start.retire_clean_batons(str(repo), baton_pack(*keep), lambda i, r: forgot.append(i))
    assert forgot == [] and pack["open_handoffs"] == keep


def test_session_end_tags_the_commit_only_when_no_files_are_uncommitted(tmp_path):
    repo = pushed_repo(tmp_path)
    git("commit", "-q", "--allow-empty", "-m", "wip", cwd=repo)
    commits_only = FakeServer()
    assert run_end(repo, commits_only) == "saved"
    sha = baton.git_state(str(repo))["sha"]
    assert commits_only.posts[0][1]["tags"][-1] == f"commit:{sha}"
    (repo / "a.py").write_text("x = 2\n")
    dirty = FakeServer()
    assert run_end(repo, dirty) == "saved"
    assert not any(t.startswith("commit:") for t in dirty.posts[0][1]["tags"])


def test_merged_retire_reason_counts_as_closed_on_the_dashboard():
    import database
    assert database.baton_outcome("2026-12-03", baton.merged_reason("d3596cb", "origin/main")) == "closed"


def own_dirty_baton(repo, sha, branch="feat/x", mid=7):
    tags = baton.baton_tags({**baton.git_state(str(repo)), "branch": branch})
    content = (f"A session on laptop ended on branch {branch} at {sha} with 2 uncommitted file(s) (b.py, c.py). "
               "Check this work before starting something new.")
    return {"id": mid, "scope": "project:demo", "content": content, "tags": tags}


def test_session_start_retires_this_checkouts_dirty_baton_once_its_branch_landed(tmp_path):
    repo = pushed_repo(tmp_path)
    sha = feature_commit_merged(repo)
    forgot = []
    pack = start.retire_clean_batons(str(repo), baton_pack(own_dirty_baton(repo, sha), NOTE),
                                     lambda i, r: forgot.append((i, r)))
    assert forgot == [(7, f"commit {sha} is merged into origin/main")] and pack["open_handoffs"] == [NOTE]


def test_dirty_baton_from_another_branch_stays_while_its_files_could_still_be_around(tmp_path):
    repo = pushed_repo(tmp_path)
    sha = feature_commit_merged(repo)
    keep = [own_dirty_baton(repo, sha), {**own_dirty_baton(repo, sha, mid=8), "tags": OTHER_CHECKOUT}]
    (repo / "a.py").write_text("x = 2\n")
    assert start.retire_clean_batons(str(repo), baton_pack(*keep), lambda i, r: None)["open_handoffs"] == keep
    git("stash", "-q", cwd=repo)
    assert start.retire_clean_batons(str(repo), baton_pack(keep[0]), lambda i, r: None)["open_handoffs"] == [keep[0]]


def test_dirty_baton_stays_while_its_branch_has_commits_main_lacks(tmp_path):
    repo = pushed_repo(tmp_path)
    sha = feature_commit_merged(repo)
    git("checkout", "-q", "feat/x", cwd=repo)
    git("commit", "-q", "--allow-empty", "-m", "the files the baton listed", cwd=repo)
    git("checkout", "-q", "main", cwd=repo)
    keep = [own_dirty_baton(repo, sha)]
    assert start.retire_clean_batons(str(repo), baton_pack(*keep), lambda i, r: None)["open_handoffs"] == keep


def test_this_host_prefers_macos_local_hostname_over_dhcp_ip(monkeypatch):
    monkeypatch.setattr(baton.socket, "gethostname", lambda: "192.168.1.60")
    monkeypatch.setattr(baton.sys, "platform", "darwin")
    monkeypatch.setattr(
        baton.subprocess, "run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, stdout="Kennys-MacBook-Air\n", stderr=""),
    )
    assert baton.this_host() == "Kennys-MacBook-Air"

    monkeypatch.setattr(
        baton.subprocess, "run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 1, stdout="", stderr=""),
    )
    assert baton.this_host() == "192"

    monkeypatch.setattr(baton.sys, "platform", "linux")
    monkeypatch.setattr(baton.socket, "gethostname", lambda: "homeserver.local")
    assert baton.this_host() == "homeserver"


def test_legacy_numeric_host_baton_for_same_checkout_is_retired_and_deduped(tmp_path):
    repo = pushed_repo(tmp_path)
    state = baton.git_state(str(repo))
    path_hash = state["checkout"].rsplit(":", 1)[1]
    legacy = {"id": 41, "scope": "project:demo", "content": "A session on 192 ended on branch main.",
              "tags": ["auto-git", "branch:main", f"checkout:192:{path_hash}"]}
    same_path_other_host = {"id": 42, "scope": "project:demo", "content": "A session on laptop ended on branch main.",
                            "tags": ["auto-git", "branch:main", f"checkout:laptop:{path_hash}"]}
    other = {"id": 43, "scope": "project:demo", "content": "A session on laptop ended on branch main.",
             "tags": OTHER_CHECKOUT}

    # Clean branch retires the legacy IP-host baton for this checkout, never another named host's baton.
    clean = FakeServer([legacy, same_path_other_host, other])
    assert run_end(repo, clean) == "retired 1"
    assert clean.posts == [("/api/v1/forget", {"id": 41, "reason": "branch main is clean and pushed"})]

    forgot = []
    kept = start.retire_clean_batons(str(repo), baton_pack(legacy, same_path_other_host, other),
                                     lambda i, r: forgot.append(i))
    assert forgot == [41] and kept["open_handoffs"] == [same_path_other_host, other]

    # Dirty branch with an already-current baton plus a stale numeric-host duplicate retires only the duplicate.
    (repo / "a.py").write_text("x = 2\n")
    dirty_state = baton.git_state(str(repo))
    current = {"id": 44, "scope": "project:demo", "content": baton.baton_text(dirty_state),
               "tags": baton.baton_tags(dirty_state)}
    dedup = FakeServer([current, legacy, same_path_other_host])
    assert run_end(repo, dedup) == "retired 1"
    assert dedup.posts == [("/api/v1/forget", {"id": 41, "reason": baton.REPLACED_REASON})]


def test_legacy_numeric_host_dirty_baton_retires_once_its_branch_lands(tmp_path):
    repo = pushed_repo(tmp_path)
    sha = feature_commit_merged(repo)
    path_hash = baton.git_state(str(repo))["checkout"].rsplit(":", 1)[1]
    legacy_dirty = {
        "id": 51, "scope": "project:demo",
        "content": f"A session on 192 ended on branch feat/x at {sha} with 1 uncommitted file(s) (b.py).",
        "tags": ["auto-git", "branch:feat/x", f"checkout:192:{path_hash}"],
    }
    forgot = []
    pack = start.retire_clean_batons(str(repo), baton_pack(legacy_dirty, NOTE),
                                     lambda i, r: forgot.append((i, r)))
    assert forgot == [(51, f"commit {sha} is merged into origin/main")]
    assert pack["open_handoffs"] == [NOTE]
