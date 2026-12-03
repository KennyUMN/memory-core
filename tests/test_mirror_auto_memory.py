import importlib.util
import io
import json
import subprocess
import sys
import urllib.error
from pathlib import Path

import pytest

HOOK_PATH = Path(__file__).resolve().parent.parent / "hooks" / "mirror_auto_memory.py"
spec = importlib.util.spec_from_file_location("mirror_auto_memory", HOOK_PATH)
mirror = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mirror)

NOTE = """---
name: deploy-steps
description: Production deploys copy server.py and usage.py, then restart the unit
metadata:
  node_type: memory
  type: project
---

Back up first, then scp the two files and restart memory-core.
"""


class FakeServer:
    def __init__(self, conflict_on_supersede=False):
        self.calls, self.next_id, self.conflict = [], 100, conflict_on_supersede

    def __call__(self, path, body):
        self.calls.append((path, body))
        if path == "/api/v1/remember":
            if self.conflict and body.get("supersedes"):
                raise urllib.error.HTTPError(path, 409, "retired", {}, None)
            self.next_id += 1
            return {"saved_ids": [self.next_id]}
        return {"ok": True}

    def remembered(self):
        return [b for p, b in self.calls if p == "/api/v1/remember"]


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A fake home with one git repo (~/code/demo-app) and its Claude projects folder."""
    home = tmp_path / "home"
    repo = home / "code" / "demo.app"
    repo.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    projects = home / ".claude" / "projects"
    monkeypatch.setattr(mirror, "PROJECTS_DIR", projects)
    monkeypatch.setattr(mirror.Path, "home", classmethod(lambda cls: home))
    folder = mirror.encode(str(repo))
    (projects / folder / "memory").mkdir(parents=True)
    return {"home": home, "repo": repo, "folder": folder, "memory": projects / folder / "memory"}


def test_encode_and_decode_round_trip_through_dots_and_hyphens(tmp_path):
    target = tmp_path / "a.b" / "my-repo"
    target.mkdir(parents=True)
    (tmp_path / "a").mkdir()  # a shorter look-alike sibling must not derail the walk
    assert mirror.decode(mirror.encode(str(target))) == target
    assert mirror.decode(mirror.encode(str(tmp_path / "missing"))) is None


def test_scope_for_maps_repo_home_plain_folder_and_outside_paths(home, tmp_path):
    assert mirror.scope_for(home["folder"], home["home"]) == "project:demo.app"
    assert mirror.scope_for(mirror.encode(str(home["home"])), home["home"]) == "global"
    plain = home["home"] / "Notes"
    plain.mkdir()
    assert mirror.scope_for(mirror.encode(str(plain)), home["home"]) == "project:notes"
    outside = tmp_path / "scratch"
    outside.mkdir()
    assert mirror.scope_for(mirror.encode(str(outside)), home["home"]) is None


def test_parse_reads_frontmatter_and_metadata_type():
    meta, body = mirror.parse(NOTE)
    assert meta["description"].startswith("Production deploys") and meta["type"] == "project"
    assert body.startswith("Back up first")
    assert mirror.parse("no frontmatter here") == ({}, "no frontmatter here")
    assert mirror.parse('---\ndescription: "Quoted summary"\n---\nbody')[0]["description"] == "Quoted summary"


def test_sync_sends_new_files_once_with_tags_and_source(home):
    (home["memory"] / "deploy-steps.md").write_text(NOTE)
    (home["memory"] / "MEMORY.md").write_text("- [Deploy steps](deploy-steps.md)")
    state, server = {}, FakeServer()
    report = mirror.sync_folder(home["folder"], state, server)
    assert report["sent"] == 1 and report["scope"] == "project:demo.app"
    sent = server.remembered()[0]
    assert sent["facts"][0].startswith("Production deploys copy server.py") and "Back up first" in sent["facts"][0]
    assert {"auto-memory", "type:project", "file:deploy-steps"} <= set(sent["tags"])
    assert sent["source"].endswith(".claude/projects/" + home["folder"] + "/memory/deploy-steps.md")
    assert "supersedes" not in sent
    mirror.sync_folder(home["folder"], state, server)
    assert len(server.calls) == 1  # unchanged file: no second request


def test_changed_file_supersedes_and_deleted_file_is_retired(home):
    note = home["memory"] / "deploy-steps.md"
    note.write_text(NOTE)
    state, server = {}, FakeServer()
    mirror.sync_folder(home["folder"], state, server)
    first_id = state[str(note)]["id"]
    note.write_text(NOTE.replace("restart memory-core", "restart memory-core and curl /health"))
    mirror.sync_folder(home["folder"], state, server)
    assert server.remembered()[-1]["supersedes"] == first_id
    note.unlink()
    report = mirror.sync_folder(home["folder"], state, server)
    assert report["retired"] == 1 and state == {}
    assert server.calls[-1] == ("/api/v1/forget", {"id": first_id + 1, "reason": "Claude auto-memory file was deleted"})


def test_files_mentioning_credentials_are_never_sent(home):
    (home["memory"] / "test-account.md").write_text("---\nname: acct\n---\nEmail a@b.c, password `hunter2`.")
    (home["memory"] / "deploy-steps.md").write_text(NOTE)
    state, server = {}, FakeServer()
    report = mirror.sync_folder(home["folder"], state, server)
    assert report["flagged"] == ["test-account.md"] and report["sent"] == 1
    assert all("hunter2" not in b["facts"][0] for b in server.remembered())


def test_retired_previous_copy_falls_back_to_a_fresh_save(home):
    note = home["memory"] / "deploy-steps.md"
    note.write_text(NOTE)
    state = {str(note): {"sha": "old", "id": 7}}
    server = FakeServer(conflict_on_supersede=True)
    mirror.sync_folder(home["folder"], state, server)
    assert [b.get("supersedes") for b in server.remembered()] == [7, None]
    assert state[str(note)]["id"] == 101


def test_hook_mode_syncs_only_the_session_folder_and_never_fails(home, monkeypatch, tmp_path):
    monkeypatch.setattr(mirror, "STATE_PATH", tmp_path / "state.json")
    (home["memory"] / "deploy-steps.md").write_text(NOTE)
    monkeypatch.setenv("MEMORY_CORE_URL", "http://127.0.0.1:9")  # unreachable
    monkeypatch.setenv("MEMORY_CORE_TOKEN", "t")
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"cwd": str(home["repo"])})))
    assert mirror.folders_to_sync([], {"cwd": str(home["repo"])}) == [home["folder"]]
    assert mirror.main([]) == 0


def test_state_survives_a_failure_midway(home, monkeypatch, tmp_path):
    monkeypatch.setattr(mirror, "STATE_PATH", tmp_path / "state.json")
    (home["memory"] / "a.md").write_text(NOTE)
    (home["memory"] / "b.md").write_text(NOTE.replace("deploys", "rollbacks"))
    server = FakeServer()

    def flaky(path, body):
        if len(server.calls) == 1:
            raise OSError("network down")
        return server(path, body)

    monkeypatch.setattr(mirror, "make_post", lambda url, token: flaky)
    monkeypatch.setenv("MEMORY_CORE_URL", "http://memory.test")
    monkeypatch.setenv("MEMORY_CORE_TOKEN", "t")
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"cwd": str(home["repo"])})))
    assert mirror.main([]) == 0
    saved = json.loads((tmp_path / "state.json").read_text())
    assert list(saved) == [str(home["memory"] / "a.md")]
