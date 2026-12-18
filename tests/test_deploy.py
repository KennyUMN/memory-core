import os
import sqlite3
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import deploy  # noqa: E402


def test_merge_config_keeps_production_values_only_for_kept_names():
    new = 'A = 1\nEMBEDDING_API_URL = os.getenv("X", "http://localhost")\nRERANK_RRF_WEIGHT = 0.05\n'
    prod = 'EMBEDDING_API_URL = os.getenv("X", "https://prod")\nA = 9\n'
    assert deploy.merge_config(new, prod) == 'A = 1\nEMBEDDING_API_URL = os.getenv("X", "https://prod")\nRERANK_RRF_WEIGHT = 0.05\n'


def test_merge_config_leaves_new_lines_when_production_lacks_them():
    new = 'EMBEDDING_API_KEY = ""\n'
    assert deploy.merge_config(new, "") == new


def test_plan_copies_changed_files_and_flags_content_git_never_saw():
    local = {"a.py": "1", "b.py": "2", "c.py": "3", "d.py": "4"}
    prod = {"a.py": "1", "b.py": "old", "c.py": "hand-edited"}
    steps = deploy.plan(local, prod, {"b.py": {"old", "2"}, "c.py": {"3"}})
    assert steps == {"same": ["a.py"], "copy": ["b.py", "c.py", "d.py"], "drifted": ["c.py"]}


def fake_server(tmp_path, dashboard_code):
    """A deploy dir plus stub sudo/systemctl/curl/journalctl on PATH, so the remote script runs locally."""
    home, app, bin_ = tmp_path / "home", tmp_path / "app", tmp_path / "bin"
    for d in (home, app / "data", app / "venv" / "bin", bin_):
        d.mkdir(parents=True)
    (app / "venv" / "bin" / "python").symlink_to(sys.executable)
    sqlite3.connect(app / "data" / "memory.db").execute("create table t (x)").connection.commit()
    (app / "server.py").write_text("OLD = 1\n")
    stubs = {
        "sudo": 'exec "$@"',
        "systemctl": 'case "$1" in show) echo 42;; restart) echo restart >> "$HOME/restarts";; esac',
        "curl": f"echo {dashboard_code}",
        "journalctl": "true",
    }
    for name, body in stubs.items():
        (bin_ / name).write_text(f"#!/bin/bash\n{body}\n")
        (bin_ / name).chmod(0o755)
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    (incoming / "server.py").write_text("NEW = 1\n")
    (incoming / "standing.py").write_text("BRIEF = 1\n")
    env = {**os.environ, "HOME": str(home), "PATH": f"{bin_}:{os.environ['PATH']}"}
    script = deploy.remote_script(str(app), str(incoming), "20261210-000000", ["server.py", "standing.py"], False)
    return app, home, env, script


def test_remote_script_installs_snapshots_and_smoke_tests(tmp_path):
    app, home, env, script = fake_server(tmp_path, 200)
    run = subprocess.run(["bash", "-s"], input=script, text=True, capture_output=True, env=env)
    assert run.returncode == 0, run.stderr
    assert (app / "server.py").read_text() == "NEW = 1\n" and (app / "standing.py").exists()
    assert (app / ".deploy-backup-20261210-000000" / "server.py").read_text() == "OLD = 1\n"
    assert (home / "backups" / "memory-core" / "memory-20261210-000000.db").exists()


def test_remote_script_rolls_back_when_the_smoke_test_fails(tmp_path):
    app, home, env, script = fake_server(tmp_path, 502)
    script = script.replace("sleep 1", "true")
    run = subprocess.run(["bash", "-s"], input=script, text=True, capture_output=True, env=env)
    assert run.returncode == 1 and "dashboard returned 502" in run.stderr
    assert (app / "server.py").read_text() == "OLD = 1\n" and not (app / "standing.py").exists()
    assert (home / "restarts").read_text().count("restart") == 2


def test_merge_config_keeps_production_rerank_endpoint():
    new = 'RERANK_API_URL = os.getenv("RERANK_API_URL", "https://openrouter.ai/api/v1/rerank")\n'
    prod = 'RERANK_API_URL = "https://prod/v1/rerank"\n'
    assert deploy.merge_config(new, prod) == prod
