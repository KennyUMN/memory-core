"""Ship the committed HEAD to production: back up, merge config, restart, smoke-test, roll back on failure.

Usage: DEPLOY_HOST=user@host make deploy
  DEPLOY_DIR   remote checkout (default ~/stacks/memory-core)
  DRY_RUN=1    print the plan and stop
  FORCE=1      overwrite production files whose content git has never seen

Only files that differ from production are copied. A production file whose content matches no
version in git history holds edits made on the server; the deploy refuses to overwrite it unless
FORCE=1, so server-side fixes are not silently lost. Stdlib only.
"""
import os
import re
import shlex
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set

ROOT = Path(__file__).resolve().parent
DEPLOY_FILES = (
    "backfill_anchors.py", "backup.py", "config.py", "consolidate.py", "dashboard.html", "database.py",
    "embedder.py", "eval_cases.example.json", "eval_compare.py", "eval_recall.py", "handoff_review.py",
    "requirements.txt", "reranker.py", "server.py", "skills.py", "standing.py", "triage.py", "usage.py",
)
# Production config.py keeps its own values for these names (the systemd unit does not set them).
KEEP_CONFIG = ("EMBEDDING_API_URL", "EMBEDDING_API_KEY", "RERANK_API_URL", "RERANK_API_KEY")
SERVICE = "memory-core"
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]


def _assigned(line: str) -> Optional[str]:
    m = re.match(r"([A-Z_][A-Z0-9_]*)\s*=", line)
    return m.group(1) if m else None


def merge_config(new: str, prod: str, keep: Iterable[str] = KEEP_CONFIG) -> str:
    """The new config.py with production's assignment lines for the `keep` names."""
    keep = set(keep)
    prod_lines = {name: line for line in prod.splitlines() if (name := _assigned(line)) in keep}
    return "\n".join(prod_lines.get(_assigned(line) or "", line) for line in new.splitlines()) + "\n"


def plan(local: Dict[str, str], prod: Dict[str, str], known: Dict[str, Set[str]]) -> Dict[str, List[str]]:
    """Split files by git blob id: unchanged, to copy, and drifted (production content git never saw)."""
    out: Dict[str, List[str]] = {"same": [], "copy": [], "drifted": []}
    for name, blob in sorted(local.items()):
        remote = prod.get(name)
        if remote == blob:
            out["same"].append(name)
        else:
            out["copy"].append(name)
            if remote and remote not in known.get(name, set()):
                out["drifted"].append(name)
    return out


def remote_script(deploy_dir: str, incoming: str, stamp: str, files: List[str], reqs: bool) -> str:
    """Bash run on the server: back up, install, restart, smoke-test, roll back on any failure."""
    q = shlex.quote
    names = " ".join(q(f) for f in files)
    return f"""set -uo pipefail
cd {deploy_dir} || exit 1
B=.deploy-backup-{stamp}
mkdir "$B" || exit 1
for f in {names}; do if [ -f "$f" ]; then cp -p "$f" "$B/"; fi; done
mkdir -p "$HOME/backups/memory-core"
venv/bin/python -c "import sqlite3; s=sqlite3.connect('data/memory.db'); d=sqlite3.connect('$HOME/backups/memory-core/memory-{stamp}.db'); s.backup(d); d.close()" || exit 1
rollback() {{
  echo "deploy failed: $1; rolling back from $B" >&2
  for f in {names}; do if [ -f "$B/$f" ]; then cp -p "$B/$f" .; else rm -f "$f"; fi; done
  sudo systemctl restart {SERVICE}
  exit 1
}}
cp -p {q(incoming)}/* . || rollback "copy"
rm -rf {q(incoming)}
{'venv/bin/pip install -q -r requirements.txt || rollback "pip install"' if reqs else ':'}
venv/bin/python -m py_compile {" ".join(q(f) for f in files if f.endswith(".py")) or "config.py"} || rollback "py_compile"
sudo systemctl restart {SERVICE} || rollback "restart"
code=000
for i in $(seq 1 30); do
  code=$(curl -s -o /dev/null -w '%{{http_code}}' http://localhost:8420/dashboard || true)
  [ "$code" = 200 ] && break
  sleep 1
done
[ "$code" = 200 ] || rollback "dashboard returned $code"
systemctl is-active --quiet {SERVICE} || rollback "service not active"
pid=$(systemctl show -p MainPID --value {SERVICE})
errors=$(journalctl -u {SERVICE} _PID="$pid" --no-pager | grep -c -E 'Traceback|ERROR' || true)
[ "$errors" = 0 ] || rollback "$errors error lines in the new process log"
echo "deployed; backup $PWD/$B, db snapshot $HOME/backups/memory-core/memory-{stamp}.db"
"""


def _run(cmd: List[str], stdin: Optional[str] = None) -> str:
    return subprocess.run(cmd, input=stdin, capture_output=True, text=True, check=True, cwd=ROOT).stdout


def _known_blobs(files: Iterable[str]) -> Dict[str, Set[str]]:
    """Every blob id each file has had on any branch."""
    known: Dict[str, Set[str]] = {}
    raw = _run(["git", "log", "--all", "--format=", "--raw", "--no-abbrev", "--", *files])
    for line in raw.splitlines():
        meta, _, path = line.partition("\t")
        parts = meta.split()
        if len(parts) >= 4:
            known.setdefault(path, set()).update(p for p in parts[2:4] if set(p) != {"0"})
    return known


def main(env: Dict[str, str]) -> int:
    host = env.get("DEPLOY_HOST")
    if not host:
        print("set DEPLOY_HOST=user@host", file=sys.stderr)
        return 2
    deploy_dir = env.get("DEPLOY_DIR", "~/stacks/memory-core")
    head = _run(["git", "rev-parse", "--short", "HEAD"]).strip()
    dirty = _run(["git", "status", "--porcelain", "--", *DEPLOY_FILES]).strip()
    if dirty:
        print(f"note: deploying HEAD {head}; uncommitted edits are not deployed:\n{dirty}")
    with tempfile.TemporaryDirectory(prefix="memory-core-deploy-") as tmp:
        stage = Path(tmp)
        for name in DEPLOY_FILES:
            (stage / name).write_bytes(subprocess.run(["git", "show", f"HEAD:{name}"], capture_output=True,
                                                      check=True, cwd=ROOT).stdout)
        ssh = ["ssh", *SSH_OPTS, host]
        prod_config = _run([*ssh, f"cat {deploy_dir}/config.py"])
        (stage / "config.py").write_text(merge_config((stage / "config.py").read_text(), prod_config))
        local = dict(zip(DEPLOY_FILES, _run(["git", "hash-object", *[str(stage / f) for f in DEPLOY_FILES]]).split()))
        listing = _run([*ssh, f"cd {deploy_dir} && for f in {' '.join(DEPLOY_FILES)}; do "
                              '[ -f "$f" ] && echo "$f $(git hash-object "$f")"; done; true'])
        prod = dict(line.split() for line in listing.splitlines() if line.strip())
        known = _known_blobs(DEPLOY_FILES)
        known["config.py"] = known.get("config.py", set()) | {prod.get("config.py", "")}  # merged on purpose
        steps = plan(local, prod, known)
        print(f"HEAD {head} -> {host}:{deploy_dir}\n  copy: {', '.join(steps['copy']) or 'nothing'}")
        if steps["drifted"]:
            print(f"  drifted on the server (content not in git): {', '.join(steps['drifted'])}")
            if env.get("FORCE") != "1":
                print("refusing to overwrite server-side edits; commit them first or rerun with FORCE=1", file=sys.stderr)
                return 1
        if not steps["copy"] or env.get("DRY_RUN") == "1":
            return 0
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        incoming = f"/tmp/memory-core-deploy-{stamp}"
        _run([*ssh, f"mkdir -p {incoming}"])
        _run(["scp", "-q", *SSH_OPTS, *[str(stage / f) for f in steps["copy"]], f"{host}:{incoming}/"])
        script = remote_script(deploy_dir, incoming, stamp, steps["copy"], "requirements.txt" in steps["copy"])
        result = subprocess.run([*ssh, "bash -s"], input=script, text=True, cwd=ROOT)
        return result.returncode


if __name__ == "__main__":
    sys.exit(main(dict(os.environ)))
