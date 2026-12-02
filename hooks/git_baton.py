"""Git baton: what a session left unfinished in a repo, read from git alone (no LLM).

A baton is one kind=handoff memory tagged "auto-git" and "branch:<name>". hooks/session_end.py
writes or replaces it when a session ends with uncommitted files or commits on no remote, and both
hooks retire it once that branch is clean and pushed. Stdlib only.
"""
import subprocess
from typing import Any, Dict, List, Optional

GIT_TIMEOUT = 2.0
BATON_TAG = "auto-git"
MAX_FILES_SHOWN = 4
MAX_PATH_CHARS = 60


def _git(cwd: str, *args: str) -> Optional[str]:
    out = subprocess.run(["git", "-C", cwd, *args], capture_output=True, text=True, timeout=GIT_TIMEOUT)
    return out.stdout.strip() if out.returncode == 0 else None


def git_state(cwd: str) -> Dict[str, Any]:
    """Branch, short HEAD, uncommitted paths, and commits on no remote for the checkout at cwd.

    Repos without any remote report 0 unpushed commits, since there is nowhere to push them."""
    branch = _git(cwd, "symbolic-ref", "--short", "-q", "HEAD") or "detached"
    sha = _git(cwd, "rev-parse", "--short", "HEAD")
    status = _git(cwd, "status", "--porcelain") or ""
    dirty = [line[3:] for line in status.splitlines() if line.strip()]
    unpushed = 0
    if sha and _git(cwd, "remote"):
        unpushed = int(_git(cwd, "rev-list", "--count", "HEAD", "--not", "--remotes") or 0)
    return {"branch": branch, "sha": sha or "no-commits", "dirty": dirty, "unpushed": unpushed}


def is_clean(state: Dict[str, Any]) -> bool:
    return not state["dirty"] and not state["unpushed"]


def baton_tags(branch: str) -> List[str]:
    return [BATON_TAG, f"branch:{branch}"]


def is_baton_for(memory: Dict[str, Any], branch: str) -> bool:
    tags = memory.get("tags") or []
    return BATON_TAG in tags and f"branch:{branch}" in tags


def _short(path: str) -> str:
    return path if len(path) <= MAX_PATH_CHARS else "…" + path[-(MAX_PATH_CHARS - 1):]


def baton_text(state: Dict[str, Any]) -> str:
    """One handoff sentence naming the leftover work; only meaningful when the state is not clean."""
    parts = []
    dirty = state["dirty"]
    if dirty:
        shown = ", ".join(_short(p) for p in dirty[:MAX_FILES_SHOWN])
        more = f", +{len(dirty) - MAX_FILES_SHOWN} more" if len(dirty) > MAX_FILES_SHOWN else ""
        parts.append(f"{len(dirty)} uncommitted file(s) ({shown}{more})")
    if state["unpushed"]:
        parts.append(f"{state['unpushed']} commit(s) on no remote")
    return (f"A session ended on branch {state['branch']} at {state['sha']} with {' and '.join(parts)}. "
            "Check this work before starting something new; this baton retires itself once the branch "
            "is clean and pushed.")
