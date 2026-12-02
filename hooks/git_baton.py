"""Git baton: what a session left unfinished in a repo, read from git alone (no LLM).

A baton is one kind=handoff memory tagged "auto-git", "branch:<name>", and "checkout:<host>:<hash>".
hooks/session_end.py writes or replaces it when a session ends with uncommitted changes to tracked
files or commits on no remote, and both hooks retire it once that branch is clean and pushed. A hook
only replaces or retires batons from its own checkout, so a clean clone on another machine never
hides work left on this one. Untracked files are named in a baton but never cause one. Stdlib only.
"""
import hashlib
import socket
import subprocess
from typing import Any, Dict, List, Optional

GIT_TIMEOUT = 2.0
BATON_TAG = "auto-git"
MAX_FILES_SHOWN = 4
MAX_PATH_CHARS = 60
# database.py classifies retired batons by these phrases for the dashboard's closure count.
REPLACED_REASON = "replaced by a newer git baton"
CLEAN_REASON_SUFFIX = "is clean and pushed"


def _git(cwd: str, *args: str) -> Optional[str]:
    out = subprocess.run(["git", "-C", cwd, *args], capture_output=True, text=True, timeout=GIT_TIMEOUT)
    # Only trailing whitespace: porcelain status lines start with a meaningful space (" M path").
    return out.stdout.rstrip() if out.returncode == 0 else None


def git_state(cwd: str) -> Dict[str, Any]:
    """Branch, short HEAD, changed tracked paths, untracked paths, and commits on no remote at cwd.

    Repos without any remote report 0 unpushed commits, since there is nowhere to push them."""
    branch = _git(cwd, "symbolic-ref", "--short", "-q", "HEAD") or "detached"
    sha = _git(cwd, "rev-parse", "--short", "HEAD")
    lines = [line for line in (_git(cwd, "status", "--porcelain") or "").splitlines() if line.strip()]
    unpushed = 0
    if sha and _git(cwd, "remote"):
        unpushed = int(_git(cwd, "rev-list", "--count", "HEAD", "--not", "--remotes") or 0)
    host = this_host()
    toplevel = _git(cwd, "rev-parse", "--show-toplevel") or cwd
    return {"branch": branch, "sha": sha or "no-commits", "host": host,
            "checkout": f"{host}:{hashlib.sha1(toplevel.encode()).hexdigest()[:8]}",
            "dirty": [line[3:] for line in lines if not line.startswith("??")],
            "untracked": [line[3:] for line in lines if line.startswith("??")],
            "unpushed": unpushed}


def this_host() -> str:
    return socket.gethostname().split(".")[0]


def clean_reason(branch: str) -> str:
    return f"branch {branch} {CLEAN_REASON_SUFFIX}"


def baton_host(memory: Dict[str, Any]) -> Optional[str]:
    """The host that wrote a git baton, or None for any other memory."""
    tags = memory.get("tags") or []
    if BATON_TAG not in tags:
        return None
    return next((t.split(":")[1] for t in tags if t.startswith("checkout:") and t.count(":") >= 2), None)


def is_clean(state: Dict[str, Any]) -> bool:
    return not state["dirty"] and not state["unpushed"]


def baton_tags(state: Dict[str, Any]) -> List[str]:
    return [BATON_TAG, f"branch:{state['branch']}", f"checkout:{state['checkout']}"]


def is_own_baton(memory: Dict[str, Any], state: Dict[str, Any]) -> bool:
    """A baton this checkout wrote for its current branch."""
    return set(baton_tags(state)) <= set(memory.get("tags") or [])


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
    if state.get("untracked"):
        parts.append(f"{len(state['untracked'])} untracked file(s)")
    return (f"A session on {state['host']} ended on branch {state['branch']} at {state['sha']} with "
            f"{', '.join(parts[:-1]) + ' and ' + parts[-1] if len(parts) > 1 else parts[0]}. "
            "Check this work before starting something new; this baton retires itself once the branch "
            "is clean and pushed.")
