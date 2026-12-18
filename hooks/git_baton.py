"""Git baton: what a session left unfinished in a repo, read from git alone (no LLM).

A baton is one kind=handoff memory tagged "auto-git", "branch:<name>", and "checkout:<host>:<hash>".
hooks/session_end.py writes or replaces it when a session ends with uncommitted changes to tracked
files or commits on no remote, and both hooks retire it once that branch is clean and pushed. A hook
only replaces or retires batons from its own checkout, so a clean clone on another machine never
hides work left on this one. The one exception is a baton with no uncommitted files whose commit
is already in the remote default branch: session start retires it from any checkout, since that
work has landed. Untracked files are named in a baton but never cause one. Stdlib only.
"""
import hashlib
import re
import socket
import subprocess
import sys
from typing import Any, Dict, List, Optional

GIT_TIMEOUT = 2.0
BATON_TAG = "auto-git"
MAX_FILES_SHOWN = 4
MAX_PATH_CHARS = 60
# database.py classifies retired batons by these phrases for the dashboard's closure count.
REPLACED_REASON = "replaced by a newer git baton"
CLEAN_REASON_SUFFIX = "is clean and pushed"
MERGED_REASON_MARK = "is merged into"
COMMIT_TAG_PREFIX = "commit:"
DEFAULT_BRANCH_REFS = ("origin/main", "origin/master")
# Batons written before the commit tag existed name their commit as "... on branch X at <sha> with ...".
TEXT_COMMIT = re.compile(r" at ([0-9a-f]{7,40}) with ")
UNCOMMITTED_MARK = "uncommitted file"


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


def _macos_local_hostname() -> Optional[str]:
    if sys.platform != "darwin":
        return None
    try:
        out = subprocess.run(
            ["scutil", "--get", "LocalHostName"],
            capture_output=True, text=True, timeout=GIT_TIMEOUT,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    name = out.stdout.strip() if out.returncode == 0 else ""
    return name.replace(":", "-") if name else None


def this_host() -> str:
    """Stable machine name; prefers macOS LocalHostName so DHCP IP hostnames ('192') do not split batons."""
    return _macos_local_hostname() or socket.gethostname().split(".")[0]


def clean_reason(branch: str) -> str:
    return f"branch {branch} {CLEAN_REASON_SUFFIX}"


def merged_reason(sha: str, ref: str) -> str:
    return f"commit {sha} {MERGED_REASON_MARK} {ref}"


def commit_tags(state: Dict[str, Any]) -> List[str]:
    """A commit tag for a baton whose only leftover work is commits, so landing them resolves it."""
    return [] if state["dirty"] or state["sha"] == "no-commits" else [f"{COMMIT_TAG_PREFIX}{state['sha']}"]


def baton_commit(memory: Dict[str, Any]) -> Optional[str]:
    """The commit a git baton resolves with, or None when it also holds uncommitted files."""
    tags = memory.get("tags") or []
    if BATON_TAG not in tags:
        return None
    tagged = next((t[len(COMMIT_TAG_PREFIX):] for t in tags if t.startswith(COMMIT_TAG_PREFIX)), None)
    if tagged:
        return tagged
    content = memory.get("content") or ""
    match = TEXT_COMMIT.search(content)
    return match.group(1) if match and UNCOMMITTED_MARK not in content else None


def left_behind_commit(cwd: str, memory: Dict[str, Any], state: Dict[str, Any]) -> Optional[str]:
    """The commit that resolves a baton this checkout wrote on another branch, or None.

    Git carries uncommitted changes across a branch switch, so once this checkout has no uncommitted
    or stashed changes, the files such a baton listed were committed or dropped. What is left is its
    branch: the local tip when the branch still exists, else the commit the baton names."""
    tags = memory.get("tags") or []
    if state["dirty"] or not same_checkout(memory, state):
        return None
    branch = next((t[len("branch:"):] for t in tags if t.startswith("branch:")), None)
    if branch in (None, state["branch"]) or _git(cwd, "stash", "list"):
        return None
    match = TEXT_COMMIT.search(memory.get("content") or "")
    tip = _git(cwd, "rev-parse", "--verify", "-q", "--short", f"refs/heads/{branch}")
    return tip or (match.group(1) if match else None)


def default_branch_ref(cwd: str) -> Optional[str]:
    """The remote default branch as already fetched (no network), e.g. origin/main."""
    head = _git(cwd, "symbolic-ref", "--short", "-q", "refs/remotes/origin/HEAD")
    candidates = ((head,) if head else ()) + DEFAULT_BRANCH_REFS
    return next((ref for ref in candidates if _git(cwd, "rev-parse", "--verify", "-q", ref)), None)


def landed_in(cwd: str, sha: str, ref: str) -> bool:
    """True when sha exists in this clone and is reachable from ref; unknown commits count as not landed."""
    if _git(cwd, "cat-file", "-e", f"{sha}^{{commit}}") is None:
        return False
    return _git(cwd, "merge-base", "--is-ancestor", sha, ref) is not None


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


def _checkout_hash(checkout: str) -> str:
    return checkout.rsplit(":", 1)[-1]


def same_checkout(memory: Dict[str, Any], state: Dict[str, Any]) -> bool:
    """True when a baton belongs to this checkout, including legacy numeric IPv4 host tags (e.g. '192')."""
    tags = memory.get("tags") or []
    if BATON_TAG not in tags:
        return False
    if f"checkout:{state['checkout']}" in tags:
        return True
    want_hash = _checkout_hash(state["checkout"])
    for tag in tags:
        if tag.startswith("checkout:") and tag.count(":") == 2:
            _, host, path_hash = tag.split(":")
            if host.isdigit() and path_hash == want_hash:
                return True
    return False


def is_own_baton(memory: Dict[str, Any], state: Dict[str, Any]) -> bool:
    """A baton this checkout wrote for its current branch."""
    tags = set(memory.get("tags") or [])
    return BATON_TAG in tags and f"branch:{state['branch']}" in tags and same_checkout(memory, state)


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
