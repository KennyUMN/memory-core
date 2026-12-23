"""Close conditions: what must be true for a handoff to retire itself at session start.

A handoff may carry source.closes_when, a list of {pr, repo?}, {commit}, or {path, contains?}. It is
resolved once every condition holds: the PR is merged (asked through `gh`), the commit is in the remote
default branch, or the file on that branch exists and contains the text. Commits and files are read from
the default branch as last fetched, so uncommitted or unmerged work never closes a handoff. Anything
that cannot be decided here (no remote, no `gh`, offline, malformed condition) counts as not met.
Stdlib only.
"""
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Set, Tuple

import git_baton

# Mirrors database.CLOSES_WHEN_REASON, which restore() matches so that an Undo sticks.
REASON_PREFIX = "closes_when met: "
# All checks of one session start share this many seconds, well inside the hook's own timeout. `gh` gets
# only part of it, so a hung network call still leaves time for the git checks.
CHECK_BUDGET = 2.5
GH_BUDGET = 2.0
MAX_WORKERS = 8
COMMIT_SHA = re.compile(r"[0-9a-f]{7,40}")
GITHUB_REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9_.-]+")
PullRequest = Tuple[Optional[str], int]


def conditions_of(handoff: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The handoff's close conditions, or [] when it has none or any entry is not an object."""
    source = handoff.get("source")
    raw = source.get("closes_when") if isinstance(source, dict) else None
    return raw if isinstance(raw, list) and all(isinstance(c, dict) for c in raw) else []


def _pull_request(condition: Dict[str, Any]) -> Optional[PullRequest]:
    pr, repo = condition.get("pr"), condition.get("repo")
    if type(pr) is not int or pr < 1:
        return None
    if repo is not None and not (isinstance(repo, str) and GITHUB_REPO.fullmatch(repo)):
        return None
    return repo, pr


def _is_merged(cwd: str, pull: PullRequest, deadline: float) -> bool:
    repo, pr = pull
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return False
    try:
        out = subprocess.run(
            ["gh", "pr", "view", str(pr), "--json", "state", "--jq", ".state", *(["--repo", repo] if repo else [])],
            cwd=cwd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=remaining)
    except (OSError, subprocess.SubprocessError, ValueError):
        return False
    return out.returncode == 0 and out.stdout.strip() == "MERGED"


def merged_pulls(cwd: str, handoffs: List[Dict[str, Any]]) -> Set[PullRequest]:
    """The pull requests named by these handoffs that GitHub reports as merged, asked in parallel."""
    pulls = list({p for h in handoffs for c in conditions_of(h) if (p := _pull_request(c))})
    if not pulls:
        return set()
    deadline = time.monotonic() + GH_BUDGET
    with ThreadPoolExecutor(MAX_WORKERS) as pool:
        merged = list(pool.map(lambda pull: _is_merged(cwd, pull, deadline), pulls))
    return {pull for pull, ok in zip(pulls, merged) if ok}


def _proof(cwd: str, condition: Dict[str, Any], ref: Optional[str], merged: Set[PullRequest]) -> Optional[str]:
    """What shows the condition holds, or None when it does not or cannot be decided here."""
    if "pr" in condition:
        pull = _pull_request(condition)
        return f"PR {pull[0] or ''}#{pull[1]} merged" if pull in merged else None
    if ref is None:
        return None
    if "commit" in condition:
        sha = str(condition["commit"])
        return f"commit {sha} is in {ref}" if COMMIT_SHA.fullmatch(sha) and git_baton.landed_in(cwd, sha, ref) else None
    path, contains = condition.get("path"), condition.get("contains")
    if not isinstance(path, str) or not path or not isinstance(contains, (str, type(None))):
        return None
    text = git_baton._git(cwd, "cat-file", "blob", f"{ref}:{path}")
    if text is None or (contains is not None and contains not in text):
        return None
    return f"{path} contains {contains!r} in {ref}" if contains else f"{path} exists in {ref}"


def met_reason(cwd: str, handoff: Dict[str, Any], ref: Optional[str], merged: Set[PullRequest],
               deadline: float) -> Optional[str]:
    """The retire reason naming the proof of every condition, or None unless all of them hold."""
    proofs = []
    for condition in conditions_of(handoff):
        if time.monotonic() >= deadline:
            return None
        try:
            proof = _proof(cwd, condition, ref, merged)
        except (OSError, subprocess.SubprocessError, ValueError):
            return None
        if proof is None:
            return None
        proofs.append(proof)
    return REASON_PREFIX + "; ".join(proofs) if proofs else None
