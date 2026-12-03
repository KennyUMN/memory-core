#!/usr/bin/env python3
"""SessionEnd hook (Claude Code & Antigravity): leave a git baton for the next agent in this repo.

When a session ends with uncommitted files or commits on no remote, saves one kind=handoff memory
in the repo scope (see git_baton.py), replacing this checkout's previous baton for the same branch.
When the branch is clean and pushed, retires that baton instead. The next session's
hooks/session_context.py shows open batons in its startup brief.

Stdlib only. It never fails the session: every error ends in a quiet exit 0.
"""
import json
import os
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
import git_baton  # noqa: E402
from session_context import REQUEST_TIMEOUT, _extract_cwd, api, project_scope  # noqa: E402

BROWSE_LIMIT = 50

Get = Callable[[str, str, str], Dict[str, Any]]
Post = Callable[[str, str, str, dict], Dict[str, Any]]


def get(url: str, token: str, path: str) -> Dict[str, Any]:
    req = urllib.request.Request(url.rstrip("/") + path, headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
        return json.loads(resp.read())


def open_batons(url: str, token: str, scope: str, state: Dict[str, Any], fetch: Get) -> List[Dict[str, Any]]:
    query = urllib.parse.urlencode({"scope": scope, "kind": "handoff", "limit": BROWSE_LIMIT})
    items = fetch(url, token, f"/api/v1/browse?{query}").get("items", [])
    return [m for m in items if git_baton.is_own_baton(m, state)]


def run(stdin_text: str, env: dict, post: Optional[Post] = None, fetch: Optional[Get] = None) -> str:
    """Write, replace, or retire this branch's baton; returns what happened ("" when nothing did)."""
    post, fetch = post or api, fetch or get
    url, token = env.get("MEMORY_CORE_URL"), env.get("MEMORY_CORE_TOKEN")
    cwd = _extract_cwd(json.loads(stdin_text or "{}"))
    if not (url and token and cwd):
        return ""
    scope = project_scope(cwd)
    if not scope:
        return ""
    state = git_baton.git_state(cwd)
    old = open_batons(url, token, scope, state, fetch)
    if git_baton.is_clean(state):
        for m in old:
            post(url, token, "/api/v1/forget", {"id": m["id"], "reason": git_baton.clean_reason(state["branch"])})
        return f"retired {len(old)}" if old else ""

    text = git_baton.baton_text(state)
    if any(m["content"] == text for m in old):
        return ""
    for m in old:
        post(url, token, "/api/v1/forget", {"id": m["id"], "reason": git_baton.REPLACED_REASON})
    # Batons for other branches share this wording, so near-duplicate skipping must stay off.
    post(url, token, "/api/v1/remember", {
        "facts": [text], "kind": "handoff", "scope": scope, "tags": git_baton.baton_tags(state) + git_baton.commit_tags(state),
        "source": f"git:{state['branch']}@{state['sha']}", "dedup": False,
    })
    return "saved"


def main() -> int:
    try:
        run(sys.stdin.read(), dict(os.environ))
    except Exception as exc:  # a baton is best effort and must never fail the session
        print(f"memory-core baton skipped: {exc!r}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
