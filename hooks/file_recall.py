#!/usr/bin/env python3
"""PreToolUse hook (Claude Code): inject memories anchored to the file being read or edited.

Intercepts Read/Edit/Write/MultiEdit calls inside a git repo, resolves the target file relative
to the repo root, and queries GET /api/v1/anchors (~5 ms SQLite lookup, no embedding/reranker call).
Memories already shown in the session (via SessionStart, prompt_recall, or an earlier file touch)
are skipped via seen_ids, and each file path is queried at most once per session so repeated reads
cost zero requests. Advisory only: never denies a tool call and always exits 0.

Stdlib only.
"""
import json
import os
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set

sys.path.insert(0, str(Path(__file__).resolve().parent))
import git_baton  # noqa: E402
import seen_ids  # noqa: E402
from prompt_recall import SOURCE_HEADER, SOURCE_VALUE, tag_moved_anchors  # noqa: E402
from session_context import (  # noqa: E402
    CLIP_HINT,
    DATA_NOTICE,
    _clip,
    _extract_cwd,
    _is_antigravity,
    any_clipped,
    project_scope,
    stale_tag,
)

REQUEST_TIMEOUT = 1.5
ANCHOR_LIMIT = 3
MAX_FETCH_LIMIT = 20
FILE_TOOLS = {"Read", "Edit", "Write", "MultiEdit", "NotebookEdit", "read_file", "edit_file", "write_file"}
SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", ".pytest_cache", "dist", "build"}

Fetch = Callable[[str, str, str], Dict[str, Any]]


def fetch(url: str, token: str, path: str) -> Dict[str, Any]:
    """GET a REST path labeled as hook traffic and return the decoded JSON reply."""
    req = urllib.request.Request(
        url.rstrip("/") + path,
        headers={"Authorization": f"Bearer {token}", SOURCE_HEADER: SOURCE_VALUE},
    )
    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
        return json.loads(resp.read())


def _extract_file_path(payload: Dict[str, Any]) -> Optional[str]:
    tool_input = payload.get("tool_input") or payload.get("toolInput") or {}
    if not isinstance(tool_input, dict):
        return None
    for key in ("file_path", "path", "Path", "TargetFile", "notebook_path"):
        val = tool_input.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _rel_repo_path(file_path: str, cwd: str) -> Optional[str]:
    """Repo-relative POSIX path when file_path lives inside this git repo (and not a vendor/cache dir)."""
    root_raw = git_baton._git(cwd, "rev-parse", "--show-toplevel")
    if not root_raw:
        return None
    try:
        root = Path(root_raw).resolve()
        candidate = Path(file_path)
        if not candidate.is_absolute():
            candidate = Path(cwd) / candidate
        resolved = candidate.resolve()
        rel = resolved.relative_to(root)
    except (OSError, ValueError):
        return None
    if not rel.parts or any(part in SKIP_DIRS for part in rel.parts):
        return None
    return rel.as_posix()


def _files_path(session_id: Any) -> Optional[Path]:
    base = seen_ids._path(session_id)
    return base.with_suffix(".files") if base else None


def _file_seen(session_id: Any, rel_path: str) -> bool:
    path = _files_path(session_id)
    if not path or not path.exists():
        return False
    try:
        return rel_path in json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return False


def _mark_file_seen(session_id: Any, rel_path: str) -> None:
    path = _files_path(session_id)
    if not path:
        return
    try:
        current: Set[str] = set(json.loads(path.read_text(encoding="utf-8"))) if path.exists() else set()
    except (OSError, ValueError, TypeError):
        current = set()
    current.add(rel_path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(sorted(current)), encoding="utf-8")
    except OSError:
        pass


def render(rel_path: str, scope: str, facts: Iterable[Dict[str, Any]]) -> str:
    items = list(facts)
    if not items:
        return ""
    lines = [f"memory-core notes for {rel_path} ({scope}):", f"  {DATA_NOTICE}"]
    if any_clipped(items):
        lines.append(f"  {CLIP_HINT}")
    lines += [
        f"  #{f['id']} [{f.get('kind', 'fact')}]{stale_tag(f)}{f.get('anchor_tag', '')} {_clip(f['content'])}"
        for f in items
    ]
    return "\n".join(lines)


def format_output(payload: Dict[str, Any], text: str) -> Dict[str, Any]:
    """Emit Antigravity injectSteps or Claude Code PreToolUse hookSpecificOutput."""
    if _is_antigravity(payload):
        return {"injectSteps": [{"systemMessage": {"systemMessage": text}}]}
    return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "additionalContext": text}}


def run(stdin_text: str, env: dict, get: Optional[Fetch] = None) -> str:
    """Anchored memory notes for the file being opened or edited, or "" when none apply."""
    url, token = env.get("MEMORY_CORE_URL"), env.get("MEMORY_CORE_TOKEN")
    payload = json.loads(stdin_text or "{}")
    tool = str(payload.get("tool_name") or payload.get("toolName") or "")
    if tool and tool not in FILE_TOOLS:
        return ""
    cwd = _extract_cwd(payload)
    file_path = _extract_file_path(payload)
    if not (url and token and cwd and file_path):
        return ""
    scope = project_scope(str(cwd))
    rel_path = _rel_repo_path(file_path, str(cwd)) if scope else None
    if not (scope and rel_path):
        return ""
    session_id = payload.get("session_id") or payload.get("conversationId")
    if _file_seen(session_id, rel_path):
        return ""
    seen = seen_ids.load(session_id)
    fetch_limit = min(MAX_FETCH_LIMIT, ANCHOR_LIMIT + len(seen))
    query = urllib.parse.urlencode({"scope": scope, "path": rel_path, "limit": fetch_limit})
    reply = (get if get is not None else fetch)(url, token, f"/api/v1/anchors?{query}")
    _mark_file_seen(session_id, rel_path)
    scope = reply.get("scope") or scope
    results = [r for r in (reply.get("results") or []) if r.get("id") not in seen][:ANCHOR_LIMIT]
    if not results:
        return ""
    tagged = tag_moved_anchors(results, scope, str(cwd))
    seen_ids.add(session_id, (m["id"] for m in tagged))
    return render(rel_path, scope, tagged)


def main() -> int:
    payload: Dict[str, Any] = {}
    try:
        raw = sys.stdin.read()
        payload = json.loads(raw or "{}")
        text = run(raw, dict(os.environ))
    except Exception as exc:  # advisory only; never block or fail a tool call
        print(f"memory-core file recall skipped: {exc!r}", file=sys.stderr)
        if _is_antigravity(payload):
            print("{}")
        return 0
    if text:
        print(json.dumps(format_output(payload, text)))
    elif _is_antigravity(payload):
        print("{}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
