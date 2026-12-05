#!/usr/bin/env python3
"""UserPromptSubmit hook (Claude Code): inject the few memories that clearly match this prompt.

Runs one memory-core recall per prompt in the repo scope (global facts included) and injects at most
MAX_FACTS facts whose cross-encoder rerank_score clears MIN_RERANK_SCORE. Cosine similarity alone
cannot tell a relevant fact from noise (unrelated facts reach 0.44), so it gates only when the
reranker is off. Facts already injected earlier in the session are not repeated. Short prompts,
slash commands, and harness payloads such as <task-notification> are skipped. Requests carry X-Memory-Source: hook so the server can keep these
automatic recalls out of the weak-query gap list.

A resume prompt ("lanjut", "continue", "where did we leave off") is too short for a recall to match
anything, so it gets the repo's open handoffs and newest memories instead.

Stdlib only. It never fails the prompt: every error ends in a quiet exit 0.
"""
import json
import os
import re
import sys
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from session_context import CLIP_HINT, DATA_NOTICE, _clip, any_clipped, project_scope  # noqa: E402

REQUEST_TIMEOUT = 3.0
RECALL_K = 3
MAX_FACTS = 3
MIN_PROMPT_CHARS = 20
MAX_QUERY_CHARS = 1000
MIN_RERANK_SCORE = 0.5
MIN_SIMILARITY = 0.5
SOURCE_HEADER = "X-Memory-Source"
SOURCE_VALUE = "hook"
SEEN_DIR = Path(tempfile.gettempdir()) / "memory-core-prompt-recall"
SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
RESUME_RE = re.compile(
    r"(lanjut(kan)?|terus(in|kan)?|gas|continue|resume|keep going|carry on|go on"
    r"|where (were we|did we leave off)|what was i doing)( \w+){0,3}[\s.!?]*", re.IGNORECASE)
RESUME_HANDOFFS = 5
RESUME_RECENT = 5

Recall = Callable[[str, str, dict], Dict[str, Any]]
Fetch = Callable[[str, str, str], Dict[str, Any]]


def recall(url: str, token: str, body: dict) -> Dict[str, Any]:
    """POST a recall request labeled as hook traffic and return the decoded JSON reply."""
    req = urllib.request.Request(
        url.rstrip("/") + "/api/v1/recall",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json",
                 SOURCE_HEADER: SOURCE_VALUE},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
        return json.loads(resp.read())


def fetch(url: str, token: str, path: str) -> Dict[str, Any]:
    """GET a REST path labeled as hook traffic and return the decoded JSON reply."""
    req = urllib.request.Request(url.rstrip("/") + path,
                                 headers={"Authorization": f"Bearer {token}", SOURCE_HEADER: SOURCE_VALUE})
    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
        return json.loads(resp.read())


def is_resume(prompt: str) -> bool:
    return RESUME_RE.fullmatch(prompt.strip()) is not None


def worth_recalling(prompt: str) -> bool:
    text = prompt.strip()
    # Prompts opening with a tag are harness payloads (<task-notification>, <command-message>), not user words.
    return len(text) >= MIN_PROMPT_CHARS and not text.startswith(("/", "<"))


def is_confident(result: Dict[str, Any]) -> bool:
    if result.get("rerank_score") is not None:
        return result["rerank_score"] >= MIN_RERANK_SCORE
    return (result.get("similarity") or 0) >= MIN_SIMILARITY


def pick(results: Iterable[Dict[str, Any]], seen: Set[int]) -> List[Dict[str, Any]]:
    """Confident results not yet injected this session, best first, at most MAX_FACTS."""
    return [r for r in results if is_confident(r) and r["id"] not in seen][:MAX_FACTS]


def render(scope: str, facts: List[Dict[str, Any]]) -> str:
    if not facts:
        return ""
    lines = [f"memory-core recall for this prompt ({scope}):", f"  {DATA_NOTICE}"]
    if any_clipped(facts):
        lines.append(f"  {CLIP_HINT}")
    lines += [f"  #{f['id']} [{f['scope']}] {_clip(f['content'])}" for f in facts]
    return "\n".join(lines)


def _seen_path(session_id: Any) -> Optional[Path]:
    sid = str(session_id or "")
    return SEEN_DIR / f"{sid}.json" if SESSION_ID_RE.match(sid) else None


def load_seen(session_id: Any) -> Set[int]:
    path = _seen_path(session_id)
    if not path or not path.exists():
        return set()
    try:
        return {int(i) for i in json.loads(path.read_text())}
    except (OSError, ValueError, TypeError):
        return set()


def save_seen(session_id: Any, ids: Set[int]) -> None:
    path = _seen_path(session_id)
    if not path:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sorted(ids)))


def resume_items(url: str, token: str, scope: str, get: Fetch,
                 seen: Set[int]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Open handoffs and the newest other memories in scope, both newest first, minus ones already shown."""
    def items(**query: Any) -> List[Dict[str, Any]]:
        page = get(url, token, "/api/v1/browse?" + urllib.parse.urlencode({"scope": scope, **query}))
        return [m for m in page.get("items") or [] if m["id"] not in seen]

    handoffs = items(kind="handoff", limit=RESUME_HANDOFFS)
    recent = [m for m in items(limit=RESUME_RECENT + RESUME_HANDOFFS) if m.get("kind") != "handoff"]
    return handoffs, recent[:RESUME_RECENT]


def render_resume(scope: str, handoffs: List[Dict[str, Any]], recent: List[Dict[str, Any]]) -> str:
    if not (handoffs or recent):
        return ""
    lines = [f"memory-core resume context ({scope}):", f"  {DATA_NOTICE}"]
    if any_clipped(handoffs + recent):
        lines.append(f"  {CLIP_HINT}")
    for title, group in (("Open handoffs (retire with memory_forget(id, reason) once done):", handoffs),
                         ("Newest memories in this repo:", recent)):
        if group:
            lines.append(f"  {title}")
            lines += [f"  #{m['id']} [{m.get('kind', 'fact')}] {_clip(m['content'])}" for m in group]
    return "\n".join(lines)


def run(stdin_text: str, env: dict, call: Optional[Recall] = None, get: Optional[Fetch] = None) -> str:
    """The context to inject for this prompt, or "" when nothing stored clearly fits it."""
    url, token = env.get("MEMORY_CORE_URL"), env.get("MEMORY_CORE_TOKEN")
    payload = json.loads(stdin_text or "{}")
    prompt, cwd = str(payload.get("prompt") or ""), payload.get("cwd")
    resume = is_resume(prompt)
    if not (url and token and cwd and (resume or worth_recalling(prompt))):
        return ""
    scope = project_scope(str(cwd))
    if not scope:
        return ""
    session_id = payload.get("session_id")
    seen = load_seen(session_id)
    if resume:
        handoffs, recent = resume_items(url, token, scope, get if get is not None else fetch, seen)
        shown, text = handoffs + recent, render_resume(scope, handoffs, recent)
    else:
        reply = (call if call is not None else recall)(
            url, token, {"query": prompt.strip()[:MAX_QUERY_CHARS], "scope": scope, "k": RECALL_K})
        shown = pick(reply.get("results") or [], seen)
        text = render(reply.get("scope") or scope, shown)
    if shown:
        save_seen(session_id, seen | {m["id"] for m in shown})
    return text


def main() -> int:
    try:
        text = run(sys.stdin.read(), dict(os.environ))
    except Exception as exc:  # a memory hint is best effort and must never block the prompt
        print(f"memory-core prompt recall skipped: {exc!r}", file=sys.stderr)
        return 0
    if text:
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "UserPromptSubmit",
                                                 "additionalContext": text}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
