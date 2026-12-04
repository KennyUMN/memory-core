#!/usr/bin/env python3
"""UserPromptSubmit hook (Claude Code): inject the few memories that clearly match this prompt.

Runs one memory-core recall per prompt in the repo scope (global facts included) and injects at most
MAX_FACTS facts whose cross-encoder rerank_score clears MIN_RERANK_SCORE. Cosine similarity alone
cannot tell a relevant fact from noise (unrelated facts reach 0.44), so it gates only when the
reranker is off. Facts already injected earlier in the session are not repeated. Short prompts,
slash commands, and harness payloads such as <task-notification> are skipped. Requests carry X-Memory-Source: hook so the server can keep these
automatic recalls out of the weak-query gap list.

Stdlib only. It never fails the prompt: every error ends in a quiet exit 0.
"""
import json
import os
import re
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set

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

Recall = Callable[[str, str, dict], Dict[str, Any]]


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


def run(stdin_text: str, env: dict, call: Optional[Recall] = None) -> str:
    """The context to inject for this prompt, or "" when no stored fact clearly matches."""
    call = call if call is not None else recall
    url, token = env.get("MEMORY_CORE_URL"), env.get("MEMORY_CORE_TOKEN")
    payload = json.loads(stdin_text or "{}")
    prompt, cwd = str(payload.get("prompt") or ""), payload.get("cwd")
    if not (url and token and cwd and worth_recalling(prompt)):
        return ""
    scope = project_scope(str(cwd))
    if not scope:
        return ""
    reply = call(url, token, {"query": prompt.strip()[:MAX_QUERY_CHARS], "scope": scope, "k": RECALL_K})
    session_id = payload.get("session_id")
    seen = load_seen(session_id)
    facts = pick(reply.get("results") or [], seen)
    if facts:
        save_seen(session_id, seen | {f["id"] for f in facts})
    return render(reply.get("scope") or scope, facts)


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
