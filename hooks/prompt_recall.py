#!/usr/bin/env python3
"""UserPromptSubmit (Claude Code) & PreInvocation (Antigravity) hook: inject matching memories.

Runs one memory-core recall per user prompt in the repo scope (include_global=False) and injects at most
MAX_FACTS facts whose cross-encoder rerank_score clears MIN_RERANK_SCORE. Cosine similarity alone
cannot tell a relevant fact from noise (unrelated facts reach 0.44), so it gates only when the
reranker is off. Facts unchecked for 30+ days must clear a higher bar (STALE gates) and are badged
[unchecked Nd] when injected, so a stale fact reads as a lead to re-check, not settled truth. A fact
whose file anchor no longer holds in this checkout gets the same higher bar and an [anchor moved: path] badge.
Facts already injected earlier in the session are not repeated, and Antigravity's
repeated PreInvocation calls for the same user message are skipped after the first invocation.
Short prompts, slash commands, harness payloads, bare URLs, plugin-read instructions, and short
confirmations are skipped.
Requests carry X-Memory-Source: hook so the server can keep these automatic recalls out of the
weak-query gap list.

A resume prompt ("lanjut", "continue", "where did we leave off") is too short for a recall to match
anything, so it gets the repo's open handoffs and newest memories instead.

Stdlib only. It never fails the prompt: every error ends in a quiet exit 0.
"""
import hashlib
import json
import os
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import git_baton  # noqa: E402
import seen_ids  # noqa: E402
from session_context import (  # noqa: E402
    CLIP_HINT,
    DATA_NOTICE,
    _clip,
    _extract_cwd,
    _anchors_of,
    _is_antigravity,
    anchored_tag,
    any_clipped,
    project_scope,
    stale_tag,
    unchecked_days,
)

REQUEST_TIMEOUT = 3.0
RECALL_K = 3
MAX_FACTS = 3
MIN_PROMPT_CHARS = 20
MAX_QUERY_CHARS = 1000
MIN_RERANK_SCORE = 0.5
MIN_SIMILARITY = 0.5
STALE_MIN_RERANK_SCORE = 0.75
STALE_MIN_SIMILARITY = 0.65
SOURCE_HEADER = "X-Memory-Source"
SOURCE_VALUE = "hook"
RESUME_RE = re.compile(
    r"(lanjut(kan)?|terus(in|kan)?|gas|continue|resume|keep going|carry on|go on"
    r"|where (were we|did we leave off)|what was i doing)( \w+){0,3}[\s.!?]*", re.IGNORECASE)
URL_ONLY_RE = re.compile(r"^(?:https?://\S+\s*)+$", re.IGNORECASE)
HARNESS_READ_RE = re.compile(
    r"^Read\s+(?:/|~/)[^\s]*(?:/\.(?:claude|gemini|agents)/|/SKILL\.md\b)", re.IGNORECASE)
MAX_APPROVAL_CHARS = 100
_APPROVAL_OPEN = r"(?:ok(?:ay|e)?|yes|yep|yeah|sure|siap|sip|mantap|lgtm|sounds good|go ahead|do it)"
_APPROVAL_VERB = (
    r"(?:implement|build|run|do|execute|start|proceed|apply|ship|fix|merge|push"
    r"|jalankan|kerjakan|bangun|buat|lanjutkan|eksekusi|gas)"
)
_APPROVAL_FILL = (
    r"(?:the|it|this|that|them|both|all|of|semua(?:nya)?|ini|itu|next[- ]level ideas(?:-?nya)?"
    r"|ideas(?:-?nya)?|option\s*\d+|#\d+(?:\s*(?:\+|and|dan|&|,)\s*#?\d+)*|\d+(?:\s*(?:\+|and|dan|&|,)\s*\d+)*"
    r"|terlebih dahulu|dulu|first|aja|ya|dong|please|pls|tolong|coba|langsung|just|now|together|bareng)"
)
APPROVAL_RE = re.compile(
    rf"^{_APPROVAL_OPEN}(?:[\s,!.]+(?:and|dan|please|pls|tolong|coba|langsung|just))*"
    rf"(?:[\s,!.]+{_APPROVAL_VERB}(?:\s+{_APPROVAL_FILL})*)?[\s.!?]*$",
    re.IGNORECASE,
)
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
    if len(text) < MIN_PROMPT_CHARS or text.startswith(("/", "<")):
        return False
    if URL_ONLY_RE.fullmatch(text) or HARNESS_READ_RE.match(text):
        return False
    if len(text) <= MAX_APPROVAL_CHARS and APPROVAL_RE.fullmatch(text):
        return False
    return True


def tag_moved_anchors(facts: Iterable[Dict[str, Any]], scope: str, cwd: str) -> List[Dict[str, Any]]:
    """The facts, with anchor_tag set on each one whose file anchor no longer holds in this checkout.

    Relative anchors are paths in the fact's own repo, so another scope's fact is checked only when
    all its anchors are absolute."""
    facts = list(facts)
    if not any(_anchors_of(f) for f in facts):
        return facts
    root = git_baton._git(cwd, "rev-parse", "--show-toplevel") or cwd

    def tag(fact: Dict[str, Any]) -> str:
        here = fact.get("scope") == scope or all(Path(a["path"]).is_absolute() for a in _anchors_of(fact))
        return anchored_tag(fact, root) if here else ""

    return [{**f, "anchor_tag": tag(f)} for f in facts]


def is_confident(result: Dict[str, Any]) -> bool:
    """A fact unchecked 30+ days, or whose anchor moved, must clear a higher bar: it is a lead to re-check."""
    days = unchecked_days(result)
    stale = (days is not None and days >= 30) or bool(result.get("anchor_tag"))
    if result.get("rerank_score") is not None:
        return result["rerank_score"] >= (STALE_MIN_RERANK_SCORE if stale else MIN_RERANK_SCORE)
    return (result.get("similarity") or 0) >= (STALE_MIN_SIMILARITY if stale else MIN_SIMILARITY)


def pick(results: Iterable[Dict[str, Any]], seen: Set[int], scope: Optional[str] = None) -> List[Dict[str, Any]]:
    """Confident in-scope results not yet injected this session, best first, at most MAX_FACTS."""
    def in_scope(r: Dict[str, Any]) -> bool:
        if not scope or scope == "global":
            return True
        return r.get("scope") != "global"

    return [r for r in results if in_scope(r) and is_confident(r) and r["id"] not in seen][:MAX_FACTS]


def render(scope: str, facts: List[Dict[str, Any]]) -> str:
    if not facts:
        return ""
    lines = [f"memory-core recall for this prompt ({scope}):", f"  {DATA_NOTICE}"]
    if any_clipped(facts):
        lines.append(f"  {CLIP_HINT}")
    lines += [f"  #{f['id']} [{f['scope']}]{stale_tag(f)}{f.get('anchor_tag', '')} {_clip(f['content'])}" for f in facts]
    return "\n".join(lines)


def resume_items(url: str, token: str, scope: str, get: Fetch,
                 seen: Set[int]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Open handoffs and the newest other memories in scope, both newest first, minus snoozed, muted or already shown ones."""
    def items(**query: Any) -> List[Dict[str, Any]]:
        page = get(url, token, "/api/v1/browse?" + urllib.parse.urlencode({"scope": scope, **query}))
        return [m for m in page.get("items") or [] if m["id"] not in seen and not (m.get("snoozed_until") or m.get("muted"))]

    handoffs = items(kind="handoff", limit=2 * RESUME_HANDOFFS)[:RESUME_HANDOFFS]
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
            lines += [f"  #{m['id']} [{m.get('kind', 'fact')}]{stale_tag(m)}{m.get('anchor_tag', '')} {_clip(m['content'])}" for m in group]
    return "\n".join(lines)


def _prompt_seen_on_pre_invocation(session_id: Any, prompt: str) -> bool:
    """True when this Antigravity PreInvocation already ran for the same lastUserInput."""
    base = seen_ids._path(session_id)
    if not base:
        return False
    marker = base.with_suffix(".prompt")
    digest = hashlib.sha256(prompt.strip().encode("utf-8", errors="replace")).hexdigest()
    try:
        return marker.exists() and marker.read_text(encoding="utf-8") == digest
    except OSError:
        return False


def _mark_prompt_seen(session_id: Any, prompt: str) -> None:
    """Remember this PreInvocation prompt; called only after a run completes, so a transient
    recall failure still gets its retry instead of being marked seen and skipped."""
    base = seen_ids._path(session_id)
    if not base:
        return
    marker = base.with_suffix(".prompt")
    digest = hashlib.sha256(prompt.strip().encode("utf-8", errors="replace")).hexdigest()
    try:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(digest, encoding="utf-8")
    except OSError:
        pass


def format_output(payload: Dict[str, Any], text: str) -> Dict[str, Any]:
    """Emit Antigravity injectSteps or Claude Code hookSpecificOutput based on stdin shape."""
    if _is_antigravity(payload):
        return {"injectSteps": [{"systemMessage": {"systemMessage": text}}]}
    return {"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": text}}


def run(stdin_text: str, env: dict, call: Optional[Recall] = None, get: Optional[Fetch] = None) -> str:
    """The context to inject for this prompt, or "" when nothing stored clearly fits it.

    A resume prompt long enough to search ("where did we leave off on the deploy") gets both the
    resume block and the facts its words recall."""
    url, token = env.get("MEMORY_CORE_URL"), env.get("MEMORY_CORE_TOKEN")
    payload = json.loads(stdin_text or "{}")
    prompt = str(payload.get("prompt") or payload.get("lastUserInput") or "")
    cwd = _extract_cwd(payload)
    if not (url and token and cwd):
        return ""
    session_id = payload.get("session_id") or payload.get("conversationId")
    pre_invocation = payload.get("hookEventName") == "PreInvocation"
    if pre_invocation and _prompt_seen_on_pre_invocation(session_id, prompt):
        return ""
    resume, searchable = is_resume(prompt), worth_recalling(prompt)
    if not (resume or searchable):
        if pre_invocation:
            _mark_prompt_seen(session_id, prompt)
        return ""
    scope = project_scope(str(cwd))
    if not scope:
        if pre_invocation:
            _mark_prompt_seen(session_id, prompt)
        return ""
    seen = seen_ids.load(session_id)
    blocks, shown = [], []
    if resume:
        handoffs, recent = resume_items(url, token, scope, get if get is not None else fetch, seen)
        recent = tag_moved_anchors(recent, scope, str(cwd))
        shown += handoffs + recent
        blocks.append(render_resume(scope, handoffs, recent))
    if searchable:
        reply = (call if call is not None else recall)(
            url, token, {"query": prompt.strip()[:MAX_QUERY_CHARS], "scope": scope, "k": RECALL_K,
                         "include_global": False})
        scope = reply.get("scope") or scope
        facts = pick(tag_moved_anchors(reply.get("results") or [], scope, str(cwd)),
                     seen | {m["id"] for m in shown}, scope=scope)
        shown += facts
        blocks.append(render(scope, facts))
    seen_ids.add(session_id, (m["id"] for m in shown))
    if pre_invocation:
        _mark_prompt_seen(session_id, prompt)
    return "\n".join(b for b in blocks if b)


def main() -> int:
    payload: Dict[str, Any] = {}
    try:
        raw = sys.stdin.read()
        payload = json.loads(raw or "{}")
        text = run(raw, dict(os.environ))
    except Exception as exc:  # a memory hint is best effort and must never block the prompt
        print(f"memory-core prompt recall skipped: {exc!r}", file=sys.stderr)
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