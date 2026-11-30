#!/usr/bin/env python3
"""Claude Code SessionEnd hook: send the session's conversation to memory-core's auto-capture inbox.

Reads the hook JSON from stdin, keeps the user and assistant text from the JSONL transcript,
and POSTs its tail to $MEMORY_CORE_URL/api/v1/propose with $MEMORY_CORE_TOKEN. The server
extracts candidate facts that wait for human review on the dashboard.

Stdlib only. It never fails the session: every error ends in a quiet exit 0.
"""
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any, Iterable, List, Optional

MAX_DIGEST_CHARS = 24000          # stays well under the server's 60000-char cap
MIN_DIGEST_CHARS = 400            # shorter sessions rarely hold anything durable
TRANSCRIPT_TAIL_BYTES = 4_000_000  # transcripts can be many MB; only the end matters
REQUEST_TIMEOUT = 8.0
GIT_TIMEOUT = 2.0
ROLES = {"user": "User", "assistant": "Assistant"}


def message_text(entry: Any) -> Optional[str]:
    """The plain user or assistant text of one transcript entry, without tools, thinking, or meta."""
    if not isinstance(entry, dict) or entry.get("type") not in ROLES:
        return None
    if entry.get("isMeta") or entry.get("isSidechain"):
        return None
    content = (entry.get("message") or {}).get("content")
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        text = "\n".join(b.get("text", "") for b in content
                         if isinstance(b, dict) and b.get("type") == "text")
    else:
        return None
    text = text.strip()
    if not text or text.startswith("<command-") or text.startswith("<local-command"):
        return None
    return f"{ROLES[entry['type']]}: {text}"


def read_tail_lines(path: Path) -> Iterable[str]:
    with path.open("rb") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(max(0, size - TRANSCRIPT_TAIL_BYTES))
        if size > TRANSCRIPT_TAIL_BYTES:
            f.readline()  # drop the partial first line
        for raw in f:
            yield raw.decode("utf-8", errors="replace")


def build_digest(path: Path, max_chars: int = MAX_DIGEST_CHARS) -> str:
    parts: List[str] = []
    for line in read_tail_lines(path):
        try:
            text = message_text(json.loads(line))
        except ValueError:
            continue
        if text:
            parts.append(text)
    return "\n\n".join(parts)[-max_chars:]


def project_scope(cwd: str) -> Optional[str]:
    """project:<main repo folder>, lowercased; worktrees resolve to the repo they belong to."""
    out = subprocess.run(
        ["git", "-C", cwd, "rev-parse", "--path-format=absolute", "--git-common-dir"],
        capture_output=True, text=True, timeout=GIT_TIMEOUT,
    )
    if out.returncode != 0 or not out.stdout.strip():
        return None
    common = Path(out.stdout.strip())
    root = common.parent if common.name == ".git" else common
    return f"project:{root.name.lower()}" if root.name else None


def post(url: str, token: str, payload: dict) -> None:
    req = urllib.request.Request(
        url.rstrip("/") + "/api/v1/propose",
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
        resp.read()


def run(stdin_text: str, env: dict) -> bool:
    """True when a digest was sent; False when there was nothing to send."""
    url, token = env.get("MEMORY_CORE_URL"), env.get("MEMORY_CORE_TOKEN")
    hook = json.loads(stdin_text or "{}")
    transcript, cwd = hook.get("transcript_path"), hook.get("cwd")
    if not (url and token and transcript and cwd):
        return False
    scope = project_scope(cwd)
    digest = build_digest(Path(transcript).expanduser())
    if not scope or len(digest) < MIN_DIGEST_CHARS:
        return False
    post(url, token, {"scope": scope, "text": digest, "session_id": hook.get("session_id")})
    return True


def main() -> int:
    try:
        run(sys.stdin.read(), dict(os.environ))
    except TimeoutError:
        # urllib raises a bare TimeoutError only after the request was sent; the server finishes
        # extraction on its own and still queues the proposals.
        print("memory-core capture sent; the server is still extracting facts and will queue them",
              file=sys.stderr)
    except Exception as exc:  # capture is best effort and must never fail the session
        print(f"memory-core capture skipped: {exc!r}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
