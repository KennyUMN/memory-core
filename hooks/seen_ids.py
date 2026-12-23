"""Per-session record of the memory ids already injected into a session's context.

The SessionStart brief (session_context.py) and prompt recall (prompt_recall.py) share it, so one
fact reaches a session once. Unsafe session ids disable the record instead of naming a path. Stdlib only.
"""
import json
import re
import tempfile
from pathlib import Path
from typing import Any, Iterable, Optional, Set

SEEN_DIR = Path(tempfile.gettempdir()) / "memory-core-prompt-recall"
SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
# Injected lines start with indentation and "#<id>", or the legacy "- Standing brief #<id>" form.
INJECTED_ID = re.compile(r"(?m)^(?:\s+|-\s+Standing brief\s+)#(\d+)\b")


def _path(session_id: Any) -> Optional[Path]:
    sid = str(session_id or "")
    return SEEN_DIR / f"{sid}.json" if SESSION_ID_RE.match(sid) else None


def load(session_id: Any) -> Set[int]:
    path = _path(session_id)
    if not path or not path.exists():
        return set()
    try:
        return {int(i) for i in json.loads(path.read_text())}
    except (OSError, ValueError, TypeError):
        return set()


def add(session_id: Any, ids: Iterable[int]) -> None:
    """Record ids as injected in this session, keeping the ones recorded before."""
    path = _path(session_id)
    new = set(ids)
    if not path or not new:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sorted(load(session_id) | new)))


def reset(session_id: Any) -> None:
    """Forget what this session was shown, as after a compaction drops it from context."""
    path = _path(session_id)
    if path:
        path.unlink(missing_ok=True)
        path.with_suffix(".files").unlink(missing_ok=True)


def ids_in(text: str) -> Set[int]:
    """The memory ids an injected context block shows."""
    return {int(m) for m in INJECTED_ID.findall(text)}
