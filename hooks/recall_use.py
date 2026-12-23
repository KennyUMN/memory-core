"""Which memories injected into a session the agent then acted on, read from its transcript.

A fact counts as used only on precise evidence after it was injected: the agent writes its #id, or a tool call
opens its full text (memory_get), forgets, verifies or supersedes it. Ids the session saved itself are left out,
since citing your own new fact says nothing about recall. Reads Claude Code transcripts, and Antigravity ones
through from_antigravity.
"""
import json
import re
from typing import Any, Dict, Iterable, Iterator, List, Optional, Set, Tuple

from session_context import DATA_NOTICE

INJECTED_ID = re.compile(r"(?m)^(?:\s+|-\s+Standing brief\s+)#(\d+)\b")
STANDING_HEADER = re.compile(r"^- Standing brief\b")
BRACKET_CITES = re.compile(r"\[([^\]]*#\d+[^\]]*)\]")
CITED_ID = re.compile(r"#(\d+)\b")
ACTION_MARKERS = ("memory_forget", "memory_verify", "/api/v1/forget", "/api/v1/verify")
ACTION_ID = re.compile(r"""\b(?:id|memory_id)["']?\s*[:=]\s*(\d+)""")
SUPERSEDES_ID = re.compile(r"""supersedes["']?\s*[:=]\s*(\d+)""")
OPENED_IDS = re.compile(r"\bids\W{1,8}?\[([\d,\s]+)\]")
# Sent with each report, so the server can tell reports that count memory_get (2) from older ones (1).
SIGNAL_VERSION = 2
TIMESTAMP = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|[+-]\d\d:\d\d)")
SAVED_IDS = re.compile(r"""saved_ids\\*["']?\s*:\s*\[([\d,\s]*)\]""")


def _strings(node: Any) -> Iterator[str]:
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for v in node.values():
            yield from _strings(v)
    elif isinstance(node, list):
        for v in node:
            yield from _strings(v)


def _ints(matches: Iterable[str]) -> Set[int]:
    return {int(m) for m in matches}


def _acted_on(part: dict) -> Set[int]:
    """Ids a tool call opens in full, forgets, verifies or supersedes."""
    text = json.dumps(part.get("input") or {})
    ids = _ints(SUPERSEDES_ID.findall(text))
    if "memory_get" in part.get("name", "") + text:
        ids |= {i for m in OPENED_IDS.findall(text) for i in _ints(re.findall(r"\d+", m))}
    if any(marker in part.get("name", "") + text for marker in ACTION_MARKERS):
        ids |= _ints(ACTION_ID.findall(text))
    return ids


def _block_channel(line: str) -> Optional[str]:
    stripped = line.lstrip()
    if stripped.startswith("memory-core recall for this prompt ("):
        return "prompt_recall"
    if stripped.startswith("memory-core notes for "):
        return "file_recall"
    if stripped.startswith("memory-core resume context ("):
        return "resume"
    if stripped.startswith("memory-core ("):
        return "session_start"
    return None


def _injected_exposures_and_citations(entry: dict) -> Tuple[List[Tuple[int, str, int]], Dict[int, int]]:
    if entry.get("type") != "attachment":
        return [], {}
    found: List[Tuple[int, str, int]] = []
    citations: Dict[int, int] = {}
    for s in _strings(entry.get("attachment")):
        if DATA_NOTICE not in s:
            continue
        channel = "unknown"
        rank = 0
        in_standing = False
        standing_id: Optional[int] = None
        for line in s.splitlines():
            ch = _block_channel(line)
            if ch is not None:
                channel = ch
                rank = 0
                in_standing = False
                standing_id = None
                continue
            if STANDING_HEADER.match(line):
                in_standing = True
                standing_id = None
            elif line.startswith("- "):
                in_standing = False
                standing_id = None
            m = INJECTED_ID.match(line)
            if m:
                mid = int(m.group(1))
                rank += 1
                found.append((mid, channel, rank))
                if in_standing:
                    standing_id = mid
            if in_standing and standing_id is not None:
                for block in BRACKET_CITES.findall(line):
                    for cid in _ints(CITED_ID.findall(block)):
                        if cid != standing_id:
                            citations.setdefault(cid, standing_id)
    return found, citations


def _injected_exposures(entry: dict) -> List[Tuple[int, str, int]]:
    return _injected_exposures_and_citations(entry)[0]


def _assistant_refs(entry: dict) -> Set[int]:
    if entry.get("type") != "assistant":
        return set()
    refs: Set[int] = set()
    for part in (entry.get("message") or {}).get("content") or []:
        if not isinstance(part, dict):
            continue
        if part.get("type") == "text":
            refs |= _ints(CITED_ID.findall(part.get("text", "")))
        elif part.get("type") == "tool_use":
            refs |= _acted_on(part)
    return refs


def _decoded(value: Any) -> Any:
    """An Antigravity tool argument, which its transcript stores as a JSON string."""
    try:
        return json.loads(value) if isinstance(value, str) else value
    except ValueError:
        return value


def from_antigravity(entry: dict) -> dict:
    """The Claude Code shape of one Antigravity transcript entry; any other entry comes back unchanged."""
    kind, content = entry.get("type"), entry.get("content") or ""
    if kind == "SYSTEM_MESSAGE" and entry.get("source") == "SYSTEM_SDK":
        return {"type": "attachment", "attachment": {"content": [content]}, "timestamp": entry.get("created_at")}
    if kind == "PLANNER_RESPONSE":
        parts: List[dict] = [{"type": "text", "text": content}]
        for call in entry.get("tool_calls") or []:
            args = {k: _decoded(v) for k, v in (call.get("args") or {}).items()}
            parts.append({"type": "tool_use", "name": str(args.get("ToolName") or call.get("name") or ""),
                          "input": args.get("Arguments", args)})
        return {"type": "assistant", "message": {"content": parts}}
    if kind == "GENERIC":
        return {**entry, "type": "user"}
    return entry


def _exposure(mid: int, channel: str, rank: int, timestamp: Any) -> Dict[str, Any]:
    """One exposure; the time is left out when malformed, because the server would reject the whole report."""
    timed = isinstance(timestamp, str) and TIMESTAMP.fullmatch(timestamp)
    return {"id": mid, "channel": channel, "rank": rank, **({"at": timestamp} if timed else {})}


def used_with_exposures(lines: Iterable[str]) -> Tuple[List[int], List[int], List[Dict[str, Any]]]:
    """(used, injected, exposures) for one transcript; exposures carry first-seen channel, 1-based rank and time."""
    injected: Set[int] = set()
    exposures_by_id: Dict[int, Dict[str, Any]] = {}
    standing_citations: Dict[int, int] = {}
    used: Set[int] = set()
    own: Set[int] = set()
    for line in lines:
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if not isinstance(entry, dict):
            continue
        entry = from_antigravity(entry)
        exposures, citations = _injected_exposures_and_citations(entry)
        for mid, channel, rank in exposures:
            injected.add(mid)
            exposures_by_id.setdefault(mid, _exposure(mid, channel, rank, entry.get("timestamp")))
        for cid, parent in citations.items():
            standing_citations.setdefault(cid, parent)
        refs = _assistant_refs(entry)
        used |= refs & injected
        for ref in refs - injected - own:
            parent = standing_citations.get(ref)
            if parent is not None and parent in injected:
                used.add(parent)
        if entry.get("type") == "user":
            own |= {i for m in SAVED_IDS.findall(line) for i in _ints(re.findall(r"\d+", m))}
    kept = sorted(injected - own)
    return sorted(used - own), kept, [exposures_by_id[mid] for mid in kept]


def used_ids(lines: Iterable[str]) -> Tuple[List[int], List[int]]:
    """(used, injected) memory ids for one transcript, each sorted."""
    used, injected, _ = used_with_exposures(lines)
    return used, injected
