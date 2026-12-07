"""Which memories injected into a Claude Code session the agent then acted on, read from its transcript.

A fact counts as used only on precise evidence after it was injected: the agent writes its #id, or a tool call
forgets, verifies or supersedes it. Ids the session saved itself are left out, since citing your own new fact
says nothing about recall.
"""
import json
import re
from typing import Any, Dict, Iterable, Iterator, List, Optional, Set, Tuple

from session_context import DATA_NOTICE

INJECTED_ID = re.compile(r"(?m)^\s+#(\d+)\b")
CITED_ID = re.compile(r"#(\d+)\b")
ACTION_MARKERS = ("memory_forget", "memory_verify", "/api/v1/forget", "/api/v1/verify")
ACTION_ID = re.compile(r"""\b(?:id|memory_id)["']?\s*[:=]\s*(\d+)""")
SUPERSEDES_ID = re.compile(r"""supersedes["']?\s*[:=]\s*(\d+)""")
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
    """Ids a tool call forgets, verifies or supersedes."""
    text = json.dumps(part.get("input") or {})
    ids = _ints(SUPERSEDES_ID.findall(text))
    if any(marker in part.get("name", "") + text for marker in ACTION_MARKERS):
        ids |= _ints(ACTION_ID.findall(text))
    return ids


def _block_channel(line: str) -> Optional[str]:
    stripped = line.lstrip()
    if stripped.startswith("memory-core recall for this prompt ("):
        return "prompt_recall"
    if stripped.startswith("memory-core resume context ("):
        return "resume"
    if stripped.startswith("memory-core ("):
        return "session_start"
    return None


def _injected_exposures(entry: dict) -> List[Tuple[int, str, int]]:
    if entry.get("type") != "attachment":
        return []
    found: List[Tuple[int, str, int]] = []
    for s in _strings(entry.get("attachment")):
        if DATA_NOTICE not in s:
            continue
        channel = "unknown"
        rank = 0
        for line in s.splitlines():
            ch = _block_channel(line)
            if ch is not None:
                channel = ch
                rank = 0
                continue
            m = INJECTED_ID.match(line)
            if m:
                rank += 1
                found.append((int(m.group(1)), channel, rank))
    return found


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


def used_with_exposures(lines: Iterable[str]) -> Tuple[List[int], List[int], List[Dict[str, Any]]]:
    """(used, injected, exposures) for one transcript; exposures carry first-seen channel and 1-based rank."""
    injected: Set[int] = set()
    exposures_by_id: Dict[int, Dict[str, Any]] = {}
    used: Set[int] = set()
    own: Set[int] = set()
    for line in lines:
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if not isinstance(entry, dict):
            continue
        for mid, channel, rank in _injected_exposures(entry):
            injected.add(mid)
            exposures_by_id.setdefault(mid, {"id": mid, "channel": channel, "rank": rank})
        used |= _assistant_refs(entry) & injected
        if entry.get("type") == "user":
            own |= {i for m in SAVED_IDS.findall(line) for i in _ints(re.findall(r"\d+", m))}
    kept = sorted(injected - own)
    return sorted(used - own), kept, [exposures_by_id[mid] for mid in kept]


def used_ids(lines: Iterable[str]) -> Tuple[List[int], List[int]]:
    """(used, injected) memory ids for one transcript, each sorted."""
    used, injected, _ = used_with_exposures(lines)
    return used, injected
