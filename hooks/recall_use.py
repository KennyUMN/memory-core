"""Which memories injected into a Claude Code session the agent then acted on, read from its transcript.

A fact counts as used only on precise evidence after it was injected: the agent writes its #id, or a tool call
forgets, verifies or supersedes it. Ids the session saved itself are left out, since citing your own new fact
says nothing about recall.
"""
import json
import re
from typing import Any, Iterable, Iterator, List, Set, Tuple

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


def _injected(entry: dict) -> Set[int]:
    if entry.get("type") != "attachment":
        return set()
    return {i for s in _strings(entry.get("attachment")) if DATA_NOTICE in s for i in _ints(INJECTED_ID.findall(s))}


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


def used_ids(lines: Iterable[str]) -> Tuple[List[int], List[int]]:
    """(used, injected) memory ids for one transcript, each sorted."""
    injected: Set[int] = set()
    used: Set[int] = set()
    own: Set[int] = set()
    for line in lines:
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if not isinstance(entry, dict):
            continue
        injected |= _injected(entry)
        used |= _assistant_refs(entry) & injected
        if entry.get("type") == "user":
            own |= {i for m in SAVED_IDS.findall(line) for i in _ints(re.findall(r"\d+", m))}
    return sorted(used - own), sorted(injected - own)
