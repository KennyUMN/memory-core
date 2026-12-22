"""Handoff review: what to do about open handoffs nobody closes.

Triage stores a suggested closes_when here and the dashboard lists it. A suggestion changes nothing until
someone accepts it, because a wrong condition would silently retire open work. A snoozed handoff stays out of
startup briefs until its date, and one that sessions keep ignoring sinks below the others.
Suggestions, acceptances, and snoozes are rows in the events table.
"""
import json
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from database import GIT_BATON_TAG, HANDOFF_KIND, MAX_OPEN_HANDOFFS

SUGGESTED, ACCEPTED, SNOOZED = "closes_when_suggested", "closes_when_accepted", "handoff_snoozed"
# Shown in this many sessions without any of them acting on it.
IGNORED_AFTER = 5
# Mirrors STALE_HANDOFF_DAYS in hooks/session_context.py and dashboard.html.
REVIEW_AGE_DAYS = 14
# A handoff back from a snooze keeps its normal place this long, or its old count would sink it at once.
SNOOZE_GRACE_DAYS = 7


def _is_baton(handoff: Dict[str, Any]) -> bool:
    return GIT_BATON_TAG in handoff["tags"]


def is_ignored(handoff: Dict[str, Any], acted: Dict[int, Dict[str, int]], snoozes: Dict[int, str],
               now: datetime) -> bool:
    """Whether sessions keep seeing this handoff without acting on it. Git batons retire themselves, so never."""
    counts = acted.get(handoff["id"], {"injected": 0, "used": 0})
    if _is_baton(handoff) or counts["used"] or counts["injected"] < IGNORED_AFTER:
        return False
    return snoozes.get(handoff["id"], "") <= (now - timedelta(days=SNOOZE_GRACE_DAYS)).isoformat()


class HandoffReview:
    """Mixin for LoggedDatabase, which supplies _log, _get_conn, and acted_map."""

    def open_handoffs(self, scope: Optional[str] = None,
                      limit: Optional[int] = MAX_OPEN_HANDOFFS) -> List[Dict[str, Any]]:
        """Open handoffs that are not snoozed, newest first, with the ignored ones after all others."""
        now = datetime.now(timezone.utc)
        snoozes = self._snoozes()
        waiting = [h for h in super().open_handoffs(scope, None) if snoozes.get(h["id"], "") <= now.isoformat()]
        if not waiting:
            return []
        acted = self.acted_map()
        return sorted(waiting, key=lambda h: is_ignored(h, acted, snoozes, now))[:limit]

    def suggest_closes_when(self, memory_id: int, conditions: List[Dict[str, Any]], scope: Optional[str] = None) -> None:
        """Store conditions for a person to accept; the handoff itself is unchanged."""
        self._log(SUGGESTED, scope=scope, ids=[memory_id], detail={"closes_when": conditions})

    def attach_closes_when(self, memory_id: int, conditions: Any) -> Optional[Dict[str, Any]]:
        out = super().attach_closes_when(memory_id, conditions)
        if out is not None:
            self._log(ACCEPTED, scope=out["scope"], ids=[memory_id], detail={"closes_when": out["closes_when"]})
        return out

    def snooze_handoff(self, memory_id: int, days: int) -> Optional[Dict[str, Any]]:
        """Keep an open handoff out of briefs for `days` days; 0 ends a snooze now.
        Returns None if it is missing or retired; raises ValueError for anything but a manual handoff."""
        memory = self.memory_detail(memory_id)
        if memory is None or memory["valid_to"]:
            return None
        if memory["kind"] != HANDOFF_KIND or _is_baton(memory):
            raise ValueError(f"memory #{memory_id} is not a manual handoff")
        until = (datetime.now(timezone.utc) + timedelta(days=days)).isoformat()
        self._log(SNOOZED, scope=memory["scope"], ids=[memory_id], detail={"until": until})
        if self._snoozes().get(memory_id) != until:  # _log only logs a failed write, and here the event is the state
            raise RuntimeError(f"the snooze of #{memory_id} was not saved")
        return {"id": memory_id, "scope": memory["scope"], "until": until}

    def snoozed_handoffs(self) -> Dict[int, str]:
        """Handoffs snoozed right now, with the time each comes back."""
        now = datetime.now(timezone.utc).isoformat()
        return {mid: until for mid, until in self._snoozes().items() if until > now}

    def review_queue(self) -> Dict[str, List[Dict[str, Any]]]:
        """Manual handoffs that need a decision (suggested condition first, then ignored, then oldest),
        and the ones snoozed for now."""
        now = datetime.now(timezone.utc)
        old = (now - timedelta(days=REVIEW_AGE_DAYS)).isoformat()
        snoozes, suggestions, acted = self._snoozes(), self._suggestions(), self.acted_map()
        items: List[Dict[str, Any]] = []
        snoozed: List[Dict[str, Any]] = []
        for h in super().open_handoffs(None, None):
            if _is_baton(h):
                continue
            row = {k: h[k] for k in ("id", "scope", "content", "valid_from")}
            if snoozes.get(h["id"], "") > now.isoformat():
                snoozed.append({**row, "until": snoozes[h["id"]]})
                continue
            suggestion = None if h["source"].get("closes_when") else suggestions.get(h["id"])
            ignored = is_ignored(h, acted, snoozes, now)
            if suggestion or ignored or h["valid_from"] < old:
                items.append({**row, **acted.get(h["id"], {"injected": 0, "used": 0}),
                              "suggestion": suggestion, "ignored": ignored})
        items.sort(key=lambda i: (not i["suggestion"], not i["ignored"], i["valid_from"]))
        return {"items": items, "snoozed": sorted(snoozed, key=lambda s: s["until"])}

    def _latest(self, type_: str, key: str) -> Dict[int, Any]:
        """The newest value of one detail field per memory, over all events of a type."""
        with self._get_conn() as conn:
            rows = conn.execute("SELECT result_ids, detail FROM events WHERE type = ? ORDER BY id", (type_,)).fetchall()
        return {mid: json.loads(r["detail"]).get(key) for r in rows for mid in json.loads(r["result_ids"])}

    def _snoozes(self) -> Dict[int, str]:
        return self._latest(SNOOZED, "until")

    def _suggestions(self) -> Dict[int, List[Dict[str, Any]]]:
        """Suggestions nobody accepted yet. One accepted before is not offered again: if the handoff came back
        from an automatic close, that condition was wrong for it."""
        accepted = self._latest(ACCEPTED, "closes_when")
        return {mid: c for mid, c in self._latest(SUGGESTED, "closes_when").items() if mid not in accepted}
