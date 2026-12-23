"""Usage logging and analytics for memory-core.

LoggedDatabase records every recall/remember/forget as an event. The dashboard
reads those events to show what is used, what it saves, and the history.
"""
import contextvars
import json
import logging
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from database import BULK_KINDS, MemoryDatabase, canonical_scope, recall_excluded_kinds, redact_secrets
from handoff_review import HandoffReview

log = logging.getLogger("memory-core.usage")

# Set by the auth layer so the database can attribute each call.
current_agent = contextvars.ContextVar("current_agent", default="unknown")
current_source = contextvars.ContextVar("current_source", default="direct")

CHARS_PER_TOKEN = 4
CONFIDENT_SIM = 0.40
RECALL_TYPES = ("recall", "search_docs", "context_pack")
ACTIVE_WINDOW_DAYS = 14
ACTIVE_PROJECTS_LIMIT = 5
PROJECT_PREFIX = "project:"
CHANGES_DAYS = 7
MAX_CHANGES = 200
DEGRADED_GAP = timedelta(minutes=15)
# Guarded acted-rate boost (see acted_scope_rates): inert until a scope has real evidence.
ACTED_BOOST_MIN_INJECTED = 20
ACTED_BOOST_MIN_RATE = 0.6
ACTED_BOOST = 0.004
ACTED_RATES_CACHE_SECONDS = 60
ACTED_RATES_CACHE_MAX_WINDOWS = 4

# A fact shown in this many sessions within the window, and used in none, drops out of automatic briefs.
MUTE_MIN_SESSIONS = 8
MUTE_WINDOW_DAYS = 60
# Decisions, procedures, and core facts can guide a session that never cites them, so they are never muted.
MUTABLE_KINDS = ("fact", "episode")
# Reports from this version on count memory_get as use; older ones miss it and cannot prove a fact unused.
MUTE_MIN_SIGNAL = 2

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    type TEXT NOT NULL,
    agent TEXT NOT NULL,
    source TEXT NOT NULL,
    scope TEXT,
    query TEXT,
    k INTEGER,
    result_ids TEXT NOT NULL DEFAULT '[]',
    n_results INTEGER NOT NULL DEFAULT 0,
    top_score REAL,
    served_chars INTEGER NOT NULL DEFAULT 0,
    baseline_chars INTEGER NOT NULL DEFAULT 0,
    latency_ms REAL NOT NULL DEFAULT 0,
    detail TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts);
CREATE INDEX IF NOT EXISTS idx_events_type ON events(type);
"""

RECALLED_IDS = """
    SELECT CAST(j.value AS INTEGER) AS mid, COUNT(*) AS hits, MAX(e.ts) AS last_ts
    FROM events e, json_each(e.result_ids) j
    WHERE e.type IN ('recall', 'search_docs', 'context_pack') AND e.source != 'eval'
    GROUP BY mid
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _windows(stamps: List[str]) -> List[Dict[str, Any]]:
    """Fold sorted timestamps into stretches, starting a new one after a quiet gap of DEGRADED_GAP."""
    out: List[Dict[str, Any]] = []
    for ts in stamps:
        t = datetime.fromisoformat(ts)
        if out and t - datetime.fromisoformat(out[-1]["end"]) <= DEGRADED_GAP:
            out[-1]["end"], out[-1]["recalls"] = ts, out[-1]["recalls"] + 1
        else:
            out.append({"start": ts, "end": ts, "recalls": 1})
    return out[::-1]


def _scrub(v):
    """Redact secrets in every string of a JSON-like value before it is logged."""
    if isinstance(v, str):
        return redact_secrets(v)
    if isinstance(v, dict):
        return {k: _scrub(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_scrub(x) for x in v]
    return v


def summarize_boost_rerank(
    promoted_base_rank: Dict[int, int],
    boosted_candidates: List[Dict[str, Any]],
    final_results: List[Dict[str, Any]],
    k: int,
) -> Optional[Dict[str, int]]:
    """Measure how many top-k boost promotions survived the cross-encoder vs were overwritten."""
    if not promoted_base_rank:
        return None
    top_promoted = [r["id"] for r in boosted_candidates[:k] if r["id"] in promoted_base_rank]
    if not top_promoted:
        return None
    final_pos = {r["id"]: idx for idx, r in enumerate(final_results)}
    survived = sum(1 for mid in top_promoted if mid in final_pos and final_pos[mid] < promoted_base_rank[mid])
    return {"promoted": len(top_promoted), "survived": survived, "overwritten": len(top_promoted) - survived}


class LoggedDatabase(HandoffReview, MemoryDatabase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        with self._get_conn() as conn:
            conn.executescript(SCHEMA)

    # ---- logging -------------------------------------------------------

    def _log(self, type_: str, *, scope=None, query=None, k=None, ids=(), top_score=None,
             served_chars=0, baseline_chars=0, latency_ms=0.0, detail=None) -> None:
        try:
            with self._get_conn() as conn:
                conn.execute(
                    """INSERT INTO events (ts, type, agent, source, scope, query, k, result_ids, n_results,
                       top_score, served_chars, baseline_chars, latency_ms, detail)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (_now(), type_, current_agent.get(), current_source.get(), scope, redact_secrets(query) if query else query, k,
                     json.dumps(list(ids)), len(ids), top_score, served_chars, baseline_chars,
                     round(latency_ms, 2), json.dumps(_scrub(detail or {}))),
                )
        except sqlite3.Error:
            # A logging failure must never break a memory operation.
            log.exception("failed to record %s event", type_)

    def _baseline_chars(self, scope: Optional[str], kinds: Optional[List[str]],
                        exclude_kinds=None, include_global: bool = True) -> int:
        sql, params = "SELECT COALESCE(SUM(length(content)), 0) FROM memories WHERE valid_to IS NULL", []
        if scope and scope != "all":
            if scope == "global" or not include_global:
                sql += " AND scope = ?"
                params.append(scope)
            else:
                sql += " AND scope IN ('global', ?)"
                params.append(scope)
        excluded = recall_excluded_kinds(scope, kinds, exclude_kinds)
        if kinds:
            sql += f" AND kind IN ({','.join('?' * len(kinds))})"
            params.extend(kinds)
        if excluded:
            sql += f" AND kind NOT IN ({','.join('?' * len(excluded))})"
            params.extend(excluded)
        with self._get_conn() as conn:
            return conn.execute(sql, params).fetchone()[0]

    def recall(self, query, query_embedding, scope=None, kinds=None, k=8, include_superseded=False,
               exclude_kinds=None, include_global=True):
        start = time.perf_counter()
        results = super().recall(query, query_embedding, scope=scope, kinds=kinds, k=k,
                                 include_superseded=include_superseded, exclude_kinds=exclude_kinds,
                                 include_global=include_global)
        results = self.apply_acted_boost(results)
        self.log_recall(results, query=query, query_embedding=query_embedding, k=k, scope=scope, kinds=kinds,
                        exclude_kinds=exclude_kinds, include_global=include_global,
                        latency_ms=(time.perf_counter() - start) * 1000)
        return results

    def recall_candidates(self, query, query_embedding, **filters):
        """Recall without an event, for callers that reorder the rows and log what they return.

        The acted boost still applies, so the candidate pool matches the order agents would
        have gotten without a reranker; log_recall then records the rows actually returned."""
        return self.apply_acted_boost(super().recall(query, query_embedding, **filters))

    def recall_candidates_with_promotions(self, query, query_embedding, **filters) -> Tuple[List[Dict[str, Any]], Dict[int, int]]:
        """Boosted candidate pool plus {id: pre_boost_rank} for rows promoted by apply_acted_boost."""
        return self.apply_acted_boost_with_promotions(super().recall(query, query_embedding, **filters))

    def acted_scope_rates(self, days: int = 30) -> Dict[str, float]:
        """Per-scope acted rate (acted-on / injected) from used events carrying injected_ids.

        Only newer clients send injected_ids, so rates rest on attributed injections alone.
        A scope appears only once it clears ACTED_BOOST_MIN_INJECTED, so early on the map is
        empty and ranking is unchanged — the guard the Dec 3 rejection asked for.

        Cached in-process per window for ACTED_RATES_CACHE_SECONDS, keyed on the newest used
        event: a new report invalidates that window at once, and a quiet stretch costs one
        indexed MAX() per recall. Windows hold independent entries, and the bound is enforced
        only when a window is stored — the per-recall boost path pays no sweep."""
        caches = getattr(self, "_acted_rates_caches", None)
        if caches is None:
            caches = self._acted_rates_caches = {}
        cache = caches.get(days)
        now_mono = time.monotonic()
        if cache and now_mono - cache[1] < ACTED_RATES_CACHE_SECONDS:
            # Freshness probe without the MAX() scan: any used event newer than the cached
            # snapshot means new evidence; timestamps are ISO strings, so a string compare
            # on the newest row is exact and uses idx_events_ts.
            with self._get_conn() as conn:
                newer = conn.execute(
                    "SELECT 1 FROM events WHERE type = 'used' AND ts > ? "
                    "AND json_extract(detail, '$.injected_ids') IS NOT NULL LIMIT 1",
                    (cache[0],)).fetchone() if cache[0] else None
            if not newer:
                return dict(cache[3])
        with self._get_conn() as conn:
            newest = conn.execute(
                "SELECT MAX(ts) FROM events WHERE type = 'used' "
                "AND json_extract(detail, '$.injected_ids') IS NOT NULL").fetchone()[0]
            since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
            counts: Dict[str, List[int]] = {}
            rows = conn.execute(
                """SELECT result_ids, json_extract(detail, '$.injected_ids') injected_ids FROM events
                   WHERE type = 'used' AND ts >= ? AND json_extract(detail, '$.injected_ids') IS NOT NULL""",
                (since,)).fetchall()
            labels: Dict[int, str] = {}
            for r in rows:
                injected_ids = json.loads(r["injected_ids"] or "[]")
                acted_ids = set(json.loads(r["result_ids"] or "[]"))
                mentioned = sorted(set(injected_ids))
                missing = [mid for mid in mentioned if mid not in labels]
                if missing:
                    marks = ",".join("?" * len(missing))
                    for mid, scope_name in conn.execute(
                            f"SELECT id, scope FROM memories WHERE id IN ({marks})", missing):
                        labels[mid] = scope_name or "-"
                    for mid in missing:
                        labels.setdefault(mid, "-")
                for mid in mentioned:
                    bucket = counts.setdefault(labels[mid], [0, 0])
                    bucket[1] += 1
                    if mid in acted_ids:
                        bucket[0] += 1
        rates = {scope: used / injected for scope, (used, injected) in counts.items()
                 if injected >= ACTED_BOOST_MIN_INJECTED}
        # Per window: (newest used ts, monotonic compute time, wall-clock compute time, rates, counts)
        caches[days] = (newest, time.monotonic(), datetime.now(timezone.utc).isoformat(),
                        dict(rates), dict(counts))
        # Bound here, at store time only: drop expired non-30 windows, then trim the rest by
        # least-recently stored. The 30-day entry health depends on is never a victim.
        now_mono = time.monotonic()
        for w in [w for w, e in caches.items()
                  if w != 30 and w != days and now_mono - e[1] >= ACTED_RATES_CACHE_SECONDS]:
            caches.pop(w, None)
        if len(caches) > ACTED_RATES_CACHE_MAX_WINDOWS:
            victims = sorted((w for w in caches if w != 30 and w != days), key=lambda w: caches[w][1])
            for w in victims[:len(caches) - ACTED_RATES_CACHE_MAX_WINDOWS]:
                caches.pop(w, None)
        return rates

    def acted_cache_status(self) -> Dict[str, Any]:
        """Cache liveness for /health: what the boost keys on, and which scopes are boosted.

        Reports the last computed 30-day entry without forcing a fresh scan; a cold health
        poll must stay cheap. Both nearest misses ride along for the dashboard tooltip —
        the scope closest on the injection guard and the scope closest on the rate guard —
        because the two gaps are different currencies and neither should silently win."""
        cache = getattr(self, "_acted_rates_caches", {}).get(30)
        if not cache:
            return {"boosted_scopes": [], "boosted_rates": {}, "nearest_miss": None,
                    "rates_cached_at": None, "newest_used_at": None}
        rates = cache[3]
        newest, _, computed_at, _, counts = cache if cache else (None, 0, None, {}, {})
        boosted = {s: round(rate, 3) for s, rate in rates.items() if rate >= ACTED_BOOST_MIN_RATE}
        by_injections = None
        by_rate = None
        for scope, (used, injected) in counts.items():
            if scope in boosted or injected == 0:
                continue
            if injected < ACTED_BOOST_MIN_INJECTED:
                if by_injections is None or injected > by_injections[1]:
                    by_injections = (scope, injected, f"{injected}/{ACTED_BOOST_MIN_INJECTED} injections")
            else:
                rate = used / injected
                if rate < ACTED_BOOST_MIN_RATE and (by_rate is None or rate > by_rate[1]):
                    by_rate = (scope, rate, f"{round(rate, 3)} acted rate")
        nearest = {}
        if by_injections:
            nearest["injections"] = {"scope": by_injections[0], "detail": by_injections[2]}
        if by_rate:
            nearest["rate"] = {"scope": by_rate[0], "detail": by_rate[2]}
        return {
            "boosted_scopes": sorted(boosted),
            "boosted_rates": boosted,
            "nearest_miss": nearest or None,
            "rates_cached_at": computed_at,
            "newest_used_at": newest,
        }

    def apply_acted_boost_with_promotions(self, results: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[int, int]]:
        """Apply the acted-rate boost and return (boosted_rows, {id: pre_boost_rank}) for promoted rows."""
        rates = self.acted_scope_rates()
        if not rates:
            return results, {}
        base_pos = {r["id"]: idx for idx, r in enumerate(results)}
        boosted = []
        for r in results:
            rate = rates.get(r.get("scope") or "-")
            bonus = ACTED_BOOST if rate is not None and rate >= ACTED_BOOST_MIN_RATE else 0.0
            boosted.append({**r, "rrf_score": round(r.get("rrf_score", 0.0) + bonus, 6)})
        boosted.sort(key=lambda x: x["rrf_score"], reverse=True)
        promoted = {r["id"]: base_pos[r["id"]] for idx, r in enumerate(boosted) if idx < base_pos[r["id"]]}
        return boosted, promoted

    def apply_acted_boost(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Nudge facts from scopes with a proven acted rate, then re-sort by rrf_score.

        The bonus (0.004, under the 0.005 verified bonus) only breaks near-ties between
        equally relevant facts; it never outranks a clearly better match."""
        boosted, _ = self.apply_acted_boost_with_promotions(results)
        return boosted

    def log_recall(self, results, *, query, query_embedding, k, scope=None, kinds=None, exclude_kinds=None,
                   include_global: bool = True, latency_ms=0.0,
                   boost_rerank: Optional[Dict[str, int]] = None, **_filters) -> None:
        """Record one recall with the rows the caller actually received."""
        detail: Dict[str, Any] = {}
        if query_embedding is None:
            detail["degraded"] = "bm25_only"
        if boost_rerank:
            detail["boost_rerank"] = boost_rerank
        self._log(
            "search_docs" if kinds == ["doc_chunk"] else "recall",
            scope=scope, query=query, k=k, ids=[r["id"] for r in results],
            top_score=max((r["similarity"] for r in results), default=None),
            served_chars=sum(len(r["content"]) for r in results),
            baseline_chars=self._baseline_chars(scope, kinds, exclude_kinds, include_global),
            latency_ms=latency_ms,
            detail=detail or None,
        )

    def active_projects(self, days: int = ACTIVE_WINDOW_DAYS, limit: int = ACTIVE_PROJECTS_LIMIT) -> List[str]:
        """Project names with the most memory traffic in the last `days`, busiest first.

        Old events keep the scope spelling they were logged with, so look-alikes are folded into
        their canonical scope before counting."""
        since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT scope, COUNT(*) n FROM events WHERE ts >= ? AND scope LIKE ? GROUP BY scope",
                (since, PROJECT_PREFIX + "%")).fetchall()
        counts = self.scope_counts()
        totals: Dict[str, int] = {}
        for r in rows:
            scope = canonical_scope(r["scope"], counts)
            totals[scope] = totals.get(scope, 0) + r["n"]
        ranked = sorted(totals, key=lambda s: (-totals[s], s))[:limit]
        return [s[len(PROJECT_PREFIX):] for s in ranked]

    def get_profile(self) -> Dict[str, str]:
        """The stored profile, with active_projects derived from recent traffic instead of a hand-set value."""
        profile = super().get_profile()
        active = self.active_projects()
        return {**profile, "active_projects": ", ".join(active)} if active else profile

    def log_use(self, ids: List[int], *, injected: int, session_id: str = "",
                injected_ids: Optional[List[int]] = None,
                injected_exposures: Optional[List[Dict[str, Any]]] = None, signal: int = 1) -> List[int]:
        """Record which injected memories a session acted on; ids that no longer exist are dropped.

        A report covers its whole session, so it replaces the one that session sent before.

        injected_ids attribute the injection denominator to scope and kind; injected_exposures
        carry per-id channel and 1-based rank so exposure and position bias can be separated, plus
        the time of the injection when the client knows it."""
        exposure_by_id: Dict[int, Dict[str, Any]] = {}
        for item in injected_exposures or []:
            mid = item.get("id")
            if isinstance(mid, int) and not isinstance(mid, bool) and mid not in exposure_by_id:
                exposure_by_id[mid] = {
                    "id": mid,
                    "channel": str(item.get("channel") or "unknown"),
                    "rank": max(1, int(item.get("rank") or 1)),
                    **({"at": item["at"]} if item.get("at") else {}),
                }
        all_injected = sorted(set(injected_ids or []) | set(exposure_by_id))
        known: List[int] = []
        known_injected: List[int] = []
        with self._get_conn() as conn:
            for position, batch in enumerate((ids, all_injected)):
                if not batch:
                    continue
                marks = ",".join("?" * len(batch))
                rows = [r[0] for r in conn.execute(f"SELECT id FROM memories WHERE id IN ({marks}) ORDER BY id", batch)]
                if position == 0:
                    known = rows
                else:
                    known_injected = rows
        known_exposures = [exposure_by_id[mid] for mid in known_injected if mid in exposure_by_id]
        if known or known_injected:
            detail: Dict[str, Any] = {"injected": injected, "session_id": session_id, "injected_ids": known_injected,
                                      "signal": signal}
            if known_exposures:
                detail["injected_exposures"] = known_exposures
            self._log("used", ids=known, detail=detail)
            if session_id:
                self._drop_older_reports(session_id)
        return known

    def _drop_older_reports(self, session_id: str) -> None:
        """Keep only this agent's newest used event for a session."""
        match = "type = 'used' AND agent = ? AND json_extract(detail, '$.session_id') = ?"
        params = (current_agent.get(), session_id)
        try:
            with self._get_conn() as conn:
                conn.execute(f"DELETE FROM events WHERE {match} AND id < (SELECT MAX(id) FROM events WHERE {match})",
                             params * 2)
        except sqlite3.Error:
            log.exception("failed to drop older used events")

    def muted_ids(self, now: Optional[datetime] = None) -> Set[int]:
        """Active facts that automatic briefs skip: shown in MUTE_MIN_SESSIONS+ recent sessions, used in none.

        A verify restarts the count, and old sessions leave the window, so a muted fact gets another chance."""
        since = ((now or datetime.now(timezone.utc)) - timedelta(days=MUTE_WINDOW_DAYS)).isoformat()
        shown: Dict[int, List[str]] = {}
        used: Set[int] = set()
        kinds = ",".join("?" * len(MUTABLE_KINDS))
        with self._get_conn() as conn:
            for r in conn.execute(
                    "SELECT ts, result_ids, json_extract(detail, '$.injected_ids') injected_ids FROM events "
                    "WHERE type = 'used' AND ts >= ? AND json_extract(detail, '$.signal') >= ?",
                    (since, MUTE_MIN_SIGNAL)):
                used |= set(json.loads(r["result_ids"] or "[]"))
                for mid in json.loads(r["injected_ids"] or "[]"):
                    shown.setdefault(mid, []).append(r["ts"])
            often = [mid for mid, stamps in shown.items() if len(stamps) >= MUTE_MIN_SESSIONS and mid not in used]
            if not often:
                return set()
            rows = conn.execute(
                f"SELECT id, verified_at FROM memories WHERE valid_to IS NULL AND kind IN ({kinds}) "
                "AND id IN (SELECT value FROM json_each(?))", (*MUTABLE_KINDS, json.dumps(often))).fetchall()
        return {r["id"] for r in rows
                if sum(ts > (r["verified_at"] or "") for ts in shown[r["id"]]) >= MUTE_MIN_SESSIONS}

    def log_context_pack(self, *, scope=None, k=None, ids=(), served_chars=0, latency_ms=0.0,
                         open_handoffs=0, to_verify=0) -> None:
        """Record memories delivered by a session context pack so hits reflect startup briefings."""
        self._log(
            "context_pack",
            scope=scope,
            k=k,
            ids=ids,
            served_chars=served_chars,
            latency_ms=latency_ms,
            detail={"open_handoffs": open_handoffs, "to_verify": to_verify},
        )

    def remember(self, facts, *args, **kwargs):
        start = time.perf_counter()
        res = super().remember(facts, *args, **kwargs)
        self._log(
            "remember", scope=res.get("scope", kwargs.get("scope", "global")), query=(facts[0][:200] if facts else None),
            ids=res["saved_ids"], served_chars=sum(len(f) for f in facts),
            latency_ms=(time.perf_counter() - start) * 1000,
            detail={"facts": len(facts), "near_duplicates": len(res.get("near_duplicates", [])),
                    "conflicts": len(res.get("conflict_candidates", [])),
                    "supersedes": kwargs.get("supersedes"),
                    "skipped": len(res.get("skipped", [])),
                    "pending_embeddings": len(res.get("pending_embedding_ids", []))},
        )
        return res

    def forget(self, memory_id, reason=""):
        ok = super().forget(memory_id, reason)
        self._log("forget", ids=[memory_id], detail={"reason": reason, "retired": ok})
        return ok

    def merge_scope(self, source, target):
        moved = super().merge_scope(source, target)
        self._log("merge_scope", scope=target.strip(), detail={"source": source.strip(), "moved": moved})
        return moved

    def restore(self, memory_id):
        reason = super().restore(memory_id)
        if reason is not None:
            self._log("restore", ids=[memory_id], detail={"was": reason})
        return reason

    def get_many(self, ids):
        out = super().get_many(ids)
        self._log("get", ids=[m["id"] for m in out["memories"]],
                  served_chars=sum(len(m["content"]) for m in out["memories"]),
                  detail={"missing": out["missing"]})
        return out

    def verify(self, memory_id, note: str = ""):
        ok = super().verify(memory_id, note)
        detail: Dict[str, Any] = {"verified": ok}
        if note:
            detail["note"] = note[:200]
        self._log("verify", ids=[memory_id], detail=detail)
        return ok

    def reclassify(self, memory_id: int, kind: str, note: str = "") -> Optional[Dict[str, Any]]:
        out = super().reclassify(memory_id, kind)
        if out is not None and out["changed"]:
            detail: Dict[str, Any] = {"from": out["old_kind"], "to": out["kind"]}
            if note:
                detail["note"] = note[:200]
            self._log("reclassify", scope=out["scope"], ids=[memory_id], detail=detail)
        return out

    def reclassified_to(self, kind: str) -> Set[int]:
        """Ids anyone ever changed to `kind`, e.g. a handoff someone restored after triage converted it."""
        with self._get_conn() as conn:
            rows = conn.execute("SELECT result_ids FROM events WHERE type = 'reclassify' "
                                "AND json_extract(detail, '$.to') = ?", (kind,)).fetchall()
        return {mid for r in rows for mid in json.loads(r["result_ids"] or "[]")}

    def record_triage_checked(self, memory_ids: Sequence[int], scope: Optional[str] = None) -> None:
        """Record handoffs the triage model confirmed as open tasks so nightly runs can skip them until cooldown."""
        ids = list(dict.fromkeys(memory_ids))
        if ids:
            self._log("triage_checked", scope=scope, ids=ids)

    def recently_triaged(self, days: int, now: Optional[datetime] = None) -> Set[int]:
        """Ids confirmed as open tasks by triage within the last `days` days."""
        since = ((now or datetime.now(timezone.utc)) - timedelta(days=days)).isoformat()
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT result_ids FROM events WHERE type = 'triage_checked' AND ts >= ?",
                (since,),
            ).fetchall()
        return {mid for r in rows for mid in json.loads(r["result_ids"] or "[]")}

    # ---- analytics -----------------------------------------------------

    def hit_map(self) -> Dict[int, Dict[str, Any]]:
        with self._get_conn() as conn:
            return {r["mid"]: {"hits": r["hits"], "last_recalled": r["last_ts"]}
                    for r in conn.execute(RECALLED_IDS)}

    def acted_map(self) -> Dict[int, Dict[str, int]]:
        """Per-memory injected/acted counts over all exposure-carrying used events (no window).

        Exposure events are the newer clients that send injected_ids / injected_exposures; an id's
        true denominator includes pre-exposure sessions, so rates read low for old memories."""
        out: Dict[int, Dict[str, int]] = {}
        with self._get_conn() as conn:
            rows = conn.execute(
                """SELECT result_ids,
                          json_extract(detail, '$.injected_ids') injected_ids,
                          json_extract(detail, '$.injected_exposures') injected_exposures
                   FROM events WHERE type = 'used'
                     AND (json_extract(detail, '$.injected_ids') IS NOT NULL
                          OR json_extract(detail, '$.injected_exposures') IS NOT NULL)""").fetchall()
        for r in rows:
            reacted = set(json.loads(r["result_ids"] or "[]"))
            injected = set(json.loads(r["injected_ids"] or "[]"))
            for exp in json.loads(r["injected_exposures"] or "[]"):
                if isinstance(exp, dict) and isinstance(exp.get("id"), int):
                    injected.add(exp["id"])
            for mid in injected:
                counts = out.setdefault(mid, {"injected": 0, "used": 0})
                counts["injected"] += 1
                if mid in reacted:
                    counts["used"] += 1
        return out

    def usage_stats(self, days: int = 30) -> Dict[str, Any]:
        since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        with self._get_conn() as conn:
            row = conn.execute(
                """SELECT COUNT(*) n, COALESCE(SUM(top_score >= ?), 0) confident,
                          COALESCE(SUM(served_chars), 0) served, COALESCE(SUM(baseline_chars), 0) baseline,
                          COALESCE(SUM(MAX(baseline_chars - served_chars, 0)), 0) saved,
                          COALESCE(AVG(latency_ms), 0) avg_ms,
                          COALESCE(SUM(json_extract(detail, '$.degraded') IS NOT NULL), 0) degraded
                   FROM events WHERE type IN ('recall', 'search_docs') AND ts >= ?""",
                (CONFIDENT_SIM, since)).fetchone()
            use = conn.execute(
                """SELECT COALESCE(SUM(n_results), 0) used, COALESCE(SUM(json_extract(detail, '$.injected')), 0) injected
                   FROM events WHERE type = 'used' AND ts >= ?""", (since,)).fetchone()
            # Breakdown needs injected ids, which only newer clients send; labels come from the
            # memories table, so retired facts still attribute to their original scope and kind.
            # The window floors at 30 days: the used signal is young, and a 7-day view must not
            # read empty while it matures.
            acted_days = max(days, 30)
            acted_since = (datetime.now(timezone.utc) - timedelta(days=acted_days)).isoformat()
            acted_by_scope: Dict[str, Dict[str, int]] = {}
            acted_by_kind: Dict[str, Dict[str, int]] = {}
            acted_by_channel: Dict[str, Dict[str, int]] = {}
            acted_by_rank: Dict[str, Dict[str, int]] = {}
            acted_per_memory: Dict[int, Dict[str, int]] = {}
            breakdown_labels: Dict[int, Any] = {}
            for r in conn.execute(
                    """SELECT result_ids,
                              json_extract(detail, '$.injected_ids') injected_ids,
                              json_extract(detail, '$.injected_exposures') injected_exposures
                       FROM events
                       WHERE type = 'used' AND ts >= ?
                         AND (json_extract(detail, '$.injected_ids') IS NOT NULL
                              OR json_extract(detail, '$.injected_exposures') IS NOT NULL)""",
                    (acted_since,)):
                acted_ids = set(json.loads(r["result_ids"] or "[]"))
                injected_ids = json.loads(r["injected_ids"] or "[]")
                exposures = json.loads(r["injected_exposures"] or "[]")
                exp_ids = [e["id"] for e in exposures if isinstance(e, dict) and isinstance(e.get("id"), int)]
                mentioned = sorted(set(injected_ids) | set(exp_ids) | acted_ids)
                if not mentioned:
                    continue
                missing = [mid for mid in mentioned if mid not in breakdown_labels]
                if missing:
                    marks = ",".join("?" * len(missing))
                    for label_row in conn.execute(
                            f"SELECT id, scope, kind FROM memories WHERE id IN ({marks})", missing):
                        breakdown_labels[label_row[0]] = (label_row[1], label_row[2])
                seen_here: set = set()
                for mid in injected_ids:
                    if mid in seen_here or mid not in breakdown_labels:
                        continue
                    seen_here.add(mid)
                    scope_name, kind_name = breakdown_labels[mid]
                    for groups, name in ((acted_by_scope, scope_name), (acted_by_kind, kind_name)):
                        bucket = groups.setdefault(name or "-", {"injected": 0, "used": 0})
                        bucket["injected"] += 1
                        if mid in acted_ids:
                            bucket["used"] += 1
                    per = acted_per_memory.setdefault(mid, {"injected": 0, "used": 0})
                    per["injected"] += 1
                    if mid in acted_ids:
                        per["used"] += 1
                seen_exp: set = set()
                for exp in exposures:
                    if not isinstance(exp, dict):
                        continue
                    mid = exp.get("id")
                    if not isinstance(mid, int) or isinstance(mid, bool) or mid in seen_exp or mid not in breakdown_labels:
                        continue
                    seen_exp.add(mid)
                    channel = str(exp.get("channel") or "unknown")
                    rank = int(exp.get("rank") or 0)
                    rank_label = f"rank {rank}" if 1 <= rank <= 3 else ("rank 4+" if rank >= 4 else "unknown")
                    for groups, name in ((acted_by_channel, channel), (acted_by_rank, rank_label)):
                        bucket = groups.setdefault(name, {"injected": 0, "used": 0})
                        bucket["injected"] += 1
                        if mid in acted_ids:
                            bucket["used"] += 1
            br = conn.execute(
                """SELECT COUNT(*) recalls,
                          COALESCE(SUM(json_extract(detail, '$.boost_rerank.promoted')), 0) promoted,
                          COALESCE(SUM(json_extract(detail, '$.boost_rerank.survived')), 0) survived,
                          COALESCE(SUM(json_extract(detail, '$.boost_rerank.overwritten')), 0) overwritten
                   FROM events
                   WHERE type IN ('recall', 'search_docs') AND ts >= ?
                     AND json_extract(detail, '$.boost_rerank') IS NOT NULL""",
                (acted_since,)).fetchone()
            boost_rerank = {
                "recalls": br["recalls"], "promoted": br["promoted"],
                "survived": br["survived"], "overwritten": br["overwritten"],
            }
            lat = sorted(r[0] for r in conn.execute(
                "SELECT latency_ms FROM events WHERE type IN ('recall', 'search_docs') AND ts >= ?", (since,)))
            p95 = lat[min(len(lat) - 1, int(len(lat) * 0.95))] if lat else 0

            per_day = {}
            for i in range(days - 1, -1, -1):
                day = (datetime.now(timezone.utc).date() - timedelta(days=i)).isoformat()
                per_day[day] = {"day": day, "recall": 0, "remember": 0, "forget": 0, "verify": 0}
            for r in conn.execute(
                    "SELECT substr(ts, 1, 10) d, type, COUNT(*) n FROM events WHERE ts >= ? GROUP BY d, type", (since,)):
                bucket = "recall" if r["type"] in RECALL_TYPES else r["type"]
                # The traffic chart has fixed buckets; other event types (merge_scope, ...) stay out of it.
                if r["d"] in per_day and bucket in per_day[r["d"]]:
                    per_day[r["d"]][bucket] += r["n"]

            by_agent = {r[0]: r[1] for r in conn.execute(
                "SELECT agent, COUNT(*) FROM events WHERE ts >= ? GROUP BY agent ORDER BY 2 DESC", (since,))}
            by_scope = {r[0] or "-": r[1] for r in conn.execute(
                "SELECT scope, COUNT(*) FROM events WHERE type IN ('recall', 'search_docs') AND ts >= ? "
                "GROUP BY scope ORDER BY 2 DESC", (since,))}

            top = [dict(r) for r in conn.execute(
                f"""SELECT m.id, m.kind, m.scope, m.content, m.valid_to, h.hits, h.last_ts AS last_recalled
                    FROM ({RECALLED_IDS}) h JOIN memories m ON m.id = h.mid
                    ORDER BY h.hits DESC, h.last_ts DESC LIMIT 10""")]
            never = [dict(r) for r in conn.execute(
                f"""SELECT id, kind, scope, content, valid_from FROM memories
                    WHERE valid_to IS NULL AND id NOT IN (SELECT mid FROM ({RECALLED_IDS}))
                    ORDER BY id LIMIT 20""")]
            weak = [dict(r) for r in conn.execute(
                """SELECT ts, agent, scope, query, top_score FROM events
                   WHERE type = 'recall' AND source NOT IN ('hook', 'eval')
                     AND json_extract(detail, '$.degraded') IS NULL
                     AND (top_score IS NULL OR top_score < ?) AND ts >= ?
                   ORDER BY id DESC LIMIT 10""", (CONFIDENT_SIM, since))]

        boosted_scopes = sorted(
            scope for scope, rate in self.acted_scope_rates(acted_days).items()
            if rate >= ACTED_BOOST_MIN_RATE)
        return {
            "days": days, "confident_sim": CONFIDENT_SIM, "chars_per_token": CHARS_PER_TOKEN,
            "recalls": row["n"], "confident": row["confident"], "degraded": row["degraded"],
            "used": use["used"], "injected": use["injected"],
            "acted_by_scope": acted_by_scope, "acted_by_kind": acted_by_kind,
            "acted_by_channel": acted_by_channel, "acted_by_rank": acted_by_rank, "acted_days": acted_days,
            "acted_per_memory": {str(mid): counts for mid, counts in acted_per_memory.items()},
            "acted_boosted_scopes": boosted_scopes, "boost_rerank": boost_rerank,
            "served_tokens": row["served"] // CHARS_PER_TOKEN,
            "baseline_tokens": row["baseline"] // CHARS_PER_TOKEN,
            "saved_tokens": row["saved"] // CHARS_PER_TOKEN,
            "avg_ms": round(row["avg_ms"], 1), "p95_ms": round(p95, 1),
            "per_day": list(per_day.values()), "by_agent": by_agent, "by_scope": by_scope,
            "top_memories": top, "never_recalled": never, "weak_queries": weak,
        }

    def changes(self, days: int = CHANGES_DAYS) -> Dict[str, Any]:
        """What changed in memory without the user: retirements (with who and why), restores, scope merges,
        and the stretches when recall ran on keywords alone. Bulk kinds stay out; skill syncs are noise here."""
        since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        bulk = ",".join("?" * len(BULK_KINDS))
        with self._get_conn() as conn:
            retired = [dict(r) for r in conn.execute(
                f"""SELECT id, kind, scope, content, valid_to, retired_reason FROM memories
                    WHERE valid_to >= ? AND kind NOT IN ({bulk}) ORDER BY valid_to DESC LIMIT ?""",
                (since, *BULK_KINDS, MAX_CHANGES))]
            by = {}
            for r in conn.execute(
                    """SELECT agent, result_ids, json_extract(detail, '$.supersedes') sup, type FROM events
                       WHERE type IN ('forget', 'remember') AND ts >= ? ORDER BY id""", (since,)):
                ids = [r["sup"]] if r["type"] == "remember" else json.loads(r["result_ids"])
                for mid in ids:
                    if mid is not None:
                        by[mid] = r["agent"]
            events = {t: [] for t in ("restore", "merge_scope", "reclassify")}
            for r in conn.execute(
                    "SELECT ts, type, agent, scope, result_ids, detail FROM events "
                    "WHERE type IN ('restore', 'merge_scope', 'reclassify') AND ts >= ? ORDER BY id DESC LIMIT ?",
                    (since, MAX_CHANGES)):
                events[r["type"]].append({"ts": r["ts"], "agent": r["agent"], "scope": r["scope"],
                                          "ids": json.loads(r["result_ids"]), **json.loads(r["detail"])})
            degraded_ts = [r[0] for r in conn.execute(
                "SELECT ts FROM events WHERE type IN ('recall', 'search_docs') AND ts >= ? "
                "AND json_extract(detail, '$.degraded') IS NOT NULL ORDER BY ts", (since,))]
        for m in retired:
            m["by"] = by.get(m["id"])
        return {"days": days, "retired": retired, "restored": events["restore"],
                "merges": events["merge_scope"], "reclassified": events["reclassify"],
                "degraded": _windows(degraded_ts)}

    def events(self, type_=None, agent=None, limit=50, offset=0) -> Dict[str, Any]:
        where, params = [], []
        if type_:
            where.append("type = ?")
            params.append(type_)
        if agent:
            where.append("agent = ?")
            params.append(agent)
        clause = (" WHERE " + " AND ".join(where)) if where else ""
        with self._get_conn() as conn:
            total = conn.execute("SELECT COUNT(*) FROM events" + clause, params).fetchone()[0]
            rows = conn.execute("SELECT * FROM events" + clause + " ORDER BY id DESC LIMIT ? OFFSET ?",
                                params + [limit, offset]).fetchall()
            agents = [r[0] for r in conn.execute("SELECT DISTINCT agent FROM events ORDER BY 1")]
        items = [{**dict(r), "result_ids": json.loads(r["result_ids"]), "detail": json.loads(r["detail"])}
                 for r in rows]
        return {"total": total, "items": items, "agents": agents}

    def _sessions_with(self, memory_id: int, limit: int = 10) -> List[Dict[str, Any]]:
        """The newest session reports this memory was injected into; position is the row's offset among used events."""
        with self._get_conn() as conn:
            rows = conn.execute(
                """SELECT e.id, e.ts, e.agent, e.result_ids, e.detail,
                          (SELECT COUNT(*) FROM events n WHERE n.type = 'used' AND n.id > e.id) position
                   FROM events e WHERE e.type = 'used'
                     AND (EXISTS (SELECT 1 FROM json_each(e.result_ids) j WHERE j.value = ?)
                          OR EXISTS (SELECT 1 FROM json_each(e.detail, '$.injected_ids') j WHERE j.value = ?))
                   ORDER BY e.id DESC LIMIT ?""", (memory_id, memory_id, limit)).fetchall()
        out = []
        for r in rows:
            detail = json.loads(r["detail"])
            exposure = next((x for x in detail.get("injected_exposures") or [] if x["id"] == memory_id), {})
            out.append({"id": r["id"], "ts": r["ts"], "agent": r["agent"], "session_id": detail.get("session_id") or "",
                        "used": memory_id in json.loads(r["result_ids"]), "channel": exposure.get("channel"),
                        "rank": exposure.get("rank"), "at": exposure.get("at"), "position": r["position"]})
        return out

    def memory_detail(self, memory_id: int) -> Optional[Dict[str, Any]]:
        with self._get_conn() as conn:
            m = conn.execute(
                "SELECT id, kind, scope, content, source, tags, created_by, valid_from, valid_to, verified_at, retired_reason "
                "FROM memories WHERE id = ?", (memory_id,)).fetchone()
            if not m:
                return None
            evs = conn.execute(
                """SELECT e.id, e.ts, e.type, e.agent, e.query FROM events e
                   WHERE e.type != 'used'
                     AND EXISTS (SELECT 1 FROM json_each(e.result_ids) j WHERE CAST(j.value AS INTEGER) = ?)
                   ORDER BY e.id DESC LIMIT 20""", (memory_id,)).fetchall()
        hit = self.hit_map().get(memory_id, {"hits": 0, "last_recalled": None})
        acted = self.acted_map().get(memory_id, {"injected": 0, "used": 0})
        return {**dict(m), "tags": json.loads(m["tags"] or "[]"), "source": json.loads(m["source"] or "{}"),
                **hit, **acted, "events": [dict(e) for e in evs], "sessions": self._sessions_with(memory_id)}
