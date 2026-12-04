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
from typing import Any, Dict, List, Optional

from database import BULK_KINDS, MemoryDatabase, canonical_scope, recall_excluded_kinds, redact_secrets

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
    WHERE e.type IN ('recall', 'search_docs', 'context_pack')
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


class LoggedDatabase(MemoryDatabase):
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
                        exclude_kinds=None) -> int:
        sql, params = "SELECT COALESCE(SUM(length(content)), 0) FROM memories WHERE valid_to IS NULL", []
        if scope and scope != "all":
            sql += " AND scope IN ('global', ?)" if scope != "global" else " AND scope = 'global'"
            if scope != "global":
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
        self.log_recall(results, query=query, query_embedding=query_embedding, k=k, scope=scope, kinds=kinds,
                        exclude_kinds=exclude_kinds, latency_ms=(time.perf_counter() - start) * 1000)
        return results

    def recall_candidates(self, query, query_embedding, **filters):
        """Recall without an event, for callers that reorder the rows and log what they return."""
        return super().recall(query, query_embedding, **filters)

    def log_recall(self, results, *, query, query_embedding, k, scope=None, kinds=None, exclude_kinds=None,
                   latency_ms=0.0, **_filters) -> None:
        """Record one recall with the rows the caller actually received."""
        self._log(
            "search_docs" if kinds == ["doc_chunk"] else "recall",
            scope=scope, query=query, k=k, ids=[r["id"] for r in results],
            top_score=max((r["similarity"] for r in results), default=None),
            served_chars=sum(len(r["content"]) for r in results),
            baseline_chars=self._baseline_chars(scope, kinds, exclude_kinds),
            latency_ms=latency_ms,
            detail={"degraded": "bm25_only"} if query_embedding is None else None,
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

    def log_use(self, ids: List[int], *, injected: int, session_id: str = "") -> List[int]:
        """Record which injected memories a session acted on; ids that no longer exist are dropped."""
        if not ids:
            return []
        marks = ",".join("?" * len(ids))
        with self._get_conn() as conn:
            known = [r[0] for r in conn.execute(f"SELECT id FROM memories WHERE id IN ({marks}) ORDER BY id", ids)]
        self._log("used", ids=known, detail={"injected": injected, "session_id": session_id})
        return known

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

    def verify(self, memory_id):
        ok = super().verify(memory_id)
        self._log("verify", ids=[memory_id], detail={"verified": ok})
        return ok

    # ---- analytics -----------------------------------------------------

    def hit_map(self) -> Dict[int, Dict[str, Any]]:
        with self._get_conn() as conn:
            return {r["mid"]: {"hits": r["hits"], "last_recalled": r["last_ts"]}
                    for r in conn.execute(RECALLED_IDS)}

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
                   WHERE type = 'recall' AND source != 'hook'
                     AND json_extract(detail, '$.degraded') IS NULL
                     AND (top_score IS NULL OR top_score < ?) AND ts >= ?
                   ORDER BY id DESC LIMIT 10""", (CONFIDENT_SIM, since))]

        return {
            "days": days, "confident_sim": CONFIDENT_SIM, "chars_per_token": CHARS_PER_TOKEN,
            "recalls": row["n"], "confident": row["confident"], "degraded": row["degraded"],
            "used": use["used"], "injected": use["injected"],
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
            events = {t: [] for t in ("restore", "merge_scope")}
            for r in conn.execute(
                    "SELECT ts, type, agent, scope, result_ids, detail FROM events "
                    "WHERE type IN ('restore', 'merge_scope') AND ts >= ? ORDER BY id DESC LIMIT ?",
                    (since, MAX_CHANGES)):
                events[r["type"]].append({"ts": r["ts"], "agent": r["agent"], "scope": r["scope"],
                                          "ids": json.loads(r["result_ids"]), **json.loads(r["detail"])})
            degraded_ts = [r[0] for r in conn.execute(
                "SELECT ts FROM events WHERE type IN ('recall', 'search_docs') AND ts >= ? "
                "AND json_extract(detail, '$.degraded') IS NOT NULL ORDER BY ts", (since,))]
        for m in retired:
            m["by"] = by.get(m["id"])
        return {"days": days, "retired": retired, "restored": events["restore"],
                "merges": events["merge_scope"], "degraded": _windows(degraded_ts)}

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

    def memory_detail(self, memory_id: int) -> Optional[Dict[str, Any]]:
        with self._get_conn() as conn:
            m = conn.execute(
                "SELECT id, kind, scope, content, source, tags, created_by, valid_from, valid_to, verified_at, retired_reason "
                "FROM memories WHERE id = ?", (memory_id,)).fetchone()
            if not m:
                return None
            evs = conn.execute(
                """SELECT e.id, e.ts, e.type, e.agent, e.query FROM events e
                   WHERE EXISTS (SELECT 1 FROM json_each(e.result_ids) j WHERE CAST(j.value AS INTEGER) = ?)
                   ORDER BY e.id DESC LIMIT 20""", (memory_id,)).fetchall()
        hit = self.hit_map().get(memory_id, {"hits": 0, "last_recalled": None})
        return {**dict(m), "tags": json.loads(m["tags"] or "[]"), "source": json.loads(m["source"] or "{}"),
                **hit, "events": [dict(e) for e in evs]}
