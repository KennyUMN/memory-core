#!/usr/bin/env python3
"""Backfill source.auto_anchors on active project memories that name explicit repo file paths.

Scans active non-bulk, non-handoff memories in project:* scopes that do not already carry
source.anchors or source.auto_anchors, extracts repo-relative file paths via
database.extract_file_anchors, and writes them under source.auto_anchors so explicit anchor
auto-verification stays untouched. Safe to rerun: rows with existing anchors are untouched.

Usage: python backfill_anchors.py [--scope project:x] [--dry-run] [--db path/to/memory.db]
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

from database import BULK_KINDS, HANDOFF_KIND, MemoryDatabase, extract_file_anchors


def backfill(db: MemoryDatabase, scope: Optional[str] = None, dry_run: bool = False) -> List[Dict[str, object]]:
    """Attach extracted file anchors to unanchored active project memories; returns updated records."""
    excluded = (*BULK_KINDS, HANDOFF_KIND)
    where = [
        "valid_to IS NULL",
        "scope LIKE 'project:%'",
        f"kind NOT IN ({','.join('?' * len(excluded))})",
    ]
    params: List[object] = [*excluded]
    if scope:
        resolved = db.resolve_scope(scope)
        where.append("scope = ?")
        params.append(resolved)

    updates: List[Dict[str, object]] = []
    with db._get_conn() as conn:
        rows = conn.execute(
            f"SELECT id, scope, content, source FROM memories WHERE {' AND '.join(where)} ORDER BY id ASC",
            params,
        ).fetchall()
        for r in rows:
            source = json.loads(r["source"] or "{}")
            if not isinstance(source, dict) or source.get("anchors") or source.get("auto_anchors"):
                continue
            anchors = extract_file_anchors(r["content"])
            if not anchors:
                continue
            updates.append({"id": r["id"], "scope": r["scope"], "anchors": anchors})
            if not dry_run:
                updated = {**source, "auto_anchors": anchors}
                conn.execute("UPDATE memories SET source = ? WHERE id = ?", (json.dumps(updated), r["id"]))
    return updates


def main(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scope", help="backfill only this scope")
    parser.add_argument("--dry-run", action="store_true", help="print extracted anchors without modifying the DB")
    parser.add_argument("--db", type=Path, help="optional path to memory.db")
    args = parser.parse_args(argv)
    db = MemoryDatabase(args.db) if args.db else MemoryDatabase()
    updates = backfill(db, scope=args.scope, dry_run=args.dry_run)
    verb = "would anchor" if args.dry_run else "anchored"
    for item in updates:
        paths = ", ".join(a["path"] for a in item["anchors"])
        print(f"{verb} #{item['id']} [{item['scope']}]: {paths}")
    print(f"total {verb}: {len(updates)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
