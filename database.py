import sqlite3
import difflib
import json
import re
import logging
from datetime import datetime, timedelta, timezone
from contextlib import contextmanager
from pathlib import PurePosixPath
from typing import List, Dict, Any, Iterator, Optional, Sequence, Tuple
import array
import math
from config import DB_PATH

DUPLICATE_THRESHOLD = 0.90
CONFLICT_THRESHOLD = 0.62
MAX_CONFLICT_CANDIDATES = 3

# A per-scope summary written by standing.py from the scope's facts; served only by context packs.
STANDING_KIND = "standing_answer"
# Bulk kinds (indexed skills, doc chunks) and derived standing answers stay out of recall, delta,
# and the facts in context packs, so a summary never competes with or feeds back into its sources.
BULK_KINDS = ("skill", "doc_chunk", STANDING_KIND)
HANDOFF_KIND = "handoff"
RECLASSIFIABLE_KINDS = ("fact", "handoff", "decision", "procedure", "episode", "core")
# Git batons come from hooks/git_baton.py; these phrases match its retire reasons.
GIT_BATON_TAG = "auto-git"
BATON_CLOSED_MARK = "is clean and pushed"
BATON_MERGED_MARK = "is merged into"
BATON_REPLACED_MARK = "replaced by a newer git baton"
MAX_OPEN_HANDOFFS = 10
SKILLS_SCOPE = "skills-archive"


def recall_excluded_kinds(
    scope: Optional[str],
    kinds: Optional[Sequence[str]],
    exclude_kinds: Optional[Sequence[str]],
) -> Sequence[str]:
    """Bulk kinds stay out of recall unless requested explicitly by kinds or scope."""
    if exclude_kinds is not None:
        return exclude_kinds
    if kinds or scope == SKILLS_SCOPE:
        return ()
    return BULK_KINDS
SECONDS_PER_DAY = 86400
# A memory nobody has saved or verified for this long is offered to agents for re-checking.
STALE_DAYS = 30
# File anchors (source.anchors) let the SessionStart hook re-verify a stale fact against the
# files it describes: each anchor is {path, contains?} with path relative to the repo cwd or absolute.
MAX_ANCHORS = 3
MAX_ANCHOR_PATH_CHARS = 500
MAX_ANCHOR_CONTAINS_CHARS = 200
_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_ANCHOR_EXTS = (
    "py|ts|tsx|js|jsx|mjs|cjs|html|css|scss|json|md|yml|yaml|toml|sql|sh|bash|zsh"
    "|go|rs|java|kt|swift|rb|php|c|cc|cpp|h|hpp|vue|svelte|astro|tex|tf|ini|cfg"
)
_FILE_PATH_RE = re.compile(
    rf"(?<![A-Za-z0-9_./~:@-])(?:\./)?"
    rf"((?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_][A-Za-z0-9_.-]*\.(?:{_ANCHOR_EXTS}))"
    rf"(?![A-Za-z0-9_/-]|\.[A-Za-z0-9_])"
)


def normalize_anchor_path(path: str) -> str:
    """Normalized POSIX-style path for anchor comparison; empty when invalid or traversal-only."""
    raw = str(path or "").strip().replace("\\", "/")
    if not raw:
        return ""
    while raw.startswith("./"):
        raw = raw[2:]
    collapsed = str(PurePosixPath(raw))
    return "" if collapsed in ("", ".", "..") else collapsed


def extract_file_anchors(text: str, limit: int = MAX_ANCHORS) -> List[Dict[str, str]]:
    """Extract repo-relative file paths named in text as {path} anchors (zero-LLM, conservative)."""
    cleaned = _URL_RE.sub(" ", str(text or ""))
    seen: set = set()
    out: List[Dict[str, str]] = []
    for match in _FILE_PATH_RE.finditer(cleaned):
        norm = normalize_anchor_path(match.group(1))
        if not norm or norm.startswith(("/", "~")) or ".." in PurePosixPath(norm).parts:
            continue
        if len(norm) > MAX_ANCHOR_PATH_CHARS or norm in seen:
            continue
        seen.add(norm)
        out.append({"path": norm})
        if len(out) >= limit:
            break
    return out


def _anchor_match_score(anchor_path: str, target: str) -> int:
    """3 for exact path match, 2 for directory prefix, 1 for bare-filename suffix, 0 otherwise."""
    ap = normalize_anchor_path(anchor_path)
    if not ap or not target:
        return 0
    if ap == target:
        return 3
    if target.startswith(ap.rstrip("/") + "/"):
        return 2
    if "/" not in ap and target.endswith("/" + ap):
        return 1
    return 0


def clean_anchors(raw: Any) -> List[Dict[str, str]]:
    """Validate source.anchors from a remember call; returns the normalized list ([] when absent)."""
    if raw is None:
        return []
    if not isinstance(raw, list) or len(raw) > MAX_ANCHORS:
        raise ValueError(f"anchors must be a list of at most {MAX_ANCHORS} {{path, contains?}} objects")
    out: List[Dict[str, str]] = []
    for anchor in raw:
        if not isinstance(anchor, dict) or set(anchor) - {"path", "contains"}:
            raise ValueError("each anchor must be an object with path and optional contains")
        path = anchor.get("path")
        contains = anchor.get("contains")
        if not isinstance(path, str) or not path.strip() or len(path.strip()) > MAX_ANCHOR_PATH_CHARS:
            raise ValueError(f"anchor path must be 1-{MAX_ANCHOR_PATH_CHARS} characters")
        if contains is not None and (not isinstance(contains, str) or not contains
                                     or len(contains) > MAX_ANCHOR_CONTAINS_CHARS):
            raise ValueError(f"anchor contains must be 1-{MAX_ANCHOR_CONTAINS_CHARS} characters")
        out.append({"path": path.strip(), **({"contains": contains} if contains else {})})
    return out


# Close conditions (source.closes_when) let the SessionStart hook retire a handoff once all of them
# hold on the repo's default branch: {pr, repo?}, {commit}, or {path, contains?}.
MAX_CLOSE_CONDITIONS = 3
CLOSE_CONDITION_EXTRAS = {"pr": {"repo"}, "commit": set(), "path": {"contains"}}
COMMIT_SHA = re.compile(r"[0-9a-f]{7,40}")
GITHUB_REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9_.-]+")
# hooks/closes_when.py starts its retire reasons with this; restore() reads it to make an Undo stick.
CLOSES_WHEN_REASON = "closes_when met: "


def _clean_condition(raw: Any) -> Dict[str, Any]:
    kinds = set(raw) & set(CLOSE_CONDITION_EXTRAS) if isinstance(raw, dict) else set()
    if len(kinds) != 1 or set(raw) - kinds - CLOSE_CONDITION_EXTRAS[min(kinds)]:
        raise ValueError("each closes_when condition must be {pr, repo?}, {commit}, or {path, contains?}")
    if "pr" in raw:
        pr, repo = raw["pr"], raw.get("repo")
        if not isinstance(pr, int) or isinstance(pr, bool) or pr < 1:
            raise ValueError("closes_when pr must be a pull request number")
        if repo is not None and (not isinstance(repo, str) or not GITHUB_REPO.fullmatch(repo)):
            raise ValueError("closes_when repo must look like owner/name")
        return {"pr": pr, **({"repo": repo} if repo else {})}
    if "commit" in raw:
        sha = raw["commit"].strip().lower() if isinstance(raw["commit"], str) else ""
        if not COMMIT_SHA.fullmatch(sha):
            raise ValueError("closes_when commit must be a 7-40 character hex sha")
        return {"commit": sha}
    [anchor] = clean_anchors([raw])
    path = PurePosixPath(anchor["path"])
    if path.is_absolute() or ".." in path.parts or path.parts[:1] in ((), ("~",)):
        raise ValueError("closes_when path must be relative to the repo root")
    return {**anchor, "path": str(path)}


def clean_closes_when(raw: Any) -> List[Dict[str, Any]]:
    """Validate source.closes_when from a remember call; returns the normalized list ([] when absent)."""
    if raw is None:
        return []
    if not isinstance(raw, list) or len(raw) > MAX_CLOSE_CONDITIONS:
        raise ValueError(f"closes_when must be a list of at most {MAX_CLOSE_CONDITIONS} conditions")
    return [_clean_condition(condition) for condition in raw]


# Reciprocal Rank Fusion. Vector ranks weigh double: on a 36-query eval
# (eval_recall.py) this raised MRR from 0.878 to 0.897 over equal weights.
RRF_K = 60
RRF_VECTOR_WEIGHT = 2.0
RRF_BM25_WEIGHT = 1.0


def parse_since(value: str) -> str:
    """Normalize an ISO 8601 time to the UTC isoformat the memories table stores.

    Stored timestamps compare as strings, so a raw 'Z' suffix or a naive time would sort wrong.
    """
    try:
        dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except (AttributeError, ValueError):
        raise ValueError(f"since is not an ISO 8601 time: {str(value)[:60]!r}")
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def age_days(ts: Optional[str], now: datetime) -> Optional[float]:
    if not ts:
        return None
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return round((now - dt).total_seconds() / SECONDS_PER_DAY, 1)


# Scopes every agent shares; never offered as a "did you mean" for a project scope.
SHARED_SCOPES = ("global", "skills-archive")
MIN_SCOPE_KEY = 4
SCOPE_NAME_RATIO = 0.75
MAX_SIMILAR_SCOPES = 3


def _scope_key(scope: str) -> str:
    """Comparable form of a scope's name: no prefix, case, or punctuation ('project:Bandar-Tracker' -> 'bandartracker')."""
    return re.sub(r"[^0-9a-z]", "", scope.split(":", 1)[-1].casefold())


def similar_scopes(scope: str, counts: Dict[str, int], limit: int = MAX_SIMILAR_SCOPES) -> List[str]:
    """Known scopes whose names look like `scope`, best match first, then by active memory count.

    A name matches when one key contains the other (both at least MIN_SCOPE_KEY long) or when
    difflib rates them at SCOPE_NAME_RATIO or higher."""
    key = _scope_key(scope)
    if len(key) < MIN_SCOPE_KEY:
        return []
    scored = []
    for other, n in counts.items():
        other_key = _scope_key(other)
        if other == scope or other in SHARED_SCOPES or not other_key:
            continue
        contains = len(other_key) >= MIN_SCOPE_KEY and (key in other_key or other_key in key)
        ratio = 1.0 if contains else difflib.SequenceMatcher(None, key, other_key).ratio()
        if ratio >= SCOPE_NAME_RATIO:
            scored.append((ratio, n, other))
    return [s for _, _, s in sorted(scored, key=lambda t: (-t[0], -t[1], t[2]))[:limit]]


def _scope_prefix(scope: str) -> str:
    return scope.split(":", 1)[0].strip().casefold()


def canonical_scope(scope: str, counts: Dict[str, int]) -> str:
    """One spelling per scope: lowercased, then folded into an existing scope with the same name key.

    'project:BandarTracker' and 'project:bandartracker' both land in 'project:bandar-tracker' once
    that scope holds memories. Scopes without a prefix ('global', 'all', 'skills-archive') pass through."""
    if ":" not in scope:
        return scope
    prefix, name = (part.strip() for part in scope.split(":", 1))
    lowered = f"{prefix.casefold()}:{name.casefold()}"
    key = _scope_key(lowered)
    same = [s for s in counts if ":" in s and _scope_prefix(s) == prefix.casefold() and _scope_key(s) == key]
    if not key or not same:
        return lowered
    return min(same, key=lambda s: (s != s.casefold(), -counts[s], s))


def scope_merge_suggestions(counts: Dict[str, int]) -> List[Dict[str, Any]]:
    """Pairs of look-alike prefixed scopes, each suggesting the smaller one merge into the larger."""
    out = []
    for scope, n in sorted(counts.items()):
        if ":" not in scope:
            continue
        for other in similar_scopes(scope, counts):
            bigger = (counts[other], other == other.casefold()) > (n, scope == scope.casefold())
            if ":" in other and _scope_prefix(other) == _scope_prefix(scope) and bigger:
                out.append({"source": scope, "source_active": n, "target": other, "target_active": counts[other]})
                break
    return out


def baton_outcome(valid_to: Optional[str], reason: Optional[str]) -> str:
    """open, closed (branch clean and pushed, or its commit merged), replaced (newer baton), or dismissed."""
    if valid_to is None:
        return "open"
    if BATON_CLOSED_MARK in (reason or "") or BATON_MERGED_MARK in (reason or ""):
        return "closed"
    return "replaced" if BATON_REPLACED_MARK in (reason or "") else "dismissed"


def scope_filter(scope: Optional[str]) -> Tuple[str, List[str]]:
    """SQL clause for a scope: 'all'/None means every scope; any other scope also includes 'global'."""
    if not scope or scope == "all":
        return "1=1", []
    allowed = ["global"] if scope == "global" else ["global", scope]
    return f"scope IN ({','.join('?' * len(allowed))})", allowed


class SupersedeError(ValueError):
    """A supersede target is missing or already retired, or no replacement fact was given."""

SECRET_PATTERNS = [
    re.compile(r'(?i)(?:api_key|token|bearer|secret|password|access_key)[\s:=]+["\']?([a-zA-Z0-9_\-\.]{16,})["\']?'),
    re.compile(r'ghp_[a-zA-Z0-9]{36}'),
    re.compile(r'github_pat_[a-zA-Z0-9_]+'),
    re.compile(r'xox[baprs]-[a-zA-Z0-9\-]+'),
    re.compile(r'sk-(?:ant-|proj-)?[a-zA-Z0-9_\-]{20,}'),
    re.compile(r'AKIA[0-9A-Z]{16}'),
    re.compile(r'-----BEGIN (?:[A-Z0-9_-]+ )?PRIVATE KEY-----[\s\S]*?-----END (?:[A-Z0-9_-]+ )?PRIVATE KEY-----'),
]

def redact_secrets(text: str) -> str:
    cleaned = text
    for pattern in SECRET_PATTERNS:
        cleaned = pattern.sub('[REDACTED_SECRET]', cleaned)
    return cleaned

def redact_data(v: Any) -> Any:
    if isinstance(v, str):
        return redact_secrets(v)
    if isinstance(v, dict):
        return {k: redact_data(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [redact_data(x) for x in v]
    return v

def cosine_similarity(v1: List[float], v2: List[float]) -> float:
    # Since Qwen3 embeddings are normalized, dot product = cosine similarity
    # math.sumprod is C-implemented; numpy is avoided because its wheels need SSE4.2,
    # which the home server's CPU lacks.
    return math.sumprod(v1, v2)


def vector_from_blob(blob: bytes) -> array.array:
    vec = array.array("f")
    vec.frombytes(blob)
    return vec


def vector_to_blob(vec: List[float]) -> bytes:
    return array.array("f", vec).tobytes()

class MemoryDatabase:
    def __init__(self, db_path = DB_PATH):
        self.db_path = str(db_path)
        self._init_db()

    @contextmanager
    def _get_conn(self) -> Iterator[sqlite3.Connection]:
        """Yield a connection that commits on success, rolls back on error, and always closes.

        A bare sqlite3 connection used as a context manager only commits; it never closes,
        which leaked one file descriptor pair per call until the process hit EMFILE.
        """
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self):
        with self._get_conn() as conn:
            # Check if memories table already exists to detect if migration is needed
            table_check = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='memories'"
            ).fetchone()

            if table_check:
                cols = {r["name"]: r for r in conn.execute("PRAGMA table_info(memories)").fetchall()}
                embedding_col = cols.get("embedding")
                embedding_notnull = embedding_col["notnull"] if embedding_col else 0

                if embedding_notnull == 1:
                    # Idempotent migration: rebuild table to make embedding nullable
                    conn.execute("PRAGMA foreign_keys=OFF")
                    # A crash mid-migration can leave this behind; start clean.
                    conn.execute("DROP TABLE IF EXISTS memories_new")
                    conn.execute("""
                        CREATE TABLE memories_new (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            kind TEXT NOT NULL,
                            scope TEXT NOT NULL,
                            content TEXT NOT NULL,
                            embedding BLOB,
                            source TEXT,
                            tags TEXT,
                            created_by TEXT NOT NULL,
                            valid_from TEXT NOT NULL,
                            valid_to TEXT,
                            verified_at TEXT,
                            retired_reason TEXT
                        )
                    """)
                    old_col_names = set(cols.keys())
                    copy_cols = [c for c in [
                        "id", "kind", "scope", "content", "embedding", "source", "tags",
                        "created_by", "valid_from", "valid_to", "verified_at", "retired_reason"
                    ] if c in old_col_names]
                    cols_str = ", ".join(copy_cols)
                    conn.execute(f"INSERT INTO memories_new ({cols_str}) SELECT {cols_str} FROM memories")

                    max_id_row = conn.execute("SELECT MAX(id) FROM memories").fetchone()
                    max_id = max_id_row[0] if max_id_row and max_id_row[0] is not None else 0

                    conn.execute("DROP TRIGGER IF EXISTS trg_memories_ai")
                    conn.execute("DROP TRIGGER IF EXISTS trg_memories_ad")
                    conn.execute("DROP TRIGGER IF EXISTS trg_memories_au")
                    conn.execute("DROP TABLE memories")
                    conn.execute("ALTER TABLE memories_new RENAME TO memories")

                    if max_id > 0:
                        conn.execute("INSERT OR REPLACE INTO sqlite_sequence (name, seq) VALUES ('memories', ?)", (max_id,))

                    conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_scope ON memories(scope)")
                    conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_kind ON memories(kind)")
                    conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_valid_to ON memories(valid_to)")

                    conn.execute("""
                        CREATE TRIGGER IF NOT EXISTS trg_memories_ai AFTER INSERT ON memories BEGIN
                            INSERT INTO memories_fts(rowid, content) VALUES (new.id, new.content);
                        END
                    """)
                    conn.execute("""
                        CREATE TRIGGER IF NOT EXISTS trg_memories_ad AFTER DELETE ON memories BEGIN
                            INSERT INTO memories_fts(memories_fts, rowid, content) VALUES('delete', old.id, old.content);
                        END
                    """)
                    conn.execute("""
                        CREATE TRIGGER IF NOT EXISTS trg_memories_au AFTER UPDATE ON memories BEGIN
                            INSERT INTO memories_fts(memories_fts, rowid, content) VALUES('delete', old.id, old.content);
                            INSERT INTO memories_fts(rowid, content) VALUES (new.id, new.content);
                        END
                    """)

                    fts_check = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='memories_fts'").fetchone()
                    if fts_check:
                        conn.execute("INSERT INTO memories_fts(memories_fts) VALUES('rebuild')")
                else:
                    if "retired_reason" not in cols:
                        conn.execute("ALTER TABLE memories ADD COLUMN retired_reason TEXT")

            conn.executescript("""
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    kind TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    content TEXT NOT NULL,
                    embedding BLOB,
                    source TEXT,
                    tags TEXT,
                    created_by TEXT NOT NULL,
                    valid_from TEXT NOT NULL,
                    valid_to TEXT,
                    verified_at TEXT,
                    retired_reason TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_memories_scope ON memories(scope);
                CREATE INDEX IF NOT EXISTS idx_memories_kind ON memories(kind);
                CREATE INDEX IF NOT EXISTS idx_memories_valid_to ON memories(valid_to);

                CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                    content,
                    content=memories,
                    content_rowid=id,
                    tokenize='porter unicode61'
                );

                CREATE TRIGGER IF NOT EXISTS trg_memories_ai AFTER INSERT ON memories BEGIN
                    INSERT INTO memories_fts(rowid, content) VALUES (new.id, new.content);
                END;

                CREATE TRIGGER IF NOT EXISTS trg_memories_ad AFTER DELETE ON memories BEGIN
                    INSERT INTO memories_fts(memories_fts, rowid, content) VALUES('delete', old.id, old.content);
                END;

                CREATE TRIGGER IF NOT EXISTS trg_memories_au AFTER UPDATE ON memories BEGIN
                    INSERT INTO memories_fts(memories_fts, rowid, content) VALUES('delete', old.id, old.content);
                    INSERT INTO memories_fts(rowid, content) VALUES (new.id, new.content);
                END;

                CREATE TABLE IF NOT EXISTS profile (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
            """)

    def get_profile(self) -> Dict[str, str]:
        with self._get_conn() as conn:
            rows = conn.execute("SELECT key, value FROM profile").fetchall()
            return {r["key"]: r["value"] for r in rows}

    def set_profile(self, key: str, value: str):
        now = datetime.now(timezone.utc).isoformat()
        clean_value = redact_secrets(value)
        with self._get_conn() as conn:
            conn.execute("""
                INSERT INTO profile (key, value, updated_at) VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
            """, (key, clean_value, now))

    def remember(
        self,
        facts: List[str],
        embeddings: List[Optional[List[float]]],
        kind: str = "fact",
        scope: str = "global",
        supersedes: Optional[int] = None,
        tags: Optional[List[str]] = None,
        source: Optional[Dict[str, Any]] = None,
        created_by: str = "system",
        duplicate_threshold: float = DUPLICATE_THRESHOLD,
        dedup: bool = True,
        auto_anchor: bool = True,
    ) -> Dict[str, Any]:
        scope = self.resolve_scope(scope)
        now = datetime.now(timezone.utc).isoformat()
        clean_tags = redact_data(tags or [])
        clean_source = redact_data(source or {})
        anchors = clean_anchors(clean_source.pop("anchors", None))
        if anchors:
            clean_source["anchors"] = anchors
        closes_when = clean_closes_when(clean_source.pop("closes_when", None))
        if closes_when:
            if kind != HANDOFF_KIND:
                raise ValueError(f"closes_when only applies to kind='{HANDOFF_KIND}'")
            clean_source["closes_when"] = closes_when
        tags_str = json.dumps(clean_tags)
        source_str = json.dumps(clean_source)
        saved_ids = []
        near_duplicates = []
        skipped = []
        pending_embedding_ids = []
        conflict_by_id: Dict[int, Dict[str, Any]] = {}

        superseded = False

        with self._get_conn() as conn:
            # Claim the old row first: the UPDATE takes SQLite's write lock, so two writers
            # superseding the same fact cannot both succeed. Raising rolls the whole call back.
            if supersedes is not None:
                cur = conn.execute(
                    "UPDATE memories SET valid_to = ? WHERE id = ? AND valid_to IS NULL",
                    (now, supersedes)
                )
                if cur.rowcount == 0:
                    raise SupersedeError(
                        f"memory #{supersedes} is missing or already retired; "
                        "recall again and supersede the current fact"
                    )

            # Pre-load active memory embeddings in same scope for near-duplicate and conflict checks.
            # Rows with NULL embedding, bulk kinds (for non-bulk writes), and the superseded row are excluded.
            if kind in BULK_KINDS:
                kind_clause, kind_params = "AND kind = ?", (kind,)
            else:
                kind_clause = f"AND kind NOT IN ({','.join('?' * len(BULK_KINDS))})"
                kind_params = BULK_KINDS
            active_rows = conn.execute(
                f"SELECT id, content, embedding FROM memories "
                f"WHERE scope = ? AND valid_to IS NULL AND embedding IS NOT NULL AND id IS NOT ? {kind_clause}",
                (scope, supersedes, *kind_params)
            ).fetchall()

            existing_ids = [r["id"] for r in active_rows]
            existing_contents = [r["content"] for r in active_rows]
            existing_vectors = [vector_from_blob(r["embedding"]) for r in active_rows]
            preexisting_count = len(existing_ids)

            emb_list = list(embeddings) + [None] * max(0, len(facts) - len(embeddings))

            for content, emb in zip(facts, emb_list):
                clean_content = redact_secrets(content.strip())
                if not clean_content:
                    continue

                row_source_str = source_str
                if auto_anchor and not anchors and scope.startswith("project:") and kind not in (*BULK_KINDS, HANDOFF_KIND):
                    inferred = extract_file_anchors(clean_content)
                    if inferred:
                        row_source_str = json.dumps({**clean_source, "auto_anchors": inferred})

                if emb is None:
                    # Embedder down / embedding missing: store with embedding NULL, skip dedup
                    cur = conn.execute("""
                        INSERT INTO memories (
                            kind, scope, content, embedding, source, tags, created_by, valid_from, valid_to, verified_at, retired_reason
                        ) VALUES (?, ?, ?, NULL, ?, ?, ?, ?, NULL, NULL, NULL)
                    """, (kind, scope, clean_content, row_source_str, tags_str, created_by, now))
                    new_id = cur.lastrowid
                    saved_ids.append(new_id)
                    pending_embedding_ids.append(new_id)
                    continue

                emb_vec = array.array("f", emb)

                # Check near-duplicates if there are existing vectors
                is_duplicate = False
                top_match = None
                sims: List[float] = []

                if existing_vectors:
                    sims = [cosine_similarity(v, emb_vec) for v in existing_vectors]
                    match_indices = [i for i, s in enumerate(sims) if s >= duplicate_threshold]
                    if match_indices:
                        is_duplicate = True
                        best_idx = max(match_indices, key=sims.__getitem__)
                        top_match = {
                            "fact": clean_content,
                            "existing_id": existing_ids[best_idx],
                            "similarity": round(float(sims[best_idx]), 4)
                        }
                        for idx in match_indices:
                            near_duplicates.append({
                                "existing_id": existing_ids[idx],
                                "existing_content": existing_contents[idx],
                                "similarity": round(float(sims[idx]), 4),
                                "new_fact": clean_content
                            })

                if dedup and is_duplicate:
                    if top_match:
                        skipped.append(top_match)
                    continue

                # Not skipped (either not duplicate, or dedup=False): insert fact
                emb_blob = emb_vec.tobytes()
                cur = conn.execute("""
                    INSERT INTO memories (
                        kind, scope, content, embedding, source, tags, created_by, valid_from, valid_to, verified_at, retired_reason
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL)
                """, (kind, scope, clean_content, emb_blob, row_source_str, tags_str, created_by, now))
                new_id = cur.lastrowid
                saved_ids.append(new_id)

                if kind not in BULK_KINDS and sims:
                    for idx in range(min(preexisting_count, len(sims))):
                        sim = sims[idx]
                        if CONFLICT_THRESHOLD <= sim < duplicate_threshold:
                            eid = existing_ids[idx]
                            prev = conflict_by_id.get(eid)
                            if prev is None or sim > prev["similarity"]:
                                conflict_by_id[eid] = {
                                    "existing_id": eid,
                                    "existing_content": existing_contents[idx],
                                    "similarity": round(float(sim), 4),
                                    "new_id": new_id,
                                    "new_fact": clean_content,
                                }

                # Add to existing records for subsequent batch items
                existing_ids.append(new_id)
                existing_contents.append(clean_content)
                existing_vectors.append(emb_vec)

            # The replacement is a newly saved fact or an active memory the new fact duplicated.
            # Without one, the old fact would vanish, so roll back instead.
            if supersedes is not None:
                replacement_id = saved_ids[0] if saved_ids else (skipped[0]["existing_id"] if skipped else None)
                if replacement_id is None:
                    raise SupersedeError(f"no replacement fact given for memory #{supersedes}")
                conn.execute(
                    "UPDATE memories SET retired_reason = ? WHERE id = ?",
                    (f"superseded by #{replacement_id}", supersedes)
                )
                superseded = True

        conflict_candidates = sorted(
            conflict_by_id.values(), key=lambda c: (-c["similarity"], c["existing_id"])
        )[:MAX_CONFLICT_CANDIDATES]

        return {
            "saved_ids": saved_ids,
            "near_duplicates": near_duplicates,
            "conflict_candidates": conflict_candidates,
            "skipped": skipped,
            "count": len(saved_ids),
            "pending_embedding_ids": pending_embedding_ids,
            "superseded": superseded,
            "scope": scope,
        }

    def recall(
        self,
        query: str,
        query_embedding: Optional[List[float]],
        scope: Optional[str] = None,
        kinds: Optional[List[str]] = None,
        k: int = 8,
        include_superseded: bool = False,
        exclude_kinds: Optional[Sequence[str]] = None,
        include_global: bool = True,
    ) -> List[Dict[str, Any]]:
        with self._get_conn() as conn:
            where_clauses = []
            params = []

            if not include_superseded:
                where_clauses.append("valid_to IS NULL")
            excluded = recall_excluded_kinds(scope, kinds, exclude_kinds)
            if kinds:
                placeholders = ",".join("?" * len(kinds))
                where_clauses.append(f"kind IN ({placeholders})")
                params.extend(kinds)
            if excluded:
                where_clauses.append(f"kind NOT IN ({','.join('?' * len(excluded))})")
                params.extend(excluded)

            # Scope filtering:
            # scope=None or "all" applies no scope filter (searches across all scopes).
            # When scope is set and include_global is True, "global" memories are included alongside the target scope.
            if scope and scope != "all":
                if scope == "global" or not include_global:
                    allowed_scopes = [scope]
                else:
                    allowed_scopes = ["global", scope]
                placeholders = ",".join("?" * len(allowed_scopes))
                where_clauses.append(f"scope IN ({placeholders})")
                params.extend(allowed_scopes)

            where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""
            sql = f"SELECT id, kind, scope, content, embedding, source, tags, created_by, valid_from, valid_to, verified_at, retired_reason FROM memories {where_sql}"
            
            rows = conn.execute(sql, params).fetchall()
            if not rows:
                return []

            # 1. Vector Ranking
            cand_rows = {}
            scored_vector_list = []
            vector_candidates = []
            for r in rows:
                mid = r["id"]
                cand_rows[mid] = r
                if query_embedding is not None and r["embedding"] is not None:
                    vector_candidates.append((mid, r["embedding"]))

            if vector_candidates and query_embedding is not None:
                q = array.array("f", query_embedding)
                for mid, blob in vector_candidates:
                    scored_vector_list.append((mid, cosine_similarity(vector_from_blob(blob), q)))

            # Sort by vector similarity descending
            scored_vector_list.sort(key=lambda x: x[1], reverse=True)
            vector_ranks = {mid: rank + 1 for rank, (mid, _) in enumerate(scored_vector_list[:50])}
            vector_scores = {mid: sim for mid, sim in scored_vector_list[:50]}

            # 2. BM25 / Keyword Search via FTS5
            clean_q = re.sub(r'[^\w\s]', ' ', query).strip()
            terms = [f'"{t}"' for t in clean_q.split() if len(t) >= 1 and any(c.isalnum() for c in t)]
            fts_ranks = {}
            if terms:
                fts_query = " OR ".join(terms)
                # JOIN instead of "rowid IN (subquery)": same rows, but the subquery
                # form made FTS5 scan every match (~1 s on 2k rows vs ~10 ms).
                fts_filter = (" AND " + " AND ".join(where_clauses)) if where_clauses else ""
                fts_sql = f"""
                    SELECT memories_fts.rowid AS rowid, memories_fts.rank AS rank
                    FROM memories_fts JOIN memories ON memories.id = memories_fts.rowid
                    WHERE memories_fts MATCH ?{fts_filter}
                    ORDER BY memories_fts.rank
                    LIMIT 50
                """
                try:
                    fts_results = conn.execute(fts_sql, [fts_query] + params).fetchall()
                    for rank, fts_r in enumerate(fts_results):
                        rid = fts_r["rowid"]
                        if rid in cand_rows:
                            fts_ranks[rid] = rank + 1
                except sqlite3.OperationalError as exc:
                    logging.warning("FTS query failed for %r: %s", fts_query, exc)

            # 3. Reciprocal Rank Fusion (RRF)
            all_match_ids = set(vector_ranks.keys()).union(set(fts_ranks.keys()))
            scored_candidates = []
            now = datetime.now(timezone.utc)

            for mid in all_match_ids:
                v_rank = vector_ranks.get(mid, 1000)
                f_rank = fts_ranks.get(mid, 1000)
                rrf_score = (RRF_VECTOR_WEIGHT / (RRF_K + v_rank)) + (RRF_BM25_WEIGHT / (RRF_K + f_rank))
                
                r = cand_rows[mid]
                trust_bonus = 0.005 if r["verified_at"] else 0.0

                scored_candidates.append({
                    "id": r["id"],
                    "kind": r["kind"],
                    "scope": r["scope"],
                    "content": r["content"],
                    "source": json.loads(r["source"] or "{}"),
                    "tags": json.loads(r["tags"] or "[]"),
                    "created_by": r["created_by"],
                    "valid_from": r["valid_from"],
                    "valid_to": r["valid_to"],
                    "verified_at": r["verified_at"],
                    "retired_reason": r["retired_reason"],
                    "age_days": age_days(r["valid_from"], now),
                    "similarity": round(vector_scores.get(mid, 0.0), 4),
                    "rrf_score": round(rrf_score + trust_bonus, 6)
                })

            scored_candidates.sort(key=lambda x: x["rrf_score"], reverse=True)
            return scored_candidates[:k]

    def forget(self, memory_id: int, reason: str = "") -> bool:
        now = datetime.now(timezone.utc).isoformat()
        with self._get_conn() as conn:
            cur = conn.execute(
                "UPDATE memories SET valid_to = ?, retired_reason = ? WHERE id = ? AND valid_to IS NULL",
                (now, reason, memory_id)
            )
            return cur.rowcount > 0

    def restore(self, memory_id: int) -> Optional[str]:
        """Bring a retired memory back; returns the reason it had been retired, or None if it was not retired.

        A handoff its close conditions retired comes back without them, since they still hold and the
        next session start would retire it again."""
        with self._get_conn() as conn:
            row = conn.execute("SELECT retired_reason, source FROM memories WHERE id = ? AND valid_to IS NOT NULL",
                               (memory_id,)).fetchone()
            if row is None:
                return None
            source = row["source"]
            if (row["retired_reason"] or "").startswith(CLOSES_WHEN_REASON):
                source = json.dumps({k: v for k, v in json.loads(source or "{}").items() if k != "closes_when"})
            conn.execute("UPDATE memories SET valid_to = NULL, retired_reason = NULL, source = ? WHERE id = ?",
                         (source, memory_id))
            return row["retired_reason"] or ""

    def verify(self, memory_id: int, note: str = "") -> bool:
        """Stamp an active memory as confirmed true now; False if it is missing or retired.
        `note` says what rechecked it (the SessionStart hook passes its anchor check); only
        LoggedDatabase records it, in the verify event."""
        now = datetime.now(timezone.utc).isoformat()
        with self._get_conn() as conn:
            cur = conn.execute(
                "UPDATE memories SET verified_at = ? WHERE id = ? AND valid_to IS NULL",
                (now, memory_id)
            )
            return cur.rowcount > 0

    def reclassify(self, memory_id: int, kind: str) -> Optional[Dict[str, Any]]:
        """Change an active non-bulk memory's kind (e.g. handoff -> fact) without losing its id or history.
        Returns None if the memory is missing or retired; raises ValueError for unsupported kinds or bulk rows."""
        target = (kind or "").strip()
        if target not in RECLASSIFIABLE_KINDS:
            raise ValueError(f"unsupported kind '{target}'; choose one of {', '.join(RECLASSIFIABLE_KINDS)}")
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT id, kind, scope FROM memories WHERE id = ? AND valid_to IS NULL",
                (memory_id,),
            ).fetchone()
            if row is None:
                return None
            old_kind = row["kind"]
            if old_kind in BULK_KINDS:
                raise ValueError(f"cannot reclassify bulk memory #{memory_id} ({old_kind})")
            changed = old_kind != target
            if changed:
                conn.execute("UPDATE memories SET kind = ? WHERE id = ? AND valid_to IS NULL", (target, memory_id))
            return {"id": memory_id, "scope": row["scope"], "old_kind": old_kind, "kind": target, "changed": changed}

    def attach_closes_when(self, memory_id: int, conditions: Any) -> Optional[Dict[str, Any]]:
        """Set the close conditions of an open handoff in place, keeping its id and age.
        Returns None if it is missing or retired; raises ValueError for bad conditions or another kind."""
        cleaned = clean_closes_when(conditions)
        if not cleaned:
            raise ValueError("closes_when needs at least one condition")
        with self._get_conn() as conn:
            row = conn.execute("SELECT kind, scope, source FROM memories WHERE id = ? AND valid_to IS NULL",
                               (memory_id,)).fetchone()
            if row is None:
                return None
            if row["kind"] != HANDOFF_KIND:
                raise ValueError(f"closes_when only applies to kind='{HANDOFF_KIND}'")
            source = {**json.loads(row["source"] or "{}"), "closes_when": cleaned}
            conn.execute("UPDATE memories SET source = ? WHERE id = ?", (json.dumps(source), memory_id))
            return {"id": memory_id, "scope": row["scope"], "closes_when": cleaned}

    def by_anchor(
        self,
        scope: str,
        path: str,
        limit: int = 5,
        exclude_ids: Sequence[int] = (),
    ) -> List[Dict[str, Any]]:
        """Active non-bulk, non-handoff memories in `scope` anchored to `path`, best match first."""
        target = normalize_anchor_path(path)
        resolved = self.resolve_scope(scope)
        if not target or not resolved:
            return []
        excluded = (*BULK_KINDS, HANDOFF_KIND)
        skip = set(exclude_ids)
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT id, kind, scope, content, source, tags, created_by, valid_from, verified_at "
                f"FROM memories WHERE valid_to IS NULL AND scope = ? "
                f"AND kind NOT IN ({','.join('?' * len(excluded))}) "
                "AND (source LIKE '%\"anchors\"%' OR source LIKE '%\"auto_anchors\"%') ORDER BY id DESC",
                (resolved, *excluded),
            ).fetchall()
        matched: List[Tuple[int, int, int, int, Dict[str, Any]]] = []
        for r in rows:
            if r["id"] in skip:
                continue
            source = json.loads(r["source"] or "{}")
            best_score, best_explicit, best_anchor = 0, 0, ""
            if isinstance(source, dict):
                for key, explicit in (("anchors", 1), ("auto_anchors", 0)):
                    for anchor in source.get(key) or []:
                        if not isinstance(anchor, dict):
                            continue
                        score = _anchor_match_score(anchor.get("path") or "", target)
                        if (score, explicit) > (best_score, best_explicit):
                            best_score, best_explicit, best_anchor = score, explicit, anchor["path"]
            if best_score > 0:
                priority = 1 if r["kind"] in ("decision", "procedure", "core") else 0
                matched.append((best_score, best_explicit, priority, r["id"], {
                    "id": r["id"], "kind": r["kind"], "scope": r["scope"], "content": r["content"],
                    "source": source, "tags": json.loads(r["tags"] or "[]"),
                    "created_by": r["created_by"], "valid_from": r["valid_from"],
                    "verified_at": r["verified_at"], "matched_anchor": best_anchor,
                }))
        matched.sort(key=lambda t: (-t[0], -t[1], -t[2], -t[3]))
        return [item for _, _, _, _, item in matched[:limit]]

    def needs_check(self, scope: Optional[str] = None, limit: int = 3,
                    stale_days: int = STALE_DAYS, include_global: bool = True) -> List[Dict[str, Any]]:
        """Active non-bulk memories not saved or verified for stale_days, longest-unchecked first."""
        if not include_global and scope and scope != "all":
            clause, params = "scope = ?", [scope]
        else:
            clause, params = scope_filter(scope)
        cutoff = (datetime.now(timezone.utc) - timedelta(days=stale_days)).isoformat()
        with self._get_conn() as conn:
            rows = conn.execute(
                f"SELECT id, kind, scope, content, source, valid_from, verified_at FROM memories "
                f"WHERE valid_to IS NULL AND kind NOT IN ({','.join('?' * len(BULK_KINDS))}) AND {clause} "
                f"AND COALESCE(verified_at, valid_from) < ? "
                f"ORDER BY COALESCE(verified_at, valid_from) ASC LIMIT ?",
                [*BULK_KINDS, *params, cutoff, limit],
            ).fetchall()
        return [{**dict(r), "source": json.loads(r["source"] or "{}")} for r in rows]

    def newest_in_scope(self, scope: Optional[str] = None) -> Optional[str]:
        """Time of the newest active non-bulk memory visible from a scope, so callers can tell stale memory from fresh."""
        clause, params = scope_filter(scope)
        bulk = ",".join("?" * len(BULK_KINDS))
        with self._get_conn() as conn:
            return conn.execute(
                f"SELECT MAX(valid_from) FROM memories WHERE valid_to IS NULL AND kind NOT IN ({bulk}) AND {clause}",
                [*BULK_KINDS, *params],
            ).fetchone()[0]

    def standing_answer(self, scope: str) -> Optional[Dict[str, Any]]:
        """The active standing answer written for exactly this scope, or None."""
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT id, content, source, valid_from FROM memories "
                "WHERE valid_to IS NULL AND kind = ? AND scope = ? ORDER BY id DESC LIMIT 1",
                (STANDING_KIND, scope),
            ).fetchone()
        return {**dict(row), "source": json.loads(row["source"] or "{}")} if row else None

    def standing_inputs(self, scope: str, limit: int) -> List[Dict[str, Any]]:
        """Settled facts a standing answer is built from: active, this scope only, newest first.

        Bulk kinds, handoffs, episodes, and git batons are transient or derived, so they are left out."""
        excluded = (*BULK_KINDS, HANDOFF_KIND, "episode")
        with self._get_conn() as conn:
            rows = conn.execute(
                f"SELECT id, kind, content, tags, valid_from FROM memories "
                f"WHERE valid_to IS NULL AND scope = ? AND kind NOT IN ({','.join('?' * len(excluded))}) "
                f"AND COALESCE(tags, '') NOT LIKE ? ORDER BY valid_from DESC, id DESC LIMIT ?",
                (scope, *excluded, f'%"{GIT_BATON_TAG}"%', limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def scope_counts(self) -> Dict[str, int]:
        """Active memories per scope."""
        with self._get_conn() as conn:
            return {r[0]: r[1] for r in conn.execute(
                "SELECT scope, COUNT(*) FROM memories WHERE valid_to IS NULL GROUP BY scope")}

    def resolve_scope(self, scope: Optional[str]) -> Optional[str]:
        """The canonical spelling of a scope (see canonical_scope); reads and writes both go through it."""
        if not scope or ":" not in scope:
            return scope
        return canonical_scope(scope, self.scope_counts())

    def merge_scope(self, source: str, target: str) -> int:
        """Move every memory, active and retired, from one prefixed scope to another; returns rows moved."""
        source, target = source.strip(), target.strip()
        if ":" not in source or ":" not in target:
            raise ValueError("both scopes need a prefix such as 'project:'")
        if source == target:
            raise ValueError("source and target are the same scope")
        with self._get_conn() as conn:
            return conn.execute("UPDATE memories SET scope = ? WHERE scope = ?", (target, source)).rowcount

    def scope_hint(self, scope: Optional[str]) -> Optional[Dict[str, Any]]:
        """For a scope with no active memories of its own, say so and name look-alike scopes that have some.

        Recall in such a scope silently falls back to global, which hides a mistyped project name."""
        if not scope or scope in ("all", "global"):
            return None
        counts = self.scope_counts()
        if counts.get(scope):
            return None
        similar = similar_scopes(scope, counts)
        message = f"No memories are stored under {scope}, so results come from global only."
        if similar:
            message += " Retry with one of similar_scopes."
        return {"message": message, "similar_scopes": [{"scope": s, "active": counts[s]} for s in similar]}

    def delta(self, since: str, scope: Optional[str] = None, limit: int = 50) -> Dict[str, Any]:
        """Memories added and retired since a time, oldest first, skipping bulk kinds.

        One remember() call stamps every fact with the same time, so a later `since` cannot page
        past a cut-off batch; has_more_* tells the caller to raise `limit` instead.
        """
        since_iso = parse_since(since)
        clause, params = scope_filter(scope)
        bulk = ",".join("?" * len(BULK_KINDS))
        base = f"FROM memories WHERE kind NOT IN ({bulk}) AND {clause}"
        with self._get_conn() as conn:
            added = conn.execute(
                f"SELECT id, kind, scope, content, created_by, valid_from {base} AND valid_from >= ? "
                "ORDER BY valid_from, id LIMIT ?",
                [*BULK_KINDS, *params, since_iso, limit + 1],
            ).fetchall()
            retired = conn.execute(
                f"SELECT id, kind, scope, content, valid_to, retired_reason {base} AND valid_to >= ? "
                "ORDER BY valid_to, id LIMIT ?",
                [*BULK_KINDS, *params, since_iso, limit + 1],
            ).fetchall()
        return {
            "since": since_iso,
            "added": [dict(r) for r in added[:limit]],
            "retired": [dict(r) for r in retired[:limit]],
            "has_more_added": len(added) > limit,
            "has_more_retired": len(retired) > limit,
        }

    def open_handoffs(self, scope: Optional[str] = None, limit: Optional[int] = MAX_OPEN_HANDOFFS) -> List[Dict[str, Any]]:
        """Active handoff items for a scope (exact scope match unless scope is None/'all'), newest first.
        limit=None returns all of them."""
        if not scope or scope == "all":
            clause, params = "1=1", []
        else:
            clause, params = "scope = ?", [scope]
        with self._get_conn() as conn:
            rows = conn.execute(
                f"SELECT id, kind, scope, content, source, tags, created_by, valid_from FROM memories "
                f"WHERE valid_to IS NULL AND kind = ? AND {clause} ORDER BY valid_from DESC, id DESC LIMIT ?",
                [HANDOFF_KIND, *params, -1 if limit is None else limit],
            ).fetchall()
        return [{**dict(r), "source": json.loads(r["source"] or "{}"), "tags": json.loads(r["tags"] or "[]")}
                for r in rows]

    def recent(self, scope: Optional[str] = None, kinds: Optional[List[str]] = None, limit: int = 8,
               include_global: bool = True) -> List[Dict[str, Any]]:
        """Newest active memories visible from a scope, prioritizing target-scope items before global."""
        if not include_global and scope and scope != "all":
            clause, params = "scope = ?", [scope]
        else:
            clause, params = scope_filter(scope)
        if kinds:
            kind_sql, kind_params = f"kind IN ({','.join('?' * len(kinds))})", list(kinds)
        else:
            kind_sql, kind_params = f"kind NOT IN ({','.join('?' * len(BULK_KINDS))})", list(BULK_KINDS)
        if include_global and scope and scope not in ("all", "global"):
            order_sql, order_params = "(scope != ?) ASC, valid_from DESC, id DESC", [scope]
        else:
            order_sql, order_params = "valid_from DESC, id DESC", []
        with self._get_conn() as conn:
            rows = conn.execute(
                f"SELECT id, kind, scope, content, created_by, valid_from, verified_at FROM memories "
                f"WHERE valid_to IS NULL AND {kind_sql} AND {clause} ORDER BY {order_sql} LIMIT ?",
                [*kind_params, *params, *order_params, limit],
            ).fetchall()
        return [dict(r) for r in rows]

    def missing_embeddings(self, limit: int = 32, exclude_ids: Sequence[int] = ()) -> List[Tuple[int, str]]:
        skip = f" AND id NOT IN ({','.join('?' * len(exclude_ids))})" if exclude_ids else ""
        with self._get_conn() as conn:
            rows = conn.execute(
                f"SELECT id, content FROM memories WHERE valid_to IS NULL AND embedding IS NULL{skip} ORDER BY id ASC LIMIT ?",
                (*exclude_ids, limit)
            ).fetchall()
            return [(r["id"], r["content"]) for r in rows]

    def pending_embeddings(self) -> int:
        """Active memories still waiting for a vector; recall finds them by keywords only."""
        with self._get_conn() as conn:
            return conn.execute(
                "SELECT COUNT(*) FROM memories WHERE valid_to IS NULL AND embedding IS NULL").fetchone()[0]

    def set_embedding(self, memory_id: int, embedding: List[float]) -> None:
        emb_blob = vector_to_blob(embedding)
        with self._get_conn() as conn:
            conn.execute(
                "UPDATE memories SET embedding = ? WHERE id = ?",
                (emb_blob, memory_id)
            )

    def get_timeline(self, scope: str = "global", since: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._get_conn() as conn:
            sql = "SELECT id, kind, scope, content, source, created_by, valid_from FROM memories WHERE kind = 'episode' AND valid_to IS NULL"
            params = []
            if scope != "all":
                sql += " AND (scope = ? OR scope = 'global')"
                params.append(scope)
            if since:
                sql += " AND valid_from >= ?"
                params.append(parse_since(since))
            sql += " ORDER BY valid_from ASC"

            rows = conn.execute(sql, params).fetchall()
            return [{
                "id": r["id"],
                "scope": r["scope"],
                "content": r["content"],
                "source": json.loads(r["source"] or "{}"),
                "created_by": r["created_by"],
                "valid_from": r["valid_from"]
            } for r in rows]

    def search_docs(self, query_embedding: Optional[List[float]], project: Optional[str] = None, k: int = 5, query: str = "") -> List[Dict[str, Any]]:
        return self.recall(
            query=query,
            query_embedding=query_embedding,
            scope=f"project:{project}" if project else None,
            kinds=["doc_chunk"],
            k=k
        )

    def browse(self, scope=None, kind=None, state="active", q=None, limit=25, offset=0) -> Dict[str, Any]:
        where, params = [], []
        if scope:
            where.append("scope = ?"); params.append(scope)
        if kind:
            where.append("kind = ?"); params.append(kind)
        if state == "active":
            where.append("valid_to IS NULL")
        elif state == "retired":
            where.append("valid_to IS NOT NULL")
        if q:
            where.append("content LIKE ? ESCAPE '\\'")
            params.append("%" + q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%")
        clause = (" WHERE " + " AND ".join(where)) if where else ""
        with self._get_conn() as conn:
            total = conn.execute("SELECT COUNT(*) FROM memories" + clause, params).fetchone()[0]
            rows = conn.execute(
                "SELECT id, kind, scope, content, source, tags, created_by, valid_from, valid_to, verified_at, retired_reason FROM memories"
                + clause + " ORDER BY id DESC LIMIT ? OFFSET ?",
                params + [limit, offset],
            ).fetchall()
        items = [{**{k: r[k] for k in r.keys() if k not in ("tags", "source")},
                  "tags": json.loads(r["tags"] or "[]"), "source": json.loads(r["source"] or "{}")} for r in rows]
        return {"total": total, "items": items}

    def memory_detail(self, memory_id: int) -> Optional[Dict[str, Any]]:
        with self._get_conn() as conn:
            m = conn.execute(
                "SELECT id, kind, scope, content, source, tags, created_by, valid_from, valid_to, verified_at, retired_reason "
                "FROM memories WHERE id = ?", (memory_id,)
            ).fetchone()
            if not m:
                return None
            return {
                **dict(m),
                "tags": json.loads(m["tags"] or "[]"),
                "source": json.loads(m["source"] or "{}")
            }

    def get_many(self, ids: Sequence[int]) -> Dict[str, Any]:
        """Full rows for the given ids in request order, retired ones included, plus ids not found."""
        wanted = list(dict.fromkeys(ids))
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT id, kind, scope, content, source, tags, created_by, valid_from, valid_to, verified_at, "
                f"retired_reason FROM memories WHERE id IN ({','.join('?' * len(wanted))})", wanted
            ).fetchall() if wanted else []
        found = {r["id"]: {**dict(r), "tags": json.loads(r["tags"] or "[]"),
                           "source": json.loads(r["source"] or "{}")} for r in rows}
        return {"memories": [found[i] for i in wanted if i in found],
                "missing": [i for i in wanted if i not in found]}

    def stats(self, days: int = 30) -> Dict[str, Any]:
        with self._get_conn() as conn:
            one = lambda sql, *a: conn.execute(sql, a).fetchone()[0]
            group = lambda col: {r[0]: r[1] for r in conn.execute(
                f"SELECT {col}, COUNT(*) FROM memories WHERE valid_to IS NULL GROUP BY {col}")}
            counts = {r[0]: r[1] for r in conn.execute(
                "SELECT substr(valid_from, 1, 10), COUNT(*) FROM memories GROUP BY 1")}
            from datetime import timedelta
            today = datetime.now(timezone.utc).date()
            per_day = []
            for i in range(days - 1, -1, -1):
                d = (today - timedelta(days=i)).isoformat()
                per_day.append({"day": d, "n": counts.get(d, 0)})
            by_scope = group("scope")
            batons = {"open": 0, "closed": 0, "replaced": 0, "dismissed": 0}
            for valid_to, reason in conn.execute(
                    "SELECT valid_to, retired_reason FROM memories WHERE kind = ? AND tags LIKE ?",
                    (HANDOFF_KIND, f'%"{GIT_BATON_TAG}"%')):
                batons[baton_outcome(valid_to, reason)] += 1
            return {
                "active": one("SELECT COUNT(*) FROM memories WHERE valid_to IS NULL"),
                "retired": one("SELECT COUNT(*) FROM memories WHERE valid_to IS NOT NULL"),
                "by_kind": group("kind"), "by_scope": by_scope, "by_creator": group("created_by"),
                "per_day": per_day, "scope_merges": scope_merge_suggestions(by_scope), "batons": batons,
            }
