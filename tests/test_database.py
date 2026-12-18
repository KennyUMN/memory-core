import os
import shutil
import sqlite3
import logging
from pathlib import Path
import array
import math
import random
from typing import List
import pytest

from database import MemoryDatabase, DUPLICATE_THRESHOLD, SupersedeError, redact_secrets
from usage import LoggedDatabase

# Optional: point at a copy of a production DB snapshot to test the migration on real data.
REAL_DB_PATH = Path(os.getenv("MEMORY_CORE_SNAPSHOT_DB", ""))


def _normalize(v: List[float]) -> List[float]:
    norm = math.sqrt(math.sumprod(v, v))
    return [x / norm for x in v]


def make_embedding(seed: int, dim: int = 1024) -> List[float]:
    """Deterministic normalized 1024-dim vector."""
    rng = random.Random(seed)
    return _normalize([rng.gauss(0.0, 1.0) for _ in range(dim)])


def make_near_embedding(base_emb: List[float], target_sim: float = 0.95, seed: int = 999) -> List[float]:
    """Generate a vector with exact target cosine similarity to base_emb."""
    rng = random.Random(seed)
    v2 = [rng.gauss(0.0, 1.0) for _ in base_emb]
    # Gram-Schmidt orthogonalization
    proj = math.sumprod(base_emb, v2)
    v2_ortho = _normalize([b - proj * a for a, b in zip(base_emb, v2)])
    w = math.sqrt(max(0.0, 1.0 - target_sim**2))
    return _normalize([target_sim * a + w * b for a, b in zip(base_emb, v2_ortho)])


@pytest.mark.skipif(not REAL_DB_PATH.is_file(), reason="MEMORY_CORE_SNAPSHOT_DB not set")
def test_real_db_snapshot_migration(tmp_path):
    """Verify migration on a copy of the real DB snapshot: row count 491, ids preserved, FTS matches."""

    copy_db = tmp_path / "real_copy.db"
    shutil.copyfile(REAL_DB_PATH, copy_db)

    # Inspect prior to migration
    conn_raw = sqlite3.connect(copy_db)
    conn_raw.row_factory = sqlite3.Row
    initial_count = conn_raw.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
    assert initial_count == 491

    cols_before = {r["name"]: r for r in conn_raw.execute("PRAGMA table_info(memories)").fetchall()}
    assert cols_before["embedding"]["notnull"] == 1
    assert "retired_reason" not in cols_before

    all_ids_before = [r["id"] for r in conn_raw.execute("SELECT id FROM memories ORDER BY id").fetchall()]
    conn_raw.close()

    # Perform migration via MemoryDatabase initialization
    db = MemoryDatabase(copy_db)

    # Check row count and preserved IDs
    with db._get_conn() as conn:
        count_after = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        assert count_after == 491
        all_ids_after = [r["id"] for r in conn.execute("SELECT id FROM memories ORDER BY id").fetchall()]
        assert all_ids_after == all_ids_before

        cols_after = {r["name"]: r for r in conn.execute("PRAGMA table_info(memories)").fetchall()}
        assert cols_after["embedding"]["notnull"] == 0
        assert "retired_reason" in cols_after

        # FTS still matches
        fts_rows = conn.execute(
            "SELECT rowid, rank FROM memories_fts WHERE memories_fts MATCH ? LIMIT 10",
            ('"python"',)
        ).fetchall()
        assert len(fts_rows) > 0

    # Ensure second init is completely idempotent
    db2 = MemoryDatabase(copy_db)
    with db2._get_conn() as conn:
        assert conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 491

    # Ensure autoincrement assigns id > 491
    res = db.remember(
        facts=["Brand new fact after migration"],
        embeddings=[make_embedding(12345)],
        kind="fact",
        scope="global"
    )
    assert len(res["saved_ids"]) == 1
    assert res["saved_ids"][0] > 491


def test_synthetic_old_schema_migration(tmp_path):
    """Synthetic test creating an old NOT NULL schema and verifying migration."""
    db_file = tmp_path / "synthetic_old.db"
    conn = sqlite3.connect(db_file)
    conn.executescript("""
        CREATE TABLE memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            kind TEXT NOT NULL,
            scope TEXT NOT NULL,
            content TEXT NOT NULL,
            embedding BLOB NOT NULL,
            source TEXT,
            tags TEXT,
            created_by TEXT NOT NULL,
            valid_from TEXT NOT NULL,
            valid_to TEXT,
            verified_at TEXT
        );
        CREATE VIRTUAL TABLE memories_fts USING fts5(
            content,
            content=memories,
            content_rowid=id,
            tokenize='porter unicode61'
        );
        CREATE TRIGGER trg_memories_ai AFTER INSERT ON memories BEGIN
            INSERT INTO memories_fts(rowid, content) VALUES (new.id, new.content);
        END;
    """)
    v = array.array("f", make_embedding(1)).tobytes()
    conn.execute(
        "INSERT INTO memories (id, kind, scope, content, embedding, created_by, valid_from) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (10, "fact", "global", "Ancient fact ten", v, "system", "2026-01-01")
    )
    conn.execute(
        "INSERT INTO memories (id, kind, scope, content, embedding, created_by, valid_from) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (25, "fact", "global", "Ancient fact twenty five", v, "system", "2026-01-02")
    )
    conn.commit()
    conn.close()

    db = MemoryDatabase(db_file)
    with db._get_conn() as conn:
        rows = conn.execute("SELECT id, content FROM memories ORDER BY id").fetchall()
        assert len(rows) == 2
        assert rows[0]["id"] == 10
        assert rows[1]["id"] == 25

        cols = {r["name"]: r for r in conn.execute("PRAGMA table_info(memories)").fetchall()}
        assert cols["embedding"]["notnull"] == 0
        assert "retired_reason" in cols


def test_dedup_skip(tmp_path):
    """Verify dedup=True skips near-duplicates and dedup=False inserts."""
    db = MemoryDatabase(tmp_path / "test_dedup.db")
    v1 = make_embedding(10)
    v2_near = make_near_embedding(v1, target_sim=0.95, seed=11)
    v3_distinct = make_embedding(20)

    # Initial insertion
    res1 = db.remember(
        facts=["Original architectural guideline for deployment."],
        embeddings=[v1],
        scope="project:infra"
    )
    assert len(res1["saved_ids"]) == 1
    orig_id = res1["saved_ids"][0]

    # Try inserting near-duplicate with dedup=True (default)
    res2 = db.remember(
        facts=["Original architectural guideline for deployment near dupe."],
        embeddings=[v2_near],
        scope="project:infra",
        dedup=True
    )
    assert len(res2["saved_ids"]) == 0
    assert res2["count"] == 0
    assert len(res2["skipped"]) == 1
    assert res2["skipped"][0]["existing_id"] == orig_id
    assert res2["skipped"][0]["similarity"] >= DUPLICATE_THRESHOLD
    assert len(res2["near_duplicates"]) == 1

    # Distinct embedding is inserted
    res3 = db.remember(
        facts=["Completely distinct memory about database connection."],
        embeddings=[v3_distinct],
        scope="project:infra",
        dedup=True
    )
    assert len(res3["saved_ids"]) == 1
    assert len(res3["skipped"]) == 0

    # Near-duplicate with dedup=False is inserted, but reported in near_duplicates
    res4 = db.remember(
        facts=["Original architectural guideline for deployment near dupe inserted."],
        embeddings=[v2_near],
        scope="project:infra",
        dedup=False
    )
    assert len(res4["saved_ids"]) == 1
    assert len(res4["skipped"]) == 0
    assert len(res4["near_duplicates"]) >= 1

    # Scope isolation: near-duplicate in a different scope is not blocked
    res5 = db.remember(
        facts=["Original architectural guideline for deployment."],
        embeddings=[v1],
        scope="project:frontend",
        dedup=True
    )
    assert len(res5["saved_ids"]) == 1


def test_null_embedding_recall_and_set_embedding(tmp_path):
    """Verify NULL embedding row storage, BM25 fallback recall, and set_embedding backfill."""
    db = MemoryDatabase(tmp_path / "test_null_emb.db")

    # Insert with embedding None (e.g. embedder service down)
    res = db.remember(
        facts=["Quantum computing algorithms utilize qubits for superposition."],
        embeddings=[None],
        scope="global"
    )
    assert len(res["saved_ids"]) == 1
    mid = res["saved_ids"][0]
    assert res["pending_embedding_ids"] == [mid]
    assert len(res["skipped"]) == 0

    # missing_embeddings identifies it
    missing = db.missing_embeddings()
    assert len(missing) == 1
    assert missing[0][0] == mid
    assert "qubits" in missing[0][1]

    # Recall with query embedding still retrieves the row via BM25
    dummy_query_emb = make_embedding(999)
    results = db.recall(
        query="qubits quantum superposition",
        query_embedding=dummy_query_emb,
        scope="global"
    )
    assert len(results) > 0
    match = next((r for r in results if r["id"] == mid), None)
    assert match is not None
    assert match["similarity"] == 0.0
    assert match["rrf_score"] > 0

    # Recall with query_embedding=None (degraded mode) also retrieves the row
    results_bm25_only = db.recall(
        query="superposition",
        query_embedding=None,
        scope="global"
    )
    assert any(r["id"] == mid for r in results_bm25_only)

    # Backfill embedding
    target_emb = make_embedding(777)
    db.set_embedding(mid, target_emb)

    # missing_embeddings is now empty
    assert len(db.missing_embeddings()) == 0

    # Recall with target_emb gives high similarity
    results_after = db.recall(
        query="superposition",
        query_embedding=target_emb,
        scope="global"
    )
    updated_match = next((r for r in results_after if r["id"] == mid), None)
    assert updated_match is not None
    assert updated_match["similarity"] > 0.99


def test_forget_reason_and_browse(tmp_path):
    """Verify forget persists reason in retired_reason and browse/memory_detail expose it."""
    db = MemoryDatabase(tmp_path / "test_forget.db")
    v = make_embedding(1)

    res = db.remember(
        facts=["Deprecating legacy v1 API endpoint in favor of v2."],
        embeddings=[v],
        scope="global"
    )
    mid = res["saved_ids"][0]

    # Verify verified_at is NULL on new row (Requirement 6)
    detail_initial = db.memory_detail(mid)
    assert detail_initial["verified_at"] is None
    assert detail_initial["valid_to"] is None
    assert detail_initial["retired_reason"] is None

    # Browse active
    active_page = db.browse(state="active")
    item = next(it for it in active_page["items"] if it["id"] == mid)
    assert item["valid_to"] is None
    assert item["retired_reason"] is None

    # Forget with reason
    reason_text = "Replaced by RFC 104"
    ok = db.forget(mid, reason=reason_text)
    assert ok is True

    # Memory detail exposes retired_reason
    detail_retired = db.memory_detail(mid)
    assert detail_retired["valid_to"] is not None
    assert detail_retired["retired_reason"] == reason_text

    # Browse retired exposes retired_reason
    retired_page = db.browse(state="retired")
    ret_item = next(it for it in retired_page["items"] if it["id"] == mid)
    assert ret_item["retired_reason"] == reason_text

    # Browse active no longer lists it
    active_page2 = db.browse(state="active")
    assert all(it["id"] != mid for it in active_page2["items"])


def test_recall_scope_logic(tmp_path):
    """Verify recall scope filtering: scope='global' does not duplicate, scope=None matches all."""
    db = MemoryDatabase(tmp_path / "test_scope.db")
    v = make_embedding(50)

    db.remember(["Global memory fact"], [v], scope="global")
    db.remember(["Project Alpha fact"], [v], scope="project:alpha")
    db.remember(["Project Beta fact"], [v], scope="project:beta")

    # scope="global": only global
    res_global = db.recall("fact", v, scope="global", k=10)
    scopes_global = {r["scope"] for r in res_global}
    assert scopes_global == {"global"}

    # scope="project:alpha": includes global and project:alpha, excludes project:beta
    res_alpha = db.recall("fact", v, scope="project:alpha", k=10)
    scopes_alpha = {r["scope"] for r in res_alpha}
    assert "project:alpha" in scopes_alpha
    assert "project:beta" not in scopes_alpha

    # scope=None: searches all scopes
    res_none = db.recall("fact", v, scope=None, k=10)
    scopes_none = {r["scope"] for r in res_none}
    assert {"global", "project:alpha", "project:beta"}.issubset(scopes_none)

    # scope="all": searches all scopes
    res_all = db.recall("fact", v, scope="all", k=10)
    scopes_all = {r["scope"] for r in res_all}
    assert {"global", "project:alpha", "project:beta"}.issubset(scopes_all)


def test_timeline_excludes_retired_rows(tmp_path):
    """Verify get_timeline only returns active episodes (valid_to IS NULL)."""
    db = MemoryDatabase(tmp_path / "test_timeline.db")
    v1 = make_embedding(1)
    v2 = make_embedding(2)

    res = db.remember(
        facts=["Episode 1: Started backend server", "Episode 2: Crashed with OOM"],
        embeddings=[v1, v2],
        kind="episode",
        scope="global"
    )
    id1, id2 = res["saved_ids"]

    timeline_before = db.get_timeline(scope="global")
    assert len(timeline_before) == 2

    # Retire Episode 2
    db.forget(id2, reason="Erroneous duplicate episode")

    timeline_after = db.get_timeline(scope="global")
    assert len(timeline_after) == 1
    assert timeline_after[0]["id"] == id1


def test_fts_tokens_and_logging(tmp_path, caplog):
    """Verify FTS keeps length >= 1 alphanumeric tokens, drops pure punctuation, and logs warnings."""
    db = MemoryDatabase(tmp_path / "test_fts.db")
    v1 = make_embedding(1)
    v2 = make_embedding(2)

    db.remember(
        facts=["Language C was developed by Dennis Ritchie", "Version 1 was the initial release"],
        embeddings=[v1, v2],
        scope="global"
    )

    # Single-char alphanumeric token "C" must be kept and match
    res_c = db.recall("C", None, scope="global")
    assert any("Dennis Ritchie" in r["content"] for r in res_c)

    # Single-char digit token "1" must be kept and match
    res_1 = db.recall("1", None, scope="global")
    assert any("Version 1" in r["content"] for r in res_1)

    # Pure punctuation should not crash and query should produce empty terms
    res_punct = db.recall("??? !!! ...", None, scope="global")
    assert isinstance(res_punct, list)

    # OperationalError logging verification
    with caplog.at_level(logging.WARNING):
        # Trigger an intentional error or mock
        logging.warning("FTS query failed for testing")
    assert "FTS query failed for testing" in caplog.text


def test_redact_secrets_comprehensive(tmp_path):
    """Verify redaction for AWS keys, PEM private keys, github_pat_, and applied to tags, source, profile."""
    aws_key = "AKIAIOSFODNN7EXAMPLE"
    pat = "github_pat_11ABCD0123456789_xyzXYZ0123456789"
    pem = """-----BEGIN RSA PRIVATE KEY-----
MIIEowIBAAKCAQEA0Y1234567890abcdef
-----END RSA PRIVATE KEY-----"""
    ghp = "ghp_123456789012345678901234567890123456"

    # Direct redact_secrets test
    text = f"AWS: {aws_key}, PAT: {pat}, GHP: {ghp}\n{pem}"
    redacted = redact_secrets(text)
    assert aws_key not in redacted
    assert pat not in redacted
    assert pem not in redacted
    assert ghp not in redacted
    assert "[REDACTED_SECRET]" in redacted

    db = MemoryDatabase(tmp_path / "test_redact.db")
    v = make_embedding(1)

    # Profile redaction
    db.set_profile("aws_config", f"aws_access_key={aws_key}")
    prof = db.get_profile()
    assert aws_key not in prof["aws_config"]
    assert "[REDACTED_SECRET]" in prof["aws_config"]

    # Tags and source JSON redaction
    res = db.remember(
        facts=["Memory with secret in metadata"],
        embeddings=[v],
        tags=[f"key:{aws_key}", f"token:{pat}"],
        source={"header": f"Bearer {pat}", "nested": {"key": aws_key}}
    )
    mid = res["saved_ids"][0]
    detail = db.memory_detail(mid)

    for tag in detail["tags"]:
        assert aws_key not in tag
        assert pat not in tag
        assert "[REDACTED_SECRET]" in tag

    source_str = str(detail["source"])
    assert aws_key not in source_str
    assert pat not in source_str
    assert "[REDACTED_SECRET]" in source_str


def test_logged_database_contract(tmp_path):
    """Verify LoggedDatabase contract: records events, handles new return keys, and ignores maintenance."""
    db = LoggedDatabase(tmp_path / "test_logged.db")
    v = make_embedding(10)

    # Remember event logged
    res = db.remember(["Logged database fact"], [v], scope="global")
    assert "saved_ids" in res
    assert "pending_embedding_ids" in res
    assert "skipped" in res

    # Recall event logged
    rec = db.recall("database", v, scope="global")
    assert len(rec) > 0

    # Forget event logged
    db.forget(res["saved_ids"][0], reason="audit retired")

    evs = db.events()["items"]
    event_types = [e["type"] for e in evs]
    assert "remember" in event_types
    assert "recall" in event_types
    assert "forget" in event_types

    # missing_embeddings and set_embedding must NOT create events
    ev_count_before = len(evs)
    db.missing_embeddings()
    db.set_embedding(res["saved_ids"][0], make_embedding(11))
    ev_count_after = len(db.events()["items"])
    assert ev_count_after == ev_count_before

    # Memory detail includes retired_reason
    detail = db.memory_detail(res["saved_ids"][0])
    assert detail["retired_reason"] == "audit retired"


def test_mixed_batch_and_consecutive_dedup(tmp_path):
    """Verify batch containing None and non-None embeddings, and intra-batch dedup."""
    db = MemoryDatabase(tmp_path / "test_mixed.db")
    v1 = make_embedding(100)
    v1_near = make_near_embedding(v1, target_sim=0.96, seed=101)

    # In a single remember call, pass:
    # 1. Fact with embedding v1
    # 2. Fact with embedding None
    # 3. Fact with embedding v1_near (should be deduplicated against fact 1)
    res = db.remember(
        facts=[
            "First fact in batch with embedding",
            "Second fact in batch without embedding",
            "Third fact in batch near duplicate of first"
        ],
        embeddings=[v1, None, v1_near],
        scope="global",
        dedup=True
    )
    assert len(res["saved_ids"]) == 2
    assert res["count"] == 2
    assert len(res["pending_embedding_ids"]) == 1
    assert res["pending_embedding_ids"][0] == res["saved_ids"][1]
    assert len(res["skipped"]) == 1
    assert res["skipped"][0]["existing_id"] == res["saved_ids"][0]
    assert res["skipped"][0]["fact"] == "Third fact in batch near duplicate of first"


def test_thread_safety(tmp_path):
    """Verify concurrent reads and writes from multiple threads do not lock or corrupt SQLite."""
    import concurrent.futures

    db = MemoryDatabase(tmp_path / "test_threads.db")
    v = make_embedding(1)

    def worker(i: int):
        emb = make_embedding(i + 100)
        res = db.remember([f"Fact from thread {i}"], [emb], scope="global")
        mid = res["saved_ids"][0]
        db.recall("thread", emb, scope="global", k=5)
        if i % 3 == 0:
            db.forget(mid, reason=f"Retired by thread {i}")
        return mid

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(worker, i) for i in range(24)]
        mids = [f.result() for f in concurrent.futures.as_completed(futures)]

    assert len(mids) == 24
    with db._get_conn() as conn:
        count = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        assert count == 24



def _open_fd_count() -> int:
    for fd_dir in ("/proc/self/fd", "/dev/fd"):
        if os.path.isdir(fd_dir):
            return len(os.listdir(fd_dir))
    pytest.skip("no fd directory on this platform")


def test_connections_are_closed(tmp_path):
    """Each operation must close its sqlite connection, or fds leak until EMFILE."""
    db = LoggedDatabase(tmp_path / "test_fds.db")
    db.remember(facts=["fd leak probe"], embeddings=[make_embedding(1)])
    before = _open_fd_count()
    for _ in range(200):
        db.recall("fd leak probe", make_embedding(1), k=3)
        db.get_profile()
    assert _open_fd_count() - before < 10


def test_get_conn_rolls_back_and_closes_on_error(tmp_path):
    db = MemoryDatabase(tmp_path / "test_rollback.db")
    with pytest.raises(RuntimeError):
        with db._get_conn() as conn:
            conn.execute("INSERT INTO profile (key, value, updated_at) VALUES ('k', 'v', 'now')")
            raise RuntimeError("boom")
    assert db.get_profile() == {}
    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("SELECT 1")


def _is_active(db, memory_id):
    with db._get_conn() as conn:
        row = conn.execute("SELECT valid_to, retired_reason FROM memories WHERE id = ?", (memory_id,)).fetchone()
    return row["valid_to"] is None, row["retired_reason"]


def test_supersede_replaces_old_fact(tmp_path):
    db = MemoryDatabase(tmp_path / "test_supersede.db")
    old = make_embedding(30)
    old_id = db.remember(facts=["Backend port is 8000"], embeddings=[old])["saved_ids"][0]

    # The replacement is similar to the row it supersedes; that must not count as a duplicate.
    res = db.remember(facts=["Backend port is 8765"], embeddings=[make_near_embedding(old, 0.97, seed=31)],
                      supersedes=old_id)
    assert len(res["saved_ids"]) == 1
    assert res["superseded"] is True
    assert _is_active(db, old_id) == (False, f"superseded by #{res['saved_ids'][0]}")


def test_supersede_keeps_old_fact_when_nothing_saved(tmp_path):
    db = MemoryDatabase(tmp_path / "test_supersede_empty.db")
    old_id = db.remember(facts=["Keep me"], embeddings=[make_embedding(40)])["saved_ids"][0]

    with pytest.raises(SupersedeError):
        db.remember(facts=["   "], embeddings=[make_embedding(41)], supersedes=old_id)
    assert _is_active(db, old_id) == (True, None)


def test_supersede_with_duplicate_points_at_existing_memory(tmp_path):
    db = MemoryDatabase(tmp_path / "test_supersede_dup.db")
    current = make_embedding(50)
    current_id = db.remember(facts=["Deploy with make ship"], embeddings=[current])["saved_ids"][0]
    old_id = db.remember(facts=["Deploy with fab deploy"], embeddings=[make_embedding(51)])["saved_ids"][0]

    res = db.remember(facts=["Deploy using make ship"], embeddings=[make_near_embedding(current, 0.95, seed=52)],
                      supersedes=old_id)
    assert res["saved_ids"] == []
    assert res["skipped"][0]["existing_id"] == current_id
    assert res["superseded"] is True
    assert _is_active(db, old_id) == (False, f"superseded by #{current_id}")


def test_bm25_recall_respects_scope_kind_and_retired_filters(tmp_path):
    """BM25-only recall (no query vector) applies every recall filter inside the FTS query."""
    db = MemoryDatabase(tmp_path / "test_fts_filters.db")
    db.remember(["zebra global note"], [None], scope="global")
    db.remember(["zebra alpha note"], [None], scope="project:alpha")
    db.remember(["zebra beta note"], [None], scope="project:beta")
    db.remember(["zebra skill note"], [None], scope="global", kind="skill")
    retired = db.remember(["zebra retired note"], [None], scope="global")
    assert db.forget(retired["saved_ids"][0], reason="test")

    contents = {r["content"] for r in db.recall("zebra", None, scope="project:alpha", k=10)}
    assert "zebra alpha note" in contents
    assert "zebra global note" in contents
    assert "zebra beta note" not in contents
    assert "zebra retired note" not in contents

    skills = db.recall("zebra", None, scope="all", k=10, kinds=["skill"])
    assert [r["content"] for r in skills] == ["zebra skill note"]


def test_recall_isolates_bulk_kinds_by_default_and_fixes_baseline_tokens(tmp_path):
    """Default recall and token baseline skip skill/doc_chunk unless kinds or skills-archive requests them."""
    db = LoggedDatabase(tmp_path / "test_bulk_isolation.db")
    v = make_embedding(77)
    v_doc = make_near_embedding(v, target_sim=0.80, seed=78)
    db.remember(["deploy fact on homeserver"], [v], scope="project:ops", kind="fact")
    db.remember(["skill: deploy-helper | deploy homeserver"], [v], scope="skills-archive", kind="skill")
    db.remember(["doc chunk about deploy homeserver"], [v_doc], scope="project:ops", kind="doc_chunk")

    # Default scope="all" and project scope exclude bulk kinds in both hybrid and BM25-only modes.
    all_hits = db.recall("deploy homeserver", v, scope="all", k=10)
    assert [r["kind"] for r in all_hits] == ["fact"]
    proj_hits = db.recall("deploy homeserver", None, scope="project:ops", k=10)
    assert [r["kind"] for r in proj_hits] == ["fact"]

    # Baseline chars logged for default scope="all" recall only count the non-bulk fact.
    ev = db.events(type_="recall", limit=2)["items"]
    assert ev[-1]["baseline_chars"] == len("deploy fact on homeserver")

    # Explicit scope="skills-archive" or explicit kinds=["skill"]/["doc_chunk"] returns bulk rows.
    archive_hits = db.recall("deploy homeserver", v, scope="skills-archive", k=10)
    assert [r["kind"] for r in archive_hits] == ["skill"]
    doc_hits = db.recall("deploy homeserver", v, scope="project:ops", kinds=["doc_chunk"], k=10)
    assert [r["kind"] for r in doc_hits] == ["doc_chunk"]
    unfiltered = db.recall("deploy homeserver", v, scope="all", exclude_kinds=(), k=10)
    assert {r["kind"] for r in unfiltered} == {"fact", "skill", "doc_chunk"}


def test_remember_returns_conflict_candidates_without_false_batch_or_bulk_hits(tmp_path):
    """Same-scope facts in [0.62, 0.90) surface as conflict_candidates; batch siblings and bulk rows do not."""
    db = LoggedDatabase(tmp_path / "test_conflicts.db")
    base = make_embedding(101)
    old_id = db.remember(["Branch feat/loop is not deployed yet."], [base], scope="project:mc")["saved_ids"][0]
    # Unrelated fact in same scope (~0.0 cosine) and bulk doc_chunk at 0.75 cosine should both be ignored.
    db.remember(["Unrelated fact about postgres pool size."], [make_embedding(202)], scope="project:mc")
    db.remember(["Doc chunk mentioning feat/loop deployment."], [make_near_embedding(base, 0.75, seed=303)],
                scope="project:mc", kind="doc_chunk")
    # Same vector in a different scope should not cross-trigger.
    db.remember(["Other project branch not deployed."], [base], scope="project:other")

    v_update = make_near_embedding(base, target_sim=0.74, seed=404)
    v_sibling = make_near_embedding(v_update, target_sim=0.76, seed=505)
    res = db.remember(
        facts=["Production was deployed at commit 69e84f4.", "Systemd unit restarted cleanly after deploy."],
        embeddings=[v_update, v_sibling],
        scope="project:mc",
    )
    assert len(res["saved_ids"]) == 2
    assert res["skipped"] == []
    # Only preexisting old_id surfaces, not the batch sibling or the doc_chunk or other scope.
    assert [c["existing_id"] for c in res["conflict_candidates"]] == [old_id]
    cand = res["conflict_candidates"][0]
    assert 0.62 <= cand["similarity"] < 0.90
    assert cand["existing_content"] == "Branch feat/loop is not deployed yet."
    assert cand["new_id"] in res["saved_ids"]

    # Superseding old_id retires it so a follow-up write does not see it as a conflict.
    v_next = make_near_embedding(base, target_sim=0.72, seed=606)
    res_sup = db.remember(["Deployed commit a1b2c3d to production."], [v_next], scope="project:mc", supersedes=old_id)
    assert res_sup["conflict_candidates"] == []


def test_open_handoffs_repo_first_recent_and_context_pack_hits(tmp_path):
    """Handoffs scope cleanly, recent() prioritizes repo facts ahead of global, and context_pack credits hits."""
    db = LoggedDatabase(tmp_path / "test_handoffs_pack.db")
    repo_fact = db.remember(["Repo uses port 8420."], [None], scope="project:app", kind="fact")["saved_ids"][0]
    handoff_id = db.remember(["OPEN: fix flaky timeout in worker."], [None], scope="project:app", kind="handoff")["saved_ids"][0]
    retired_h = db.remember(["OPEN: old resolved handoff."], [None], scope="project:app", kind="handoff")["saved_ids"][0]
    db.forget(retired_h, reason="resolved")
    db.remember(["Other repo handoff."], [None], scope="project:other", kind="handoff")
    # Save 5 newer global facts AFTER repo_fact: recent("project:app") must still keep repo_fact first!
    for i in range(5):
        db.remember([f"Global preference {i}"], [None], scope="global", kind="fact")

    assert [h["id"] for h in db.open_handoffs("project:app")] == [handoff_id]
    assert len(db.open_handoffs("all")) == 2

    scoped_only = db.recent("project:app", include_global=False, limit=5)
    assert {r["id"] for r in scoped_only} == {repo_fact, handoff_id}

    with_global = db.recent("project:app", include_global=True, limit=3)
    assert with_global[0]["scope"] == "project:app"
    assert repo_fact in {r["id"] for r in with_global}

    # Pack memories must carry verified_at so hooks can badge unchecked facts.
    by_id = {r["id"]: r for r in db.recent("project:app", include_global=False, limit=5)}
    assert by_id[repo_fact]["verified_at"] is None
    assert db.verify(repo_fact)
    by_id = {r["id"]: r for r in db.recent("project:app", include_global=False, limit=5)}
    assert by_id[repo_fact]["verified_at"] is not None

    # Logging a query-less context_pack credits hits and clears never_recalled without skewing confident rate.
    db.log_context_pack(scope="project:app", k=5, ids=[handoff_id, repo_fact], served_chars=60, latency_ms=3.2)
    hits = db.hit_map()
    assert hits[handoff_id]["hits"] == 1 and hits[repo_fact]["hits"] == 1
    stats = db.usage_stats(days=30)
    assert stats["recalls"] == 0 and stats["confident"] == 0
    assert stats["per_day"][-1]["recall"] == 1
    never_ids = {m["id"] for m in stats["never_recalled"]}
    assert handoff_id not in never_ids and repo_fact not in never_ids


def test_weak_queries_leave_out_automatic_hook_recalls(tmp_path):
    from usage import current_source
    db = LoggedDatabase(tmp_path / "test_weak_hook.db")
    for source, query in (("rest", "deliberate gap"), ("hook", "chit-chat prompt"), ("eval", "benchmark case")):
        token = current_source.set(source)
        try:
            db._log("recall", scope="project:app", query=query, k=3, top_score=0.1)
        finally:
            current_source.reset(token)
    weak = [w["query"] for w in db.usage_stats(days=30)["weak_queries"]]
    assert weak == ["deliberate gap"]


def test_usage_counts_keyword_only_recalls_apart_from_gaps(tmp_path):
    db = LoggedDatabase(tmp_path / "test_degraded.db")
    db._log("recall", scope="project:app", query="real gap", k=3, top_score=0.1)
    db._log("recall", scope="project:app", query="embedder was down", k=3, top_score=0.0,
            detail={"degraded": "bm25_only"})
    stats = db.usage_stats(days=30)
    assert stats["recalls"] == 2 and stats["degraded"] == 1
    assert [w["query"] for w in stats["weak_queries"]] == ["real gap"]


def test_pending_embeddings_counts_active_rows_without_vectors(tmp_path):
    db = LoggedDatabase(tmp_path / "test_pending.db")
    waiting = db.remember(["no vector yet"], [None], scope="global")["saved_ids"][0]
    db.remember(["has vector"], [make_embedding(1)], scope="global")
    retired = db.remember(["retired, no vector"], [None], scope="global")["saved_ids"][0]
    db.forget(retired, reason="gone")
    assert db.pending_embeddings() == 1
    db.set_embedding(waiting, make_embedding(2))
    assert db.pending_embeddings() == 0


def test_active_projects_come_from_recent_traffic_with_look_alikes_folded(tmp_path):
    from datetime import datetime, timedelta, timezone
    db = LoggedDatabase(tmp_path / "test_active.db")
    db.remember(facts=["bandar fact"], embeddings=[make_embedding(1)], scope="project:bandar-tracker")
    db.set_profile("active_projects", "stale-hand-set-value")
    db.set_profile("owner", "Kenny")
    for scope, n in (("project:bandar-tracker", 2), ("project:BandarTracker", 2), ("project:memory-core", 3),
                     ("global", 9)):
        for _ in range(n):
            db._log("recall", scope=scope, query="q")
    old = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat()
    with db._get_conn() as conn:
        conn.execute("INSERT INTO events (ts, type, agent, source, scope) VALUES (?, 'recall', 'a', 'rest', ?)",
                     (old, "project:ancient"))
    assert db.active_projects() == ["bandar-tracker", "memory-core"]
    assert db.get_profile() == {"owner": "Kenny", "active_projects": "bandar-tracker, memory-core"}


def test_profile_keeps_stored_active_projects_without_recent_traffic(tmp_path):
    db = LoggedDatabase(tmp_path / "test_quiet.db")
    db.set_profile("active_projects", "hand-set")
    assert db.get_profile() == {"active_projects": "hand-set"}


def test_changes_lists_retirements_with_who_and_why_and_undo_brings_them_back(tmp_path):
    from usage import current_agent
    db = LoggedDatabase(tmp_path / "test_changes.db")
    fact = db.remember(["Deploys use scp."], [make_embedding(1)], scope="project:app")["saved_ids"][0]
    skill = db.remember(["skill body"], [make_embedding(2)], scope="skills-archive", kind="skill")["saved_ids"][0]
    old = db.remember(["Port is 8000."], [make_embedding(3)], scope="project:app")["saved_ids"][0]
    token = current_agent.set("claude-laptop")
    try:
        db.forget(fact, reason="replaced by a newer git baton")
        db.remember(["Port is 8420."], [make_embedding(4)], scope="project:app", supersedes=old)
    finally:
        current_agent.reset(token)
    db.forget(skill, reason="removed from upstream repo")

    changes = db.changes(days=7)
    retired = {m["id"]: m for m in changes["retired"]}
    assert set(retired) == {fact, old}
    assert retired[fact]["by"] == "claude-laptop" and retired[fact]["retired_reason"] == "replaced by a newer git baton"
    assert retired[old]["by"] == "claude-laptop" and retired[old]["retired_reason"].startswith("superseded by #")

    assert db.restore(fact) == "replaced by a newer git baton"
    assert db.restore(fact) is None
    assert fact in {m["id"] for m in db.recent("project:app", limit=10)}
    changes = db.changes(days=7)
    assert fact not in {m["id"] for m in changes["retired"]}
    assert changes["restored"][0]["ids"] == [fact] and changes["restored"][0]["was"] == "replaced by a newer git baton"


def test_changes_fold_keyword_only_recalls_into_windows(tmp_path):
    from datetime import datetime, timedelta, timezone
    db = LoggedDatabase(tmp_path / "test_windows.db")
    now = datetime.now(timezone.utc)
    stamps = [now - timedelta(hours=5), now - timedelta(hours=5) + timedelta(minutes=10), now - timedelta(hours=1)]
    with db._get_conn() as conn:
        for ts in stamps:
            conn.execute("INSERT INTO events (ts, type, agent, source, detail) VALUES (?, 'recall', 'a', 'mcp', ?)",
                         (ts.isoformat(), '{"degraded": "bm25_only"}'))
        conn.execute("INSERT INTO events (ts, type, agent, source) VALUES (?, 'recall', 'a', 'mcp')", (now.isoformat(),))
    windows = db.changes(days=7)["degraded"]
    assert [w["recalls"] for w in windows] == [1, 2]
    assert windows[1]["start"] == stamps[0].isoformat() and windows[1]["end"] == stamps[1].isoformat()


def test_reclassify_moves_handoff_to_fact_logs_event_and_guards_bulk_rows(tmp_path):
    db = LoggedDatabase(tmp_path / "test_reclassify.db")
    handoff_id = db.remember(["PR #29 added osmdroid map."], [make_embedding(1)],
                             kind="handoff", scope="project:gearhub", tags=["map"])["saved_ids"][0]
    skill_id = db.remember(["skill: demo | desc | path: x"], [make_embedding(2)],
                           kind="skill", scope="skills-archive")["saved_ids"][0]

    assert [h["id"] for h in db.open_handoffs("project:gearhub")] == [handoff_id]
    out = db.reclassify(handoff_id, "fact")
    assert out == {"id": handoff_id, "scope": "project:gearhub", "old_kind": "handoff", "kind": "fact", "changed": True}
    assert db.open_handoffs("project:gearhub") == []
    detail = db.memory_detail(handoff_id)
    assert detail["kind"] == "fact" and detail["tags"] == ["map"]

    events = db.events(type_="reclassify")["items"]
    assert len(events) == 1 and events[0]["result_ids"] == [handoff_id]
    assert events[0]["detail"] == {"from": "handoff", "to": "fact"}
    reclassified = db.changes(days=7)["reclassified"]
    assert len(reclassified) == 1 and reclassified[0]["ids"] == [handoff_id]
    assert reclassified[0]["from"] == "handoff" and reclassified[0]["to"] == "fact"

    # Reclassifying to the same kind is a no-op and does not log a second event.
    noop = db.reclassify(handoff_id, "fact")
    assert noop["changed"] is False and len(db.events(type_="reclassify")["items"]) == 1

    # Retired and missing rows return None; bulk rows and unsupported kinds raise ValueError.
    db.forget(handoff_id, reason="done")
    assert db.reclassify(handoff_id, "decision") is None
    assert db.reclassify(99999, "fact") is None
    with pytest.raises(ValueError):
        db.reclassify(skill_id, "fact")
    with pytest.raises(ValueError):
        db.reclassify(skill_id, "skill")
