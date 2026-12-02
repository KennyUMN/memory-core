import httpx
import pytest
from httpx import ASGITransport

import server
from database import canonical_scope, scope_merge_suggestions
from embedder import EmbeddingError
from reranker import RerankerClient
from usage import LoggedDatabase

AUTH = {"Authorization": "Bearer replace-with-a-long-random-token-for-claude-code"}
KNOWN = {"global": 15, "skills-archive": 852, "project:bandar-tracker": 23, "project:BandarTracker": 2,
         "project:memory-core": 10, "project:proposal-skripsi": 8, "project:skripsi": 4}


def test_canonical_scope_folds_spellings_into_the_existing_lowercase_scope():
    for spelling in ("project:BandarTracker", "project:bandartracker", "Project:Bandar_Tracker", " project:bandar-tracker "):
        assert canonical_scope(spelling, KNOWN) == "project:bandar-tracker"


def test_canonical_scope_lowercases_new_names_and_leaves_unprefixed_scopes_alone():
    assert canonical_scope("project:NewRepo", KNOWN) == "project:newrepo"
    assert canonical_scope("project:bandar", KNOWN) == "project:bandar"  # a look-alike, not the same name
    for scope in ("global", "all", "skills-archive"):
        assert canonical_scope(scope, KNOWN) == scope


def test_canonical_scope_keeps_data_reachable_when_only_a_mixed_case_spelling_exists():
    assert canonical_scope("project:bandartracker", {"project:BandarTracker": 2}) == "project:BandarTracker"


def test_merge_suggestions_point_smaller_scopes_at_bigger_look_alikes():
    assert scope_merge_suggestions(KNOWN) == [
        {"source": "project:BandarTracker", "source_active": 2, "target": "project:bandar-tracker", "target_active": 23},
        {"source": "project:skripsi", "source_active": 4, "target": "project:proposal-skripsi", "target_active": 8},
    ]
    assert scope_merge_suggestions({"project:a-b": 3, "agent:a-b": 9}) == []


@pytest.fixture
def db(tmp_path, monkeypatch):
    real = LoggedDatabase(tmp_path / "canon.db")
    real.remember(["BandarTracker listens on port 8501."], [None], scope="project:bandar-tracker")
    monkeypatch.setattr(server, "db", real)
    monkeypatch.setattr(server, "reranker", RerankerClient(api_key=""))

    async def down(_):
        raise EmbeddingError("down")
    monkeypatch.setattr(server.embedder, "embed_query", down)
    monkeypatch.setattr(server.embedder, "embed_passages", down)
    return real


def test_remember_stores_under_the_canonical_scope(db):
    res = db.remember(["Broker summary refreshes at 16:30 WIB."], [None], scope="project:BandarTracker")
    assert res["scope"] == "project:bandar-tracker"
    assert db.scope_counts() == {"project:bandar-tracker": 2}


async def call(method: str, path: str, body: dict = None) -> httpx.Response:
    async with httpx.AsyncClient(transport=ASGITransport(app=server.app), base_url="http://test") as client:
        return await client.request(method, path, headers=AUTH, json=body)


@pytest.mark.asyncio
async def test_reads_resolve_a_mixed_case_scope(db):
    r = await call("POST", "/api/v1/recall", {"query": "port", "scope": "project:BandarTracker"})
    assert r.json()["scope"] == "project:bandar-tracker" and r.json()["count"] == 1
    r = await call("POST", "/api/v1/context-pack", {"scope": "project:bandartracker", "include_global": False})
    assert r.json()["scope"] == "project:bandar-tracker" and len(r.json()["memories"]) == 1
    r = await call("GET", "/api/v1/browse?scope=project:BandarTracker")
    assert r.json()["total"] == 1
    res = await server.memory_recall(query="port", scope="PROJECT:Bandar-Tracker")
    assert res["scope"] == "project:bandar-tracker"


@pytest.mark.asyncio
async def test_merge_moves_active_and_retired_rows_and_is_logged(db):
    with db._get_conn() as conn:
        conn.execute("UPDATE memories SET scope = 'project:BandarTracker'")
    db.remember(["Old note."], [None], scope="project:bandar")
    db.forget(2, "outdated")
    r = await call("POST", "/api/v1/scopes/merge", {"source": "project:bandar", "target": "project:BandarTracker"})
    assert r.json() == {"source": "project:bandar", "target": "project:BandarTracker", "moved": 1}
    r = await call("POST", "/api/v1/scopes/merge", {"source": "project:BandarTracker", "target": "project:bandar-tracker"})
    assert r.json()["moved"] == 2
    assert db.scope_counts() == {"project:bandar-tracker": 1}
    assert db.events(type_="merge_scope")["total"] == 2
    # Event types outside the traffic chart's buckets must not break the usage report.
    assert sum(d["remember"] for d in db.usage_stats(days=1)["per_day"]) == 2


@pytest.mark.asyncio
async def test_merge_rejects_same_or_unprefixed_scopes(db):
    for body in ({"source": "project:x-y", "target": "project:x-y"}, {"source": "global", "target": "project:x-y"}):
        r = await call("POST", "/api/v1/scopes/merge", body)
        assert r.status_code == 400


def test_stats_count_git_baton_outcomes(db):
    tags = ["auto-git", "branch:main", "checkout:mac:1234abcd"]
    ids = [db.remember([f"A session on mac ended on branch main with {n} commit(s) on no remote."], [None],
                       kind="handoff", scope="project:demo", tags=tags, dedup=False)["saved_ids"][0] for n in range(4)]
    db.remember(["OPEN: a hand-written handoff."], [None], kind="handoff", scope="project:demo")
    db.forget(ids[0], "replaced by a newer git baton")
    db.forget(ids[1], "branch main is clean and pushed")
    db.forget(ids[2], "handoff resolved")
    assert db.stats()["batons"] == {"open": 1, "closed": 1, "replaced": 1, "dismissed": 1}
