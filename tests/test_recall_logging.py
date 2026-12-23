import asyncio
import re
import time
from pathlib import Path

import httpx
import pytest
from httpx import ASGITransport

import server
from embedder import EmbeddingError
from reranker import RerankError, RerankerClient
from usage import LoggedDatabase

AUTH = {"Authorization": "Bearer replace-with-a-long-random-token-for-claude-code"}
CANDIDATES = 12
KEEP = 3


class PicksLast(RerankerClient):
    """A reranker that prefers the last candidates, so the logged rows differ from the fused top-k."""

    def __init__(self, fail: bool = False):
        super().__init__(api_key="test")
        self.fail = fail

    async def rerank(self, query, documents):
        if self.fail:
            raise RerankError("down")
        return [(i, 1.0 - n / 100) for n, i in enumerate(reversed(range(len(documents))))]


@pytest.fixture
def db(tmp_path, monkeypatch):
    real = LoggedDatabase(tmp_path / "log.db")
    real.remember([f"Deploy note {i}: copy server.py to the homeserver." for i in range(CANDIDATES)],
                  [None] * CANDIDATES, scope="project:memory-core")
    monkeypatch.setattr(server, "db", real)

    async def down(query: str):
        raise EmbeddingError("down")
    monkeypatch.setattr(server.embedder, "embed_query", down)
    return real


async def recall(k: int, source: str = "rest") -> dict:
    async with httpx.AsyncClient(transport=ASGITransport(app=server.app), base_url="http://test") as client:
        resp = await client.post("/api/v1/recall", headers={**AUTH, "X-Memory-Source": source},
                                 json={"query": "deploy homeserver", "scope": "project:memory-core", "k": k})
    assert resp.status_code == 200
    return resp.json()


def only_recall_event(db) -> dict:
    events = db.events(type_="recall")["items"]
    assert len(events) == 1
    return events[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("fail", [False, True])
async def test_reranked_recall_logs_what_the_caller_received(db, monkeypatch, fail):
    monkeypatch.setattr(server, "reranker", PicksLast(fail=fail))
    body = await recall(KEEP)
    returned = body["results"]
    event = only_recall_event(db)
    assert len(returned) == KEEP
    assert event["k"] == KEEP
    assert event["result_ids"] == [r["id"] for r in returned]
    assert event["served_chars"] == sum(len(r["content"]) for r in returned)


class Slow(PicksLast):
    async def rerank(self, query, documents):
        await asyncio.sleep(0.3)
        return await super().rerank(query, documents)


@pytest.mark.asyncio
@pytest.mark.parametrize("source, reranked", [("hook", False), ("rest", True)])
async def test_only_hook_recalls_stop_waiting_for_a_slow_reranker(db, monkeypatch, source, reranked):
    monkeypatch.setattr(server, "HOOK_RECALL_BUDGET", 0.05)
    slow = Slow()
    monkeypatch.setattr(server, "reranker", slow)
    results = (await recall(KEEP, source))["results"]
    assert len(results) == KEEP
    assert all(("rerank_score" in r) == reranked for r in results)
    assert only_recall_event(db)["result_ids"] == [r["id"] for r in results]
    assert slow.enabled


@pytest.mark.asyncio
@pytest.mark.parametrize("fair, enabled", [(0.01, False), (1.5, True)])
async def test_a_reranker_that_hangs_through_a_fair_wait_is_paused(monkeypatch, fair, enabled):
    async def hang(request):
        await asyncio.sleep(5)

    client = RerankerClient(endpoint="http://rerank", api_key="k", transport=httpx.MockTransport(hang))
    monkeypatch.setattr(server, "reranker", client)
    monkeypatch.setattr(server, "RERANK_FAIR_SECONDS", fair)
    for _ in range(2):
        with pytest.raises(RerankError):
            await server.rerank_before(time.perf_counter() + 0.05, "q", ["d"])
    assert client.enabled is enabled


def test_hook_budget_ends_before_the_hook_gives_up():
    source = (Path(server.__file__).parent / "hooks" / "prompt_recall.py").read_text()
    hook_timeout = float(re.search(r"^REQUEST_TIMEOUT = ([\d.]+)", source, re.M).group(1))
    assert server.HOOK_RECALL_BUDGET < hook_timeout


@pytest.mark.asyncio
async def test_recall_include_global_false_excludes_global_rows_and_baseline(db, monkeypatch):
    monkeypatch.setattr(server.reranker, "api_key", "")
    global_fact = "Global deploy note for homeserver."
    db.remember([global_fact], [None], scope="global")
    async with httpx.AsyncClient(transport=ASGITransport(app=server.app), base_url="http://test") as client:
        with_global = (await client.post("/api/v1/recall", headers=AUTH, json={
            "query": "deploy homeserver", "scope": "project:memory-core", "k": 20,
        })).json()["results"]
        repo_only = (await client.post("/api/v1/recall", headers=AUTH, json={
            "query": "deploy homeserver", "scope": "project:memory-core", "k": 20, "include_global": False,
        })).json()["results"]
    assert any(r["scope"] == "global" for r in with_global)
    assert repo_only and all(r["scope"] == "project:memory-core" for r in repo_only)
    events = db.events(type_="recall")["items"]
    assert events[0]["baseline_chars"] == events[1]["baseline_chars"] - len(global_fact)
