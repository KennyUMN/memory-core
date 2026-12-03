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


async def recall(k: int) -> dict:
    async with httpx.AsyncClient(transport=ASGITransport(app=server.app), base_url="http://test") as client:
        resp = await client.post("/api/v1/recall", headers=AUTH,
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
