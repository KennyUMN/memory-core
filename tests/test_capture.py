import json
import math
import random
from typing import Any, Callable, Dict, List

import httpx
import pytest
from httpx import ASGITransport

import capture
import server
from capture import ExtractorClient
from embedder import EmbeddingError
from reranker import RerankerClient
from usage import LoggedDatabase

pytestmark = pytest.mark.asyncio

AUTH = {"Authorization": "Bearer replace-with-a-long-random-token-for-claude-code"}
SCOPE = "project:demo"
SECRET = "ghp_" + "a1B2c3D4e5" * 3 + "f6G7h8"  # matches the GitHub token redaction pattern


def unit_vector(seed: int, dim: int = 1024) -> List[float]:
    rng = random.Random(seed)
    v = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    norm = math.sqrt(math.sumprod(v, v))
    return [x / norm for x in v]


def llm_transport(content: Any, seen: List[Dict[str, Any]], status: int = 200) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(status, json={"choices": [{"message": {"content": content}}]})
    return httpx.MockTransport(handler)


def facts_reply(facts: List[str]) -> str:
    return json.dumps({"facts": facts})


@pytest.fixture
def real_db(tmp_path, monkeypatch):
    db = LoggedDatabase(tmp_path / "capture.db")
    capture.ensure_schema(db)
    monkeypatch.setattr(server, "db", db)
    monkeypatch.setattr(server, "reranker", RerankerClient(api_key=""))
    return db


def use_llm(monkeypatch, content: Any, seen: List[Dict[str, Any]], status: int = 200) -> None:
    monkeypatch.setattr(server, "extractor", ExtractorClient(api_key="k", transport=llm_transport(content, seen, status)))


def use_embedder(monkeypatch, vector_for: Callable[[str], List[float]]) -> None:
    async def embed(texts: List[str]) -> List[List[float]]:
        return [vector_for(t) for t in texts]
    monkeypatch.setattr(server.embedder, "embed_passages", embed)


def embedder_down(monkeypatch) -> None:
    async def embed(texts: List[str]) -> List[List[float]]:
        raise EmbeddingError("down")
    monkeypatch.setattr(server.embedder, "embed_passages", embed)
    async def embed_query(query: str) -> List[float]:
        raise EmbeddingError("down")
    monkeypatch.setattr(server.embedder, "embed_query", embed_query)


async def call(method: str, path: str, body: Any = None) -> httpx.Response:
    async with httpx.AsyncClient(transport=ASGITransport(app=server.app), base_url="http://test") as client:
        return await client.request(method, path, headers=AUTH, json=body)


async def propose(text: str = "we decided things", session_id: str = "s-1") -> httpx.Response:
    return await call("POST", "/api/v1/propose", {"scope": SCOPE, "text": text, "session_id": session_id})


# ---------- propose ----------

async def test_propose_without_key_returns_503(real_db, monkeypatch):
    monkeypatch.setattr(server, "extractor", ExtractorClient(api_key=""))
    r = await propose()
    assert r.status_code == 503
    assert "OPENROUTER_API_KEY" in r.json()["detail"]


async def test_propose_redacts_before_the_llm_call_and_before_storing(real_db, monkeypatch):
    seen: List[Dict[str, Any]] = []
    use_llm(monkeypatch, facts_reply([f"The deploy token is {SECRET}", "Port 8420 serves the API."]), seen)
    use_embedder(monkeypatch, lambda t: unit_vector(len(t)))
    r = await propose(f"user pasted {SECRET} while debugging")
    assert r.status_code == 200, r.text
    sent = json.dumps(seen[0])
    assert SECRET not in sent and "[REDACTED_SECRET]" in sent
    stored = capture.list_proposals(real_db, status="pending", scope=SCOPE)
    assert len(stored) == 2
    assert all(SECRET not in p["content"] for p in stored)
    assert stored[0]["source"]["session_id"] == "s-1"


async def test_propose_with_malformed_llm_output_returns_502_and_stores_nothing(real_db, monkeypatch):
    use_llm(monkeypatch, "I could not find anything, sorry.", [])
    use_embedder(monkeypatch, lambda t: unit_vector(1))
    r = await propose()
    assert r.status_code == 502
    assert capture.list_proposals(real_db, status="pending") == []


async def test_propose_when_llm_api_fails_returns_502(real_db, monkeypatch):
    use_llm(monkeypatch, "x", [], status=500)
    r = await propose()
    assert r.status_code == 502


async def test_propose_rejects_oversized_digest(real_db, monkeypatch):
    use_llm(monkeypatch, facts_reply([]), [])
    r = await propose("x" * (capture.MAX_DIGEST_CHARS + 1))
    assert r.status_code == 422


async def test_propose_drops_candidates_that_already_exist(real_db, monkeypatch):
    known = unit_vector(7)
    real_db.remember(facts=["Backups run nightly at 03:00."], embeddings=[known], scope=SCOPE)
    real_db.remember(facts=["Old row without an embedding."], embeddings=[None], scope=SCOPE)
    use_llm(monkeypatch, facts_reply(["Backups happen every night at 3am.", "Old row without an embedding.",
                                      "The reranker uses qwen3.", "The reranker uses qwen3."]), [])
    use_embedder(monkeypatch, lambda t: known if t.startswith("Backups") else unit_vector(len(t)))
    r = await propose()
    body = r.json()
    assert [p["content"] for p in body["created"]] == ["The reranker uses qwen3."]
    assert len(body["duplicates"]) == 2


async def test_propose_dedups_by_exact_match_when_embedder_is_down(real_db, monkeypatch):
    real_db.remember(facts=["Backups run nightly at 03:00."], embeddings=[unit_vector(7)], scope=SCOPE)
    use_llm(monkeypatch, facts_reply(["backups run nightly at 03:00.", "A brand new fact."]), [])
    embedder_down(monkeypatch)
    r = await propose()
    assert r.status_code == 200, r.text
    assert [p["content"] for p in r.json()["created"]] == ["A brand new fact."]


async def test_propose_skips_facts_already_pending(real_db, monkeypatch):
    use_llm(monkeypatch, facts_reply(["Same fact twice."]), [])
    use_embedder(monkeypatch, lambda t: unit_vector(len(t)))
    await propose()
    r = await propose()
    assert r.json()["created"] == []
    assert len(capture.list_proposals(real_db, status="pending", scope=SCOPE)) == 1


def with_cosine(anchor: List[float], cos: float, seed: int) -> List[float]:
    """A unit vector whose cosine similarity to the unit vector `anchor` is exactly `cos`."""
    other = unit_vector(seed)
    dot = math.sumprod(other, anchor)
    orth = [o - dot * a for o, a in zip(other, anchor)]
    norm = math.sqrt(math.sumprod(orth, orth))
    return [cos * a + math.sqrt(1 - cos * cos) * o / norm for a, o in zip(anchor, orth)]


async def test_propose_skips_reworded_repeats_of_pending_proposals(real_db, monkeypatch):
    first = "The capture hook gives up after 8 seconds."
    reworded = "The SessionEnd hook times out at 8s while extraction can take 45s."
    anchor = unit_vector(11)
    vectors = {first: anchor, reworded: with_cosine(anchor, 0.87, 12)}
    use_embedder(monkeypatch, lambda t: vectors.get(t, unit_vector(len(t))))
    use_llm(monkeypatch, facts_reply([first]), [])
    pid = (await propose()).json()["created"][0]["id"]

    use_llm(monkeypatch, facts_reply([reworded, "A brand new fact about backups."]), [])
    body = (await propose(session_id="s-2")).json()
    assert [p["content"] for p in body["created"]] == ["A brand new fact about backups."]
    [dupe] = body["duplicates"]
    assert dupe["reason"] == "similar_pending" and dupe["proposal_id"] == pid
    assert dupe["similarity"] == pytest.approx(0.87, abs=1e-3)
    assert len(capture.list_proposals(real_db, status="pending", scope=SCOPE)) == 2


async def test_pending_bar_is_lower_than_the_stored_memory_bar(real_db, monkeypatch):
    anchor = unit_vector(21)
    real_db.remember(facts=["Backups run nightly at 03:00."], embeddings=[anchor], scope=SCOPE)
    use_llm(monkeypatch, facts_reply(["Backups happen every night, around three."]), [])
    use_embedder(monkeypatch, lambda t: with_cosine(anchor, 0.87, 22))
    body = (await propose()).json()
    assert body["duplicates"] == [] and len(body["created"]) == 1


async def test_pending_dedup_ignores_other_scopes_and_decided_proposals(real_db, monkeypatch):
    fact = "Port 8420 serves the API."
    use_embedder(monkeypatch, lambda t: unit_vector(5))
    capture.add_proposals(real_db, "project:other", [fact], {}, "tester")
    rejected = capture.add_proposals(real_db, SCOPE, ["Port 8420 serves the REST API."], {}, "tester")[0]["id"]
    capture.decide(real_db, rejected, "rejected")
    use_llm(monkeypatch, facts_reply([fact]), [])
    body = (await propose()).json()
    assert [p["content"] for p in body["created"]] == [fact]


# ---------- review ----------

async def seed_proposal(monkeypatch, fact: str = "Port 8420 serves the API.") -> int:
    use_llm(monkeypatch, facts_reply([fact]), [])
    use_embedder(monkeypatch, lambda t: unit_vector(len(t)))
    r = await propose()
    return r.json()["created"][0]["id"]


async def test_list_proposals_filters_by_status_and_scope(real_db, monkeypatch):
    pid = await seed_proposal(monkeypatch)
    r = await call("GET", f"/api/v1/proposals?status=pending&scope={SCOPE}")
    assert [p["id"] for p in r.json()["items"]] == [pid]
    r = await call("GET", "/api/v1/proposals?status=pending&scope=project:other")
    assert r.json()["items"] == []
    r = await call("GET", "/api/v1/proposals?status=bogus")
    assert r.status_code == 422


async def test_approve_creates_memory_and_links_it(real_db, monkeypatch):
    pid = await seed_proposal(monkeypatch)
    r = await call("POST", f"/api/v1/proposals/{pid}/approve", {})
    assert r.status_code == 200, r.text
    mem_id = r.json()["memory_id"]
    prop = capture.get_proposal(real_db, pid)
    assert prop["status"] == "approved" and prop["memory_id"] == mem_id and prop["decided_at"]
    detail = real_db.memory_detail(mem_id)
    assert detail["content"] == "Port 8420 serves the API."
    assert detail["scope"] == SCOPE
    source = detail["source"] if isinstance(detail["source"], dict) else json.loads(detail["source"])
    assert source["proposal_id"] == pid and source["session_id"] == "s-1"


async def test_approve_with_edited_content_saves_the_edit(real_db, monkeypatch):
    pid = await seed_proposal(monkeypatch)
    r = await call("POST", f"/api/v1/proposals/{pid}/approve", {"content": f"Port 8421 now, key {SECRET}"})
    detail = real_db.memory_detail(r.json()["memory_id"])
    assert detail["content"].startswith("Port 8421 now") and SECRET not in detail["content"]


async def test_double_approve_returns_409(real_db, monkeypatch):
    pid = await seed_proposal(monkeypatch)
    assert (await call("POST", f"/api/v1/proposals/{pid}/approve", {})).status_code == 200
    assert (await call("POST", f"/api/v1/proposals/{pid}/approve", {})).status_code == 409
    assert (await call("POST", f"/api/v1/proposals/{pid}/reject")).status_code == 409


async def test_approve_unknown_proposal_returns_404(real_db, monkeypatch):
    assert (await call("POST", "/api/v1/proposals/999/approve", {})).status_code == 404


async def test_reject_marks_proposal_and_saves_nothing(real_db, monkeypatch):
    pid = await seed_proposal(monkeypatch)
    r = await call("POST", f"/api/v1/proposals/{pid}/reject")
    assert r.status_code == 200
    prop = capture.get_proposal(real_db, pid)
    assert prop["status"] == "rejected" and prop["memory_id"] is None
    assert real_db.stats()["active"] == 0
    assert (await call("POST", f"/api/v1/proposals/{pid}/approve", {})).status_code == 409


async def test_approve_rolls_back_to_pending_when_remember_fails(real_db, monkeypatch):
    pid = await seed_proposal(monkeypatch)
    def broken(**kwargs):
        raise RuntimeError("disk full")
    monkeypatch.setattr(real_db, "remember", broken)
    with pytest.raises(RuntimeError):
        await call("POST", f"/api/v1/proposals/{pid}/approve", {})
    assert capture.get_proposal(real_db, pid)["status"] == "pending"


async def test_proposals_never_appear_in_recall_or_browse(real_db, monkeypatch):
    mem_id = real_db.remember(facts=["Reviewed note: zanzibarquux is the capture codename."],
                              embeddings=[None], scope=SCOPE)["saved_ids"][0]
    await seed_proposal(monkeypatch, "The zanzibarquux flag gates auto-capture.")
    embedder_down(monkeypatch)
    r = await call("POST", "/api/v1/recall", {"query": "zanzibarquux", "scope": "all"})
    assert [m["id"] for m in r.json()["results"]] == [mem_id]
    r = await call("GET", "/api/v1/browse?state=all")
    assert [m["id"] for m in r.json()["items"]] == [mem_id]
    assert "gates auto-capture" not in json.dumps(r.json())
