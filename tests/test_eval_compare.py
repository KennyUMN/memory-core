import json

import httpx

import eval_compare as ec
from database import MemoryDatabase

CORPUS = [{"id": 1, "kind": "fact", "scope": "global", "content": "memory-core runs on port 8420", "valid_from": "2026-12-01"},
          {"id": 2, "kind": "fact", "scope": "global", "content": "the dashboard lives at /dashboard", "valid_from": "2026-12-02"}]


def test_export_skips_retired_and_bulk_kinds(tmp_path):
    db = MemoryDatabase(tmp_path / "c.db")
    keep = db.remember(["memory-core runs on port 8420"], [None])["saved_ids"][0]
    gone = db.remember(["old port 8000"], [None])["saved_ids"][0]
    db.forget(gone, "wrong")
    db.remember(["skill: seo | rank pages"], [None], kind="skill", scope="skills-archive")
    assert [m["id"] for m in ec.export_corpus(tmp_path / "c.db", ec.DEFAULT_EXCLUDED_KINDS)] == [keep]
    assert len(ec.export_corpus(tmp_path / "c.db", [])) == 2


def test_hindsight_results_map_back_to_memory_ids_in_order_without_repeats():
    def handler(request):
        assert request.url.path == "/v1/default/banks/b/memories/recall"
        return httpx.Response(200, json={"results": [
            {"id": "f1", "text": "x", "document_id": "mc-2"}, {"id": "f2", "text": "y", "document_id": "mc-2"},
            {"id": "f3", "text": "z", "document_id": None}, {"id": "f4", "text": "w", "document_id": "mc-1"}]})
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert ec.hindsight_search(client, "http://hs", "b")("port", 10) == [2, 1]


def test_score_ranks_each_system_by_its_first_gold_memory():
    cases = [("which port", ec.gold_ids(CORPUS, "port 8420")), ("dashboard url", ec.gold_ids(CORPUS, "/dashboard"))]
    answers = {"which port": [2, 1], "dashboard url": [2]}
    s = ec.score(lambda q, k: answers[q], cases, 10)
    assert s["hit@1"] == 0.5 and s["hit@5"] == 1.0 and s["mrr"] == 0.75


def test_load_hindsight_retains_in_batches_with_memory_ids_as_documents():
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"success": True})
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert ec.load_hindsight(client, "http://hs", "b", CORPUS, batch=1) == 2
    assert [b["items"][0]["document_id"] for b in sent] == ["mc-1", "mc-2"]
    assert sent[0]["items"][0]["context"] == "global" and sent[0]["async"] is False


def test_memory_id_of_rejects_foreign_document_ids():
    assert ec.memory_id_of("mc-12") == 12
    assert ec.memory_id_of("doc-12") is None and ec.memory_id_of("mc-x") is None and ec.memory_id_of(None) is None


def test_observations_count_as_the_memories_their_source_facts_came_from():
    body = {"results": [{"id": "o1", "text": "user prefers port 8420", "type": "observation",
                         "document_id": None, "source_fact_ids": ["f9", "f8"]},
                        {"id": "f7", "text": "dashboard", "document_id": "mc-2"}],
            "source_facts": {"f9": {"id": "f9", "text": "a", "document_id": "mc-1"},
                             "f8": {"id": "f8", "text": "b", "document_id": "mc-2"}}}
    assert ec.hindsight_ranked(body, 10) == [1, 2]
    assert ec.hindsight_ranked(body, 1) == [1]


def test_memory_core_recalls_are_labeled_as_eval_traffic():
    seen = []

    def handler(request):
        seen.append(request.headers.get("X-Memory-Source"))
        return httpx.Response(200, json={"results": [{"id": 5}]})
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert ec.memory_core_search(client, "http://mc", "t")("q", 3) == [5]
    assert seen == ["eval"]


def test_fetch_corpus_pages_through_browse_and_drops_excluded_kinds():
    rows = [{"id": i, "kind": "skill" if i == 2 else "fact", "scope": "global", "content": f"c{i}",
             "valid_from": "2026-12-01", "hits": 0} for i in range(1, 6)]

    def handler(request):
        off, lim = int(request.url.params["offset"]), int(request.url.params["limit"])
        assert request.url.params["state"] == "active"
        return httpx.Response(200, json={"total": 5, "items": rows[off:off + lim]})
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        corpus = ec.fetch_corpus(client, "http://mc", "t", ec.DEFAULT_EXCLUDED_KINDS, page=2)
    assert [m["id"] for m in corpus] == [1, 3, 4, 5] and "hits" not in corpus[0]


def test_loaded_only_keeps_gold_both_systems_hold_and_drops_empty_cases():
    def handler(request):
        off = int(request.url.params["offset"])
        docs = [{"id": "mc-1", "memory_unit_count": 3}, {"id": "mc-2", "memory_unit_count": 0},
                {"id": "other", "memory_unit_count": 2}]
        return httpx.Response(200, json={"items": docs[off:off + 2], "total": 3})
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        loaded = ec.hindsight_loaded_ids(client, "http://hs", "b", page=2)
    assert loaded == {1}
    assert ec.restrict_to([("a", {1, 3}), ("b", {2})], loaded) == [("a", {1})]
