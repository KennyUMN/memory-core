import asyncio

import eval_recall as ev


def test_fused_scores_are_rrf_with_the_production_weights():
    scores = ev.fused_scores({1: 1, 2: 2}, {1: 2, 2: 1}, 2.0, 1.0)
    assert scores[1] > scores[2] > 0


def test_blend_order_at_weight_zero_is_pure_rerank_at_one_it_pulls_toward_rrf():
    rrf = {1: 0.049, 2: 0.010}  # share diff 0.796 > 0.40 relevance gap at weight 1
    ranked = [(2, 0.90), (1, 0.50)]
    assert ev.blend_order(rrf, ranked, 0.0) == [2, 1]
    assert ev.blend_order(rrf, ranked, 1.0) == [1, 2]


def test_blend_order_matches_the_production_formula():
    # relevance + weight * (rrf / top rrf), candidates in RRF order
    rrf = {1: 0.014, 2: 0.012}
    assert ev.blend_order(rrf, [(2, 0.502), (1, 0.500)], 0.05) == [1, 2]
    assert ev.blend_order(rrf, [(2, 0.95), (1, 0.40)], 0.05) == [2, 1]


async def _fake_rerank(query, documents):
    return [(1, 0.9), (0, 0.1)]


def test_rerank_variants_rank_gold_first_but_blend_can_flip_it():
    # Gold id 1 sits second in pure relevance (0.1 vs 0.9) but first in RRF;
    # at weight 2.0 the blend flips it to the top (share diff 0.796 * 2 > 0.8 gap).
    content = {1: "gold needle fact", 2: "other fact"}
    rrf_scores = {1: 0.049, 2: 0.010}
    gold = {1}

    async def run():
        return await ev.rank_with_rerank("q", content, rrf_scores, gold, _fake_rerank)

    variants = asyncio.run(run())  # gold rank per variant, 1-based
    assert variants["rerank"] == 2             # pure relevance: gold second
    assert variants["blend_w0.05"] == 2        # 0.05 cannot overcome a 0.8 gap
    assert variants["blend_w2"] == 1           # 2.0 flips gold to the top


def test_rerank_variants_empty_without_reranker():
    variants = asyncio.run(ev.rank_with_rerank("q", {1: "x"}, {1: 0.01}, {1}, None))
    assert variants == {}
