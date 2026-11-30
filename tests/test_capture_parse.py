import json

import pytest

import capture
from capture import MAX_CANDIDATES, parse_candidates


def test_parse_candidates_accepts_object_list_and_fenced_json():
    assert parse_candidates('{"facts": ["a", "b"]}') == ["a", "b"]
    assert parse_candidates('```json\n["a", {"fact": "b"}, 3, "", "a"]\n```') == ["a", "b"]
    assert parse_candidates("Sure! Here you go: [\"x\"] hope it helps") == ["x"]
    many = json.dumps([f"fact {i}" for i in range(MAX_CANDIDATES + 5)])
    assert len(parse_candidates(many)) == MAX_CANDIDATES


@pytest.mark.parametrize("raw", ["not json at all", '{"facts": "nope"}', "", None, "[1, 2, 3]"])
def test_parse_candidates_rejects_unusable_output(raw):
    with pytest.raises(capture.ExtractError):
        parse_candidates(raw)


def test_parse_candidates_allows_an_empty_list():
    assert parse_candidates('{"facts": []}') == []
