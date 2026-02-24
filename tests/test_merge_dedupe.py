from gateway_a.retrieve import merge_and_dedupe


def test_merge_and_dedupe_combines_sources_and_scores():
    dense = [
        {"chunk_id": "c1", "text": "a", "score": 0.9},
        {"chunk_id": "c2", "text": "b", "score": 0.5},
    ]
    sparse = [
        {"chunk_id": "c2", "text": "b", "score": 7.0},
        {"chunk_id": "c3", "text": "c", "score": 5.0},
    ]
    merged = merge_and_dedupe(dense, sparse, max_items=10)
    ids = [m["chunk_id"] for m in merged]
    assert len(merged) == 3
    assert "c2" in ids
    c2 = [m for m in merged if m["chunk_id"] == "c2"][0]
    assert sorted(c2["hit_sources"]) == ["dense", "sparse"]

