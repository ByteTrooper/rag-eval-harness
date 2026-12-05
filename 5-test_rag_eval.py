import json
from rag_eval import BM25, evaluate, faithfulness, recall_at_k, reciprocal_rank

DATA = json.load(open("sample_data.json"))


def test_bm25_finds_obvious_doc():
    idx = BM25(DATA["corpus"])
    assert idx.search("circuit breaker failing service", 1)[0][0] == "d1"


def test_metrics():
    assert recall_at_k(["a", "b"], ["b"], 2) == 1.0
    assert recall_at_k(["a", "b"], ["b"], 1) == 0.0
    assert reciprocal_rank(["a", "b"], ["b"]) == 0.5
    assert reciprocal_rank(["a"], ["z"]) == 0.0


def test_faithfulness_bounds():
    assert faithfulness("redis expiry", "redis key expiry") == 1.0
    assert faithfulness("unrelated words", "redis key expiry") == 0.0


def test_sample_set_scores_high():
    summary, _ = evaluate(DATA["corpus"], DATA["questions"])
    assert summary["recall@3"] >= 0.85
    assert summary["mrr"] >= 0.8
