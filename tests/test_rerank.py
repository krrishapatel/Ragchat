"""The BM25 re-ranking step, on its own and wired into retrieval."""

from app import evaluate
from app.config import settings
from app.ingest import ingest_pdf
from app.query import retrieve
from app.rerank import bm25_scores, rerank, tokenize
from tests.conftest import write_pdf


def test_tokenize_drops_stopwords_and_plural_s():
    assert tokenize("Why are the Spigots drained?") == ["spigot", "drained"]
    assert tokenize("grass") == ["grass"]


def test_bm25_prefers_the_document_with_the_rare_word():
    scores = bm25_scores(
        "spigot drained",
        ["water the beds in the morning", "the spigots are drained in november"],
    )
    assert scores[1] > scores[0] == 0.0


def test_weight_zero_keeps_the_vector_order():
    docs = ["alpha", "beta", "gamma"]
    metas = [{"page": 1}, {"page": 2}, {"page": 3}]
    _, got = rerank("gamma", docs, metas, distances=[0.1, 0.2, 0.3], k=3, weight=0)
    assert [m["page"] for m in got] == [1, 2, 3]


def test_a_strong_word_match_can_overtake_a_closer_vector():
    docs = ["about watering in general", "spigots drained in november", "apples"]
    metas = [{"page": 2}, {"page": 7}, {"page": 6}]
    _, got = rerank(
        "why are the spigots drained", docs, metas, distances=[0.3, 0.32, 0.6], k=1
    )
    assert got == [{"page": 7}]


def test_rerank_keeps_k_and_is_off_by_default(tmp_path):
    pages = [f"page {n} talks about topic{n} and nothing else" for n in range(1, 9)]
    ingest_pdf(write_pdf(tmp_path / "many.pdf", pages))

    assert settings.rerank is False
    plain, _ = retrieve("topic3", k=2)
    reranked, metas = retrieve("topic3", k=2, rerank=True)

    assert len(plain) == len(reranked) == 2
    assert metas[0]["page"] == 3


def test_rerank_does_not_lower_the_offline_eval():
    before = evaluate.summary(evaluate.run(k=3, embedder="hashing"), k=3)
    after = evaluate.summary(evaluate.run(k=3, embedder="hashing", rerank=True), k=3)
    assert after["hit@1"] >= before["hit@1"]
    assert after["hit@3"] >= before["hit@3"]
