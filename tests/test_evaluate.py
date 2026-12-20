"""The citation eval over the sample handbook, run offline with the hashing embedder."""

from app import evaluate
from app.evaluate import cited_pages


def test_cited_pages_reads_the_ways_a_model_writes_a_page():
    assert cited_pages("[source: handbook.pdf, page 3]") == [3]
    assert cited_pages("See pages 2 and 7, and p. 4.") == [2, 7, 4]
    assert cited_pages("Page 3 says so, as does page 3 again.") == [3]
    assert cited_pages("No citation here.") == []


def test_every_case_points_at_a_real_page():
    pdf, cases = evaluate.load_cases()
    from app.ingest import read_pages

    total, _ = read_pages(pdf)
    assert len(cases) >= 10
    assert all(1 <= case["page"] <= total for case in cases)


def test_offline_retrieval_eval_runs_and_keeps_its_floor():
    """A floor, set a little under what was measured, so a change that makes
    retrieval worse shows up as a failing test rather than a quieter README."""
    results = evaluate.run(k=3, embedder="hashing")
    scores = evaluate.summary(results, k=3)

    assert scores["cases"] == len(evaluate.load_cases()[1])
    assert scores["hit@3"] >= 0.6
