"""Retrieval and the prompt: what the model is shown, and what is cited back."""

from unittest.mock import MagicMock, patch

from app.ingest import ingest_pdf
from app.query import NOTHING_INGESTED, query_documents


class RecordingLLM:
    """Stands in for ChatOllama and keeps whatever it was asked."""

    def __init__(self, answer="an answer"):
        self.answer = answer
        self.messages = None

    def invoke(self, messages):
        self.messages = messages
        return MagicMock(content=self.answer)

    @property
    def system_prompt(self):
        return dict(self.messages)["system"]


def ask(question, answer="an answer"):
    llm = RecordingLLM(answer)
    with patch("app.query.ChatOllama", return_value=llm):
        return query_documents(question), llm


def test_the_context_names_the_source_and_page_of_every_excerpt(paper_pdf):
    """The prompt orders the model to cite. It used to give it nothing to cite.

    The context was the chunk texts joined with `---` and no filename or page
    number anywhere in it, so any citation appearing inside the answer text was
    invented. The `sources` list was always right, because it is built from the
    metadata; it was the prose that could not be.
    """
    ingest_pdf(paper_pdf)

    _, llm = ask("what is the main conclusion")

    assert "[source: paper.pdf, page 3]" in llm.system_prompt
    assert "PAGE THREE" in llm.system_prompt


def test_every_excerpt_shown_is_labelled(paper_pdf):
    ingest_pdf(paper_pdf)

    _, llm = ask("what is the main conclusion")

    excerpts = llm.system_prompt.split("Context:\n", 1)[1].split("\n\n---\n\n")
    assert excerpts
    for excerpt in excerpts:
        assert excerpt.startswith("[source: paper.pdf, page ")


def test_sources_come_back_with_one_based_pages(paper_pdf):
    ingest_pdf(paper_pdf)

    result, _ = ask("what is the main conclusion")

    assert result["sources"][0] == {
        "filename": "paper.pdf",
        "page": 3,
        "snippet": "PAGE THREE the main conclusion is that the approach works",
    }
    assert all(source["page"] >= 1 for source in result["sources"])


def test_a_page_matched_twice_is_listed_once(tmp_path):
    """Deduplicating on the whole record, snippet included, only ever collapsed
    byte-identical chunks, so one page could be cited several times over."""
    from tests.conftest import write_pdf

    # One page, long enough to become several chunks, each mentioning the
    # conclusion in different words so the chunks are not byte-identical.
    page = " ".join(
        f"the conclusion in section {n} " + f"supporting sentence {n} " * 40
        for n in range(6)
    )
    ingest_pdf(write_pdf(tmp_path / "long.pdf", [page]))

    result, _ = ask("what is the conclusion")

    assert len(result["sources"]) == 1

    pages = [(source["filename"], source["page"]) for source in result["sources"]]
    assert pages == [("long.pdf", 1)]


def test_an_empty_store_answers_without_calling_the_model():
    result, llm = ask("anything at all")

    assert result == {"answer": NOTHING_INGESTED, "sources": []}
    assert llm.messages is None


def test_the_answer_is_returned_verbatim(paper_pdf):
    ingest_pdf(paper_pdf)

    result, _ = ask("what is the method", answer="It was careful (paper.pdf, page 2).")

    assert result["answer"] == "It was careful (paper.pdf, page 2)."
