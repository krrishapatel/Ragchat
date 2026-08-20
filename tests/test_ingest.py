"""Ingestion: what gets stored, under what name, and what happens on a re-ingest."""

import pytest
from chromadb.api.types import EmbeddingFunction

from app.ingest import (
    NoExtractableText,
    delete_document,
    get_chroma_client,
    get_or_create_collection,
    ingest_pdf,
    list_documents,
)
from tests.conftest import write_pdf


def stored():
    """Everything in the store, as (id, document, metadata) sorted by id."""
    collection = get_or_create_collection(get_chroma_client())
    got = collection.get(include=["documents", "metadatas"])
    return sorted(zip(got["ids"], got["documents"], got["metadatas"]))


def test_ingest_file_not_found():
    with pytest.raises(FileNotFoundError):
        ingest_pdf("/nonexistent/path.pdf")


def test_the_embedding_function_exists(real_get_embedding_fn):
    """The regression test for an application that could not serve one request.

    `get_embedding_fn` used to call
    `chromadb.utils.embedding_functions.create_langchain_embedding`, which chroma
    1.x does not export. Every ingest and every query raised AttributeError here,
    before any network call, and both test files mocked this away.

    Constructing it needs no Ollama server, so this test is a fair check that the
    name resolves and that what it returns is something chroma will accept as a
    collection's embedding function.
    """
    fn = real_get_embedding_fn()
    assert isinstance(fn, EmbeddingFunction)
    assert callable(fn)


def test_pages_are_numbered_from_one(paper_pdf):
    """pypdf indexes from 0, so citations used to be a page behind the document."""
    ingest_pdf(paper_pdf)

    pages = {metadata["page"]: document for _, document, metadata in stored()}

    assert sorted(pages) == [1, 2, 3]
    assert "PAGE ONE" in pages[1]
    assert "PAGE THREE" in pages[3]


def test_the_source_is_the_given_name_not_the_file_on_disk(tmp_path):
    """The HTTP API ingests from a temp file, so the name has to be passed in.

    Every document uploaded over HTTP used to be stored and cited as the temp
    file's random name, something like tmpp62culv6.pdf.
    """
    on_disk = write_pdf(tmp_path / "tmpp62culv6.pdf", ["some text on the page"])

    result = ingest_pdf(on_disk, source_name="paper.pdf")

    assert result["filename"] == "paper.pdf"
    assert {metadata["source"] for _, _, metadata in stored()} == {"paper.pdf"}


def test_the_reported_page_count_is_the_whole_document(tmp_path):
    """Pages with no text are not stored, but they are still pages."""
    mixed = write_pdf(tmp_path / "mixed.pdf", ["readable text", "", "more text"])

    result = ingest_pdf(mixed)

    assert result["pages"] == 3
    assert {metadata["page"] for _, _, metadata in stored()} == {1, 3}


def test_reingesting_an_edited_document_replaces_it(tmp_path):
    """The one that mattered. Re-ingesting used to be a silent no-op.

    Chunk ids were derived from the filename, and chroma keeps the document
    already stored under an id rather than overwriting it, so a corrected document
    never reached the store: the superseded text stayed and kept being retrieved
    and cited under the same filename.
    """
    first = write_pdf(tmp_path / "report.pdf", ["ORIGINAL a", "ORIGINAL b"])
    ingest_pdf(first)

    revised = write_pdf(tmp_path / "report.pdf", ["REVISED a"])
    result = ingest_pdf(revised)

    documents = [document for _, document, _ in stored()]
    assert result["chunks"] == 1
    assert len(documents) == 1
    assert "REVISED" in documents[0]
    assert not any("ORIGINAL" in document for document in documents)


def test_a_pdf_with_no_text_is_reported_as_such(scanned_pdf):
    """Empty chunks used to reach chroma, which answered with a ValueError about
    non-empty lists rather than anything a caller could act on."""
    with pytest.raises(NoExtractableText, match="OCR"):
        ingest_pdf(scanned_pdf)


def test_documents_do_not_disturb_each_other(tmp_path):
    ingest_pdf(write_pdf(tmp_path / "a.pdf", ["alpha text here"]))
    ingest_pdf(write_pdf(tmp_path / "b.pdf", ["beta text here"]))

    assert list_documents() == [
        {"filename": "a.pdf", "chunks": 1},
        {"filename": "b.pdf", "chunks": 1},
    ]

    assert delete_document("a.pdf") == 1

    assert list_documents() == [{"filename": "b.pdf", "chunks": 1}]


def test_deleting_a_document_that_is_not_there_removes_nothing(tmp_path):
    ingest_pdf(write_pdf(tmp_path / "a.pdf", ["alpha text here"]))

    assert delete_document("never_ingested.pdf") == 0
    assert list_documents() == [{"filename": "a.pdf", "chunks": 1}]


def test_a_long_page_is_split_into_several_chunks_on_the_same_page(tmp_path):
    long_page = write_pdf(tmp_path / "long.pdf", ["word " * 800])

    result = ingest_pdf(long_page)

    assert result["chunks"] > 1
    assert {metadata["page"] for _, _, metadata in stored()} == {1}
