from unittest.mock import MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient
from ollama import ResponseError

from app.api import app
from app.config import settings
from app.ingest import list_documents
from tests.conftest import write_pdf


@pytest.fixture
async def client():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


def upload(pdf_path, filename=None):
    return {
        "file": (
            filename or pdf_path.name,
            pdf_path.read_bytes(),
            "application/pdf",
        )
    }


async def test_demo_page(client):
    resp = await client.get("/demo")
    assert resp.status_code == 200
    assert "ragchat" in resp.text
    assert settings.ollama_model in resp.text
    assert "{{MODEL}}" not in resp.text


async def test_root_redirects_to_demo(client):
    resp = await client.get("/")
    assert resp.status_code == 307
    assert resp.headers["location"] == "/demo"


async def test_missing_model_names_the_pull_command(client, tmp_path):
    pdf = write_pdf(tmp_path / "doc.pdf", ["Some text on a page."])
    err = ResponseError('model "nomic-embed-text" not found, try pulling it first', 404)
    with patch("app.api.ingest_pdf", side_effect=err):
        resp = await client.post("/ingest", files=upload(pdf))
    assert resp.status_code == 503
    assert "ollama pull nomic-embed-text" in resp.json()["detail"]


async def test_query_with_missing_chat_model(client):
    err = ResponseError('model "llama3.2" not found, try pulling it first', 404)
    with patch("app.api.query_documents", side_effect=err):
        resp = await client.post("/query", json={"question": "anything?"})
    assert resp.status_code == 503
    assert "ollama pull llama3.2" in resp.json()["detail"]


async def test_other_ollama_errors_pass_through(client):
    err = ResponseError("something else broke", 500)
    with patch("app.api.query_documents", side_effect=err):
        resp = await client.post("/query", json={"question": "anything?"})
    assert resp.status_code == 502
    assert "something else broke" in resp.json()["detail"]


async def test_ollama_not_running(client):
    with patch("app.api.query_documents", side_effect=ConnectionError("refused")):
        resp = await client.post("/query", json={"question": "anything?"})
    assert resp.status_code == 503
    assert "ollama serve" in resp.json()["detail"]


async def test_health(client):
    resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


async def test_ingest_rejects_non_pdf(client):
    resp = await client.post(
        "/ingest",
        files={"file": ("test.txt", b"hello", "text/plain")},
    )
    assert resp.status_code == 400
    assert "PDF" in resp.json()["detail"]


async def test_query_rejects_empty_question(client):
    resp = await client.post("/query", json={"question": ""})
    assert resp.status_code == 400


async def test_query_returns_answer(client):
    mock_result = {
        "answer": "The answer is 42.",
        "sources": [{"filename": "test.pdf", "page": 1, "snippet": "..."}],
    }
    with patch("app.api.query_documents", return_value=mock_result):
        resp = await client.post("/query", json={"question": "What is the answer?"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["answer"] == "The answer is 42."
    assert len(data["sources"]) == 1


async def test_an_upload_is_stored_under_the_name_it_was_uploaded_with(
    client, paper_pdf
):
    """This test used to mock `ingest_pdf` and then assert the mock's own filename.

    The real path writes the upload to a temp file, and the temp file's name was
    what got stored and cited, so the response really said
    `{"filename": "tmpp62culv6.pdf"}` while the test said it said "test.pdf".
    """
    resp = await client.post("/ingest", files=upload(paper_pdf))

    assert resp.status_code == 200
    assert resp.json() == {"filename": "paper.pdf", "chunks": 3, "pages": 3}
    assert list_documents() == [{"filename": "paper.pdf", "chunks": 3}]


async def test_a_path_in_the_upload_filename_is_stripped(client, paper_pdf):
    """The filename is chosen by the client and is used in chunk ids and lookups."""
    resp = await client.post("/ingest", files=upload(paper_pdf, "../../etc/paper.pdf"))

    assert resp.status_code == 200
    assert resp.json()["filename"] == "paper.pdf"


async def test_a_second_upload_of_the_same_document_does_not_duplicate_it(
    client, paper_pdf
):
    """Each upload landed in a differently named temp file, so nothing collided
    and the same document went in again in full, filling retrieval with copies."""
    await client.post("/ingest", files=upload(paper_pdf))
    await client.post("/ingest", files=upload(paper_pdf))

    assert list_documents() == [{"filename": "paper.pdf", "chunks": 3}]


async def test_a_scan_is_refused_with_an_explanation(client, scanned_pdf):
    resp = await client.post("/ingest", files=upload(scanned_pdf))

    assert resp.status_code == 422
    assert "OCR" in resp.json()["detail"]


async def test_something_that_is_not_a_pdf_at_all(client, tmp_path):
    not_a_pdf = tmp_path / "broken.pdf"
    not_a_pdf.write_bytes(b"%PDF-fake")

    resp = await client.post("/ingest", files=upload(not_a_pdf))

    assert resp.status_code == 400
    assert "broken.pdf" in resp.json()["detail"]


async def test_an_oversized_upload_is_rejected(client, monkeypatch, tmp_path):
    """The body used to be read whole into memory with no limit at all."""
    monkeypatch.setattr(settings, "max_file_size_mb", 1)
    big = write_pdf(tmp_path / "big.pdf", ["padding " * 200_000])

    resp = await client.post("/ingest", files=upload(big))

    assert resp.status_code == 413
    assert list_documents() == []


async def test_documents_can_be_listed_and_removed(client, paper_pdf, tmp_path):
    await client.post("/ingest", files=upload(paper_pdf))
    await client.post("/ingest", files=upload(write_pdf(tmp_path / "other.pdf", ["x"])))

    resp = await client.get("/documents")
    assert resp.status_code == 200
    assert [doc["filename"] for doc in resp.json()] == ["other.pdf", "paper.pdf"]

    resp = await client.delete("/documents/paper.pdf")
    assert resp.status_code == 200
    assert resp.json() == {"filename": "paper.pdf", "chunks_removed": 3}

    resp = await client.get("/documents")
    assert [doc["filename"] for doc in resp.json()] == ["other.pdf"]


async def test_removing_a_document_that_is_not_there_is_a_404(client):
    resp = await client.delete("/documents/nothing.pdf")

    assert resp.status_code == 404


async def test_a_query_over_an_uploaded_document_cites_it(client, paper_pdf):
    """End to end, with only the model and the embedder stubbed."""
    await client.post("/ingest", files=upload(paper_pdf))

    llm = MagicMock()
    llm.invoke.return_value = MagicMock(content="The approach works.")
    with patch("app.query.ChatOllama", return_value=llm):
        resp = await client.post("/query", json={"question": "does the approach work"})

    assert resp.status_code == 200
    sources = resp.json()["sources"]
    assert sources[0]["filename"] == "paper.pdf"
    assert sources[0]["page"] in (1, 2, 3)
