"""PDF ingestion: read the pages, chunk them, store them under a real source name.

Two things this module is careful about, because both used to be wrong:

1. Page numbers are 1-based here, matching what a reader sees printed on the page
   and what a citation in an answer claims. pypdf indexes from 0, so the
   conversion happens once, in `read_pages`, instead of in every place that
   displays a citation.
2. A document is identified by its filename, and re-ingesting one replaces its
   chunks. See `ingest_pdf` for why adding is not enough.
"""

from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.config import settings

COLLECTION_NAME = "documents"


class NoExtractableText(ValueError):
    """Raised for a PDF that yields no text on any page.

    Usually a scan or a photo with no OCR layer. Nothing here does OCR, so there
    is nothing to embed and the caller needs to be told that rather than shown a
    chroma error about empty lists.
    """


def get_embedding_fn() -> embedding_functions.OllamaEmbeddingFunction:
    """Chroma's own Ollama embedding function.

    This used to be `chromadb.utils.embedding_functions.create_langchain_embedding`,
    a name chroma 1.x does not export from that package. Checked against 1.0.0,
    the floor this project declares, and 1.5.9, what a fresh install resolves to:
    neither has it, so every ingest and every query raised AttributeError before
    it ever reached Ollama. Both test files mocked this function out, which is why
    CI stayed green over an application that could not serve a single request.

    The native function calls the same Ollama embed endpoint with the same model,
    and chroma persists its config alongside the collection, so a store reopens
    with the embeddings it was written with.
    """
    return embedding_functions.OllamaEmbeddingFunction(
        url=settings.ollama_base_url,
        model_name=settings.embedding_model,
    )


def get_chroma_client() -> chromadb.ClientAPI:
    return chromadb.PersistentClient(path=settings.chroma_persist_dir)


def get_or_create_collection(
    client: chromadb.ClientAPI, name: str = COLLECTION_NAME
) -> chromadb.Collection:
    return client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
        embedding_function=get_embedding_fn(),
    )


def read_pages(file_path: str | Path) -> tuple[int, list[tuple[int, str]]]:
    """The PDF's page count, and (page_number, text) for the pages that have text.

    Page numbers are 1-based. Pages with no text are dropped rather than stored
    empty, so a document that is half scanned still contributes the readable half,
    and the count is returned separately so the caller can still report how long
    the document was.
    """
    reader = PdfReader(str(file_path))
    pages = [
        (number, (page.extract_text() or "").strip())
        for number, page in enumerate(reader.pages, start=1)
    ]
    return len(pages), [(number, text) for number, text in pages if text]


def ingest_pdf(file_path: str | Path, source_name: str | None = None) -> dict:
    """Chunk a PDF and store it, replacing any earlier copy of the same filename.

    `source_name` is the name the chunks are cited as. The HTTP API has to pass
    it, because it writes the upload to a temp file and the temp file's name is
    not the user's: every document ingested over HTTP used to be cited as
    something like `tmpp62culv6.pdf`, and the /ingest response said so too.

    Documents are keyed by filename, so ingesting two different files that happen
    to share a name treats the second as a new version of the first.
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    source = source_name or file_path.name

    total_pages, pages = read_pages(file_path)
    if not pages:
        raise NoExtractableText(
            f"No text could be extracted from {source}. If it is a scan, it needs "
            "OCR first; this pipeline does not do OCR."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    # Split each page separately so a chunk never spans two pages. A chunk that
    # did would still carry one page number, and half of what it says would be
    # cited to the wrong page.
    chunks: list[tuple[int, str]] = []
    for page_number, text in pages:
        chunks.extend((page_number, piece) for piece in splitter.split_text(text))

    collection = get_or_create_collection(get_chroma_client())

    # Replace, do not add. chroma keeps the document already stored under an id
    # and ignores the new one, so re-ingesting an edited file was a silent no-op:
    # the superseded text stayed in the store and kept being retrieved and cited.
    # Deleting by source first also covers a shorter second version, whose extra
    # chunks from the first would otherwise survive under ids nothing rewrites.
    collection.delete(where={"source": source})
    collection.add(
        ids=[f"{source}::{i}" for i in range(len(chunks))],
        documents=[text for _, text in chunks],
        metadatas=[{"source": source, "page": page} for page, _ in chunks],
    )

    return {
        "filename": source,
        "chunks": len(chunks),
        "pages": total_pages,
    }


def list_documents() -> list[dict]:
    """Every ingested document, with how many chunks it holds."""
    collection = get_or_create_collection(get_chroma_client())
    stored = collection.get(include=["metadatas"])

    counts: dict[str, int] = {}
    for metadata in stored["metadatas"] or []:
        source = metadata.get("source", "unknown")
        counts[source] = counts.get(source, 0) + 1

    return [{"filename": name, "chunks": counts[name]} for name in sorted(counts)]


def delete_document(source_name: str) -> int:
    """Remove one document's chunks. Returns how many were removed.

    Without this there is no way to take a wrongly ingested document back out,
    and every chunk of it stays eligible for retrieval forever.
    """
    collection = get_or_create_collection(get_chroma_client())
    existing = collection.get(where={"source": source_name}, include=[])
    count = len(existing["ids"])
    if count:
        collection.delete(where={"source": source_name})
    return count
