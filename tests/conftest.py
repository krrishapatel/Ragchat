"""Test fixtures: a throwaway chroma store, a stub embedder, and real PDFs.

Two decisions worth explaining.

The chroma store is real, not a mock. Every defect this suite covers was in what
chroma does rather than in what the calling code says: `add` keeps the document
already stored under an id instead of replacing it, and `add` rejects empty lists.
A MagicMock collection would have accepted all of it. The old suite mocked
`get_or_create_collection` in both files, which is why an application that could
not serve a single request had a green build.

The PDFs are real too, built here rather than committed as binary fixtures, so
what is on each page is visible in the source of the test that depends on it.
Only the embedder is stubbed, because embedding is the one step that needs a
running Ollama.
"""

import hashlib

import numpy as np
import pytest
from chromadb.api.types import EmbeddingFunction

from app import ingest
from app.config import settings

# Captured before the autouse fixture replaces it, so a test can still ask
# whether the real embedding function is constructible.
UNPATCHED_GET_EMBEDDING_FN = ingest.get_embedding_fn

_DIM = 64


class HashingEmbeddingFunction(EmbeddingFunction):
    """Bag of words hashed into a fixed number of buckets, then normalised.

    Deterministic and offline, and similar enough to a real embedding that cosine
    ranking puts the chunk sharing the most words with the question first, which
    is all any retrieval test here relies on.
    """

    def __init__(self):
        pass

    def __call__(self, input):
        vectors = []
        for text in input:
            vector = np.zeros(_DIM, dtype=np.float32)
            for word in text.lower().split():
                bucket = int(hashlib.sha1(word.encode()).hexdigest(), 16) % _DIM
                vector[bucket] += 1.0
            norm = np.linalg.norm(vector)
            vectors.append(vector / norm if norm else vector)
        return vectors

    @staticmethod
    def name():
        return "hashing-test"

    def get_config(self):
        return {}

    @staticmethod
    def build_from_config(config):
        return HashingEmbeddingFunction()

    def default_space(self):
        return "cosine"

    def supported_spaces(self):
        return ["cosine", "l2", "ip"]


@pytest.fixture(autouse=True)
def isolated_store(monkeypatch, tmp_path):
    """A fresh chroma directory per test, and no calls out to Ollama."""
    monkeypatch.setattr(settings, "chroma_persist_dir", str(tmp_path / "chroma"))
    monkeypatch.setattr(ingest, "get_embedding_fn", HashingEmbeddingFunction)


@pytest.fixture
def real_get_embedding_fn():
    return UNPATCHED_GET_EMBEDDING_FN


def write_pdf(path, page_texts):
    """Write a minimal PDF whose pages contain exactly `page_texts`."""
    objects = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        3: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    }
    kids = []
    number = 4
    for text in page_texts:
        stream = b"BT /F1 12 Tf 72 720 Td (%s) Tj ET" % text.encode()
        objects[number] = b"<< /Length %d >>\nstream\n%s\nendstream" % (
            len(stream),
            stream,
        )
        objects[number + 1] = (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 3 0 R >> >> /Contents %d 0 R >>" % number
        )
        kids.append(number + 1)
        number += 2
    objects[2] = b"<< /Type /Pages /Count %d /Kids [%s] >>" % (
        len(page_texts),
        b" ".join(b"%d 0 R" % kid for kid in kids),
    )

    out = bytearray(b"%PDF-1.4\n")
    offsets = {}
    for num in sorted(objects):
        offsets[num] = len(out)
        out += b"%d 0 obj\n%s\nendobj\n" % (num, objects[num])
    start_xref = len(out)
    size = max(objects) + 1
    out += b"xref\n0 %d\n0000000000 65535 f \n" % size
    for num in range(1, size):
        out += b"%010d 00000 n \n" % offsets.get(num, 0)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        size,
        start_xref,
    )
    path.write_bytes(bytes(out))
    return path


PAPER_PAGES = [
    "PAGE ONE this is the introduction of the paper",
    "PAGE TWO the method we used was careful and slow",
    "PAGE THREE the main conclusion is that the approach works",
]


@pytest.fixture
def paper_pdf(tmp_path):
    """A three page PDF, one sentence per page."""
    return write_pdf(tmp_path / "paper.pdf", PAPER_PAGES)


@pytest.fixture
def scanned_pdf(tmp_path):
    """A page with no text on it, which is what a scan looks like to pypdf."""
    return write_pdf(tmp_path / "scan.pdf", [""])
