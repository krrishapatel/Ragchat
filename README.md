# Ragchat

Chat with your documents using RAG. Upload PDFs, ask questions, get cited answers.

[![CI](https://github.com/krrishapatel/ragchat/actions/workflows/ci.yml/badge.svg)](https://github.com/krrishapatel/ragchat/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## How it works

```
PDF upload → chunk → embed (Ollama) → store (ChromaDB)
                                            ↓
Question → embed → similarity search → LLM generates cited answer
```

**Stack:** FastAPI, ChromaDB, pypdf, LangChain (text splitting and the chat
client), Ollama (local LLM)

## Quick start

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.ai/) running locally

```bash
# Pull required models
ollama pull llama3.2
ollama pull nomic-embed-text
```

Both are required. `nomic-embed-text` embeds the chunks and the question, and
`llama3.2` writes the answer. Nothing works without them, and nothing here falls
back to a hosted model.

### Install & run

```bash
git clone https://github.com/krrishapatel/ragchat.git
cd ragchat
pip install -e ".[dev]"

# Start the API server
ragchat serve
```

API docs available at http://localhost:8000/docs

Or open http://localhost:8000/demo to upload PDFs and ask questions in the
browser, with the pages each answer came from listed beside it.

`ragchat serve` binds 127.0.0.1 by default. There is no authentication of any
kind, so anyone who can reach the port can read every document you have ingested.
Use `--host` deliberately if you want it elsewhere.

### CLI usage

```bash
# Ingest a PDF
ragchat ingest path/to/document.pdf

# Ask a question
ragchat query "What are the key findings?"

# See what has been ingested, and remove one
ragchat documents
ragchat forget document.pdf
```

### Try it on the sample PDF

`examples/garden-handbook.pdf` is a short handbook for a made-up community
garden, seven pages with one topic each. With Ollama running:

```bash
make demo
make demo DEMO_QUESTION="What can go in the compost?"
```

This ingests the handbook into its own store under `data/demo-chroma`, so it
does not touch your documents, and asks it a question. The text lives in
`examples/make_sample_pdf.py`; `make sample-pdf` rebuilds the PDF after an edit
(needs `pip install -e ".[examples]"`).

### Docker

```bash
docker compose up -d

# The ollama image ships with no models. Pull them into the container once;
# they persist in the ollama_data volume.
docker compose exec ollama ollama pull llama3.2
docker compose exec ollama ollama pull nomic-embed-text
```

This starts both Ollama and the ragchat API. Access at http://localhost:8000.
A query before the models are pulled fails with a model-not-found error from
Ollama, not with anything this app can fix.

## API

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| POST | `/ingest` | Upload a PDF (multipart form) |
| GET | `/documents` | List ingested documents and their chunk counts |
| DELETE | `/documents/{filename}` | Remove one document's chunks |
| POST | `/query` | Ask a question (JSON body) |

### Example

```bash
# Upload a PDF
curl -X POST http://localhost:8000/ingest \
  -F "file=@paper.pdf"

# Ask a question
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the main conclusion?"}'
```

Response:
```json
{
  "answer": "The main conclusion is that...",
  "sources": [
    {"filename": "paper.pdf", "page": 12, "snippet": "..."}
  ]
}
```

## About the citations

`sources` is exact. It is the filename and page number stored with each chunk
that was retrieved, one entry per document and page, in relevance order. Page
numbers are 1-based, so page 12 is the page printed as 12.

The citations the model writes inside `answer` are a different thing. Every
excerpt in the prompt is labelled `[source: paper.pdf, page 12]` and the model is
told to cite only what it was shown, but nothing verifies that it did. When the
two disagree, `sources` is the one to trust.

## Citation eval

`examples/citation_eval.json` holds 16 questions about the sample handbook, each
with the page that answers it. `ragchat eval` ingests the handbook into a
throwaway store and checks, for every question, whether the right page comes
back.

```bash
ragchat eval                                # offline, no Ollama needed
ragchat eval --embedder ollama              # with nomic-embed-text
ragchat eval --embedder ollama --answers    # also checks the page the answer cites
```

- **hit@1**: the top chunk is from the expected page, so it is the first entry in
  `sources`.
- **hit@3**: the expected page is in the top 3 chunks.
- **answer cites page**: the page numbers written in the answer include the
  expected one. Generated with the default `RAGCHAT_TOP_K` of 5.

`--embedder hashing` is a bag of hashed words (`app/hashing.py`). It runs
anywhere and is what the test suite uses, but it only matches shared words, so
its numbers are a floor for the pipeline and say little about real embeddings.

Measured on the sample handbook, default settings (1000 character chunks, one
chunk per page here):

| Embedder | hit@1 | hit@3 | answer cites page |
|----------|-------|-------|-------------------|
| hashing (offline) | 44% | 69% | |
| nomic-embed-text | 94% | 100% | 75% (llama3.2) |

With nomic-embed-text, retrieval finds the right page in the top 3 for every
question.

## Re-ranking

Off by default. Turn it on with `RAGCHAT_RERANK=true` for the server, or
`--rerank` on `ragchat query` and `ragchat eval`.

With it on, retrieval asks the vector store for `RAGCHAT_RERANK_CANDIDATES`
chunks (default 20), scores each with BM25 on the question's words, and keeps the
top `RAGCHAT_TOP_K` by a blend of the two scores. `RAGCHAT_RERANK_WEIGHT`
(default 0.5) is the share given to BM25. Both scores are scaled to 0..1 within
the candidates before blending. The code is `app/rerank.py` and needs no extra
dependencies.

Before and after, on the same 16 questions:

| Embedder | Re-rank | hit@1 | hit@3 | answer cites page |
|----------|---------|-------|-------|-------------------|
| hashing (offline) | off | 44% | 69% | |
| hashing (offline) | on | 75% | 100% | |
| nomic-embed-text | off | 94% | 100% | 75% (12/16) |
| nomic-embed-text | on | 100% | 100% | 56% (9/16) |

Re-ranking takes hit@1 from 44% to 75% offline and from 94% to 100% with
nomic-embed-text. The answer column is one run of llama3.2, whose output varies
between runs.

## Ingesting

- A document is identified by its filename. Ingesting the same filename again
  replaces the stored copy, so an edited document can be re-ingested and the old
  text goes away. Two different files with the same name are treated as two
  versions of one document.
- PDFs are read through their text layer. A partly scanned document contributes the
  pages that have text, and a PDF with no text layer returns a clear 422.
- Uploads over `RAGCHAT_MAX_FILE_SIZE_MB` (default 50) are refused with a 413.
- Chunks never span a page boundary, so a citation covers the whole excerpt it
  is attached to.

## Development

```bash
# Run tests
pytest -v

# Lint
ruff check .
ruff format .
```

## Architecture

```
ragchat/
├── app/
│   ├── api.py        # FastAPI endpoints
│   ├── cli.py        # CLI interface
│   ├── config.py     # Settings (env vars)
│   ├── evaluate.py   # Citation eval over examples/
│   ├── hashing.py    # Offline embedder for tests and the eval
│   ├── ingest.py     # PDF parsing + chunking + embedding
│   ├── query.py      # RAG retrieval + LLM generation
│   └── rerank.py     # Optional BM25 re-ranking
├── examples/         # Sample PDF and the script that builds it
├── tests/
├── Dockerfile
├── docker-compose.yml
└── pyproject.toml
```

## License

MIT
