import html
import re
import tempfile
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from ollama import ResponseError
from pydantic import BaseModel
from pypdf.errors import PdfReadError

from app.config import settings
from app.ingest import NoExtractableText, delete_document, ingest_pdf, list_documents
from app.query import query_documents

app = FastAPI(
    title="ragchat",
    description=(
        "Chat with your documents using RAG. "
        "Upload PDFs, ask questions, get cited answers."
    ),
    version="0.1.0",
)

_READ_CHUNK = 1024 * 1024
STATIC_DIR = Path(__file__).parent / "static"


class QueryRequest(BaseModel):
    question: str


class Source(BaseModel):
    filename: str
    page: int
    snippet: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[Source]


class IngestResponse(BaseModel):
    filename: str
    chunks: int
    pages: int


class Document(BaseModel):
    filename: str
    chunks: int


class DeleteResponse(BaseModel):
    filename: str
    chunks_removed: int


_MISSING_MODEL = re.compile(r'model "([^"]+)" not found')


# Every ingest and query goes through Ollama twice over (chroma's embedder and the
# chat model). When Ollama is down or a model was never pulled, both used to come
# back as a bare 500 with the reason only in the server log. 503 says the service
# is not ready, and the detail says the one command that fixes it.
@app.exception_handler(ResponseError)
async def ollama_error(request: Request, err: ResponseError) -> JSONResponse:
    missing = _MISSING_MODEL.search(err.error or "")
    if err.status_code == 404 and missing:
        model = missing.group(1)
        detail = (
            f'Ollama does not have the model "{model}". '
            f"Run `ollama pull {model}` and try again."
        )
        return JSONResponse(status_code=503, content={"detail": detail})
    return JSONResponse(
        status_code=502, content={"detail": f"Ollama returned an error: {err.error}"}
    )


@app.exception_handler(ConnectionError)
async def ollama_unreachable(request: Request, err: ConnectionError) -> JSONResponse:
    detail = (
        f"Could not reach Ollama at {settings.ollama_base_url}. "
        "Start it with `ollama serve` and try again."
    )
    return JSONResponse(status_code=503, content={"detail": detail})


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/demo")


@app.get("/demo", response_class=HTMLResponse, include_in_schema=False)
def demo_page():
    """A clickable front end for ingest -> query.

    Plain HTML and fetch() against the same public endpoints, so it adds no
    behavior the API does not already have. The model name is filled in from
    settings so the page says what is actually answering.
    """
    page = (STATIC_DIR / "demo.html").read_text()
    return HTMLResponse(page.replace("{{MODEL}}", html.escape(settings.ollama_model)))


@app.get("/health")
def health():
    return {"status": "ok"}


async def _spool_upload(file: UploadFile, destination: Path) -> None:
    """Copy the upload to disk, giving up once it exceeds the size limit.

    Read in pieces rather than with a single `await file.read()`, which held the
    whole document in memory and had no ceiling at all.
    """
    limit = settings.max_file_size_mb * 1024 * 1024
    written = 0
    with destination.open("wb") as out:
        while chunk := await file.read(_READ_CHUNK):
            written += len(chunk)
            if written > limit:
                raise HTTPException(
                    status_code=413,
                    detail=f"File exceeds the {settings.max_file_size_mb} MB limit.",
                )
            out.write(chunk)


@app.post("/ingest", response_model=IngestResponse)
async def ingest(file: UploadFile):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    # Keep the last component only. The name is what the document is cited as and
    # what its chunk ids are built from, and a client chooses it freely.
    source_name = Path(file.filename).name
    if not source_name or source_name.startswith("."):
        raise HTTPException(status_code=400, detail="Invalid filename.")

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    try:
        await _spool_upload(file, tmp_path)
        # The real filename has to be passed through. The temp file's name is
        # random, and it used to be what every API-ingested document was stored
        # and cited as.
        return ingest_pdf(tmp_path, source_name=source_name)
    except NoExtractableText as err:
        raise HTTPException(status_code=422, detail=str(err)) from err
    except PdfReadError as err:
        raise HTTPException(
            status_code=400, detail=f"Could not read {source_name} as a PDF: {err}"
        ) from err
    finally:
        tmp_path.unlink(missing_ok=True)


@app.get("/documents", response_model=list[Document])
def documents():
    return list_documents()


@app.delete("/documents/{filename}", response_model=DeleteResponse)
def remove_document(filename: str):
    removed = delete_document(filename)
    if not removed:
        raise HTTPException(status_code=404, detail=f"No document named {filename}.")
    return {"filename": filename, "chunks_removed": removed}


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    result = query_documents(req.question)
    return result
