"""Citation eval: does retrieval, and optionally the answer, point at the right page?

Each case in examples/citation_eval.json is a question about the sample handbook
and the page that answers it. The eval ingests the handbook into a throwaway
store and, for every question, checks:

- hit@1: the best-ranked chunk is from the expected page, so it is the first
  entry in `sources`.
- hit@k: the expected page is among the top `k` chunks, so the model was at least
  shown it.
- with `--answers`, whether the answer text cites the expected page. This one
  calls the model, so it needs Ollama running.

Retrieval needs an embedder. `--embedder hashing` uses the offline bag of words
in app/hashing.py, so it runs anywhere, including CI. `--embedder ollama` uses
the configured embedding model, which is what the app really runs with.
`--rerank` turns on the BM25 re-ranking step in app/rerank.py.
"""

import json
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

from app import ingest
from app.config import settings
from app.hashing import HashingEmbeddingFunction

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
DEFAULT_CASES = EXAMPLES / "citation_eval.json"

# Matches "page 3", "Page 3", "p. 3" and "pages 3 and 4" style citations.
_PAGE_REF = re.compile(r"\b(?:pages?|p\.)\s*(\d+(?:\s*(?:,|and|&)\s*\d+)*)", re.I)


@dataclass
class CaseResult:
    question: str
    expected: int
    retrieved: list[int]
    cited: list[int] | None = None

    @property
    def hit_at_1(self) -> bool:
        return bool(self.retrieved) and self.retrieved[0] == self.expected

    @property
    def hit_at_k(self) -> bool:
        return self.expected in self.retrieved

    @property
    def cites_expected(self) -> bool | None:
        return None if self.cited is None else self.expected in self.cited


def cited_pages(answer: str) -> list[int]:
    """Every page number the answer text cites, in order, without repeats."""
    pages: list[int] = []
    for match in _PAGE_REF.finditer(answer):
        for number in re.findall(r"\d+", match.group(1)):
            if int(number) not in pages:
                pages.append(int(number))
    return pages


def load_cases(path: str | Path = DEFAULT_CASES) -> tuple[Path, list[dict]]:
    data = json.loads(Path(path).read_text())
    return Path(path).parent / data["document"], data["cases"]


def run(
    cases_path: str | Path = DEFAULT_CASES,
    k: int = 3,
    embedder: str = "hashing",
    answers: bool = False,
    rerank: bool = False,
) -> list[CaseResult]:
    """Ingest the eval's document into a temp store and score every case."""
    from app.query import query_documents, retrieve

    pdf, cases = load_cases(cases_path)
    saved_dir, saved_fn = settings.chroma_persist_dir, ingest.get_embedding_fn
    with tempfile.TemporaryDirectory() as store:
        settings.chroma_persist_dir = store
        if embedder == "hashing":
            ingest.get_embedding_fn = lambda: HashingEmbeddingFunction(dim=256)
        elif embedder != "ollama":
            raise ValueError(f"unknown embedder: {embedder}")
        try:
            ingest.ingest_pdf(pdf)
            results = []
            for case in cases:
                _, metadatas = retrieve(case["question"], k=k, rerank=rerank)
                result = CaseResult(
                    question=case["question"],
                    expected=case["page"],
                    retrieved=[m["page"] for m in metadatas],
                )
                if answers:
                    answer = query_documents(case["question"], rerank=rerank)["answer"]
                    result.cited = cited_pages(answer)
                results.append(result)
            return results
        finally:
            settings.chroma_persist_dir = saved_dir
            ingest.get_embedding_fn = saved_fn


def summary(results: list[CaseResult], k: int) -> dict:
    n = len(results)
    out = {
        "cases": n,
        "hit@1": sum(r.hit_at_1 for r in results) / n,
        f"hit@{k}": sum(r.hit_at_k for r in results) / n,
    }
    scored = [r for r in results if r.cited is not None]
    if scored:
        out["answer cites page"] = sum(r.cites_expected for r in scored) / len(scored)
    return out


def report(results: list[CaseResult], k: int) -> str:
    lines = []
    for r in results:
        mark = "ok  " if r.hit_at_1 else ("top" + str(k) if r.hit_at_k else "MISS")
        line = f"{mark}  p{r.expected}  got {r.retrieved}  {r.question}"
        if r.cited is not None:
            line += f"  | answer cites {r.cited or 'nothing'}"
        lines.append(line)
    lines.append("")
    for name, value in summary(results, k).items():
        lines.append(f"{name}: {value:.0%}" if name != "cases" else f"{name}: {value}")
    return "\n".join(lines)
