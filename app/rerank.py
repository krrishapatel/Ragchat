"""Re-rank retrieved chunks by blending the vector score with BM25.

Embeddings are good at meaning and loose about exact words, so a question that
names something specific ("spigots", "first aid kit") can rank a page that is
merely about the same topic above the page that says it. BM25 scores the exact
words. Retrieval asks the vector store for a wider pool of candidates, scores
each with both, and keeps the best `k` by a weighted blend.

BM25 statistics (document frequency, average length) come from the candidate
pool rather than the whole collection, so no extra index has to be kept in step
with chroma. Both scores are min-max scaled within the pool before blending, so
the weight means the same thing whatever the embedding model's distance range.
"""

import math
import re
from collections import Counter

_WORD = re.compile(r"[a-z0-9]+")

# Kept short on purpose: only words that carry no topic at all.
_STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how i if in is it its my of on "
    "or so that the their there this to was we what when where which who why will "
    "with you your".split()
)


def tokenize(text: str) -> list[str]:
    words = []
    for word in _WORD.findall(text.lower()):
        if word in _STOPWORDS:
            continue
        # Plural "s" only, so "spigots" meets "spigot". Anything cleverer is a
        # stemmer, and this module is meant to stay dependency free.
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        words.append(word)
    return words


def bm25_scores(
    query: str, documents: list[str], k1: float = 1.5, b: float = 0.75
) -> list[float]:
    docs = [tokenize(d) for d in documents]
    n = len(docs)
    if not n:
        return []
    avg_len = sum(len(d) for d in docs) / n or 1.0
    df = Counter(word for d in docs for word in set(d))
    scores = []
    for d in docs:
        tf = Counter(d)
        score = 0.0
        for word in set(tokenize(query)):
            if word not in tf:
                continue
            idf = math.log(1 + (n - df[word] + 0.5) / (df[word] + 0.5))
            score += (
                idf
                * tf[word]
                * (k1 + 1)
                / (tf[word] + k1 * (1 - b + b * len(d) / avg_len))
            )
        scores.append(score)
    return scores


def _scale(values: list[float]) -> list[float]:
    low, high = min(values), max(values)
    if high == low:
        return [0.0 for _ in values]
    return [(v - low) / (high - low) for v in values]


def rerank(
    query: str,
    documents: list[str],
    metadatas: list[dict],
    distances: list[float],
    k: int,
    weight: float = 0.5,
) -> tuple[list[str], list[dict]]:
    """The best `k` candidates by `(1 - weight) * vector + weight * bm25`.

    `distances` are chroma's cosine distances, smaller is closer. `weight` 0
    keeps the vector order, 1 is BM25 alone.
    """
    if not documents:
        return [], []
    vector = _scale([-d for d in distances])
    lexical = _scale(bm25_scores(query, documents))
    blended = [(1 - weight) * v + weight * w for v, w in zip(vector, lexical)]
    # Ties keep the vector order, which is the order the candidates came in.
    order = sorted(range(len(documents)), key=lambda i: -blended[i])[:k]
    return [documents[i] for i in order], [metadatas[i] for i in order]
