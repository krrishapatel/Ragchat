from langchain_ollama import ChatOllama

from app.config import settings
from app.ingest import get_chroma_client, get_or_create_collection
from app.rerank import rerank as rerank_chunks

SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions "
    "based on the provided context.\n"
    "Use ONLY the context below to answer. If the answer is not "
    "in the context, say \"I don't have enough information to "
    'answer that."\n'
    "Every excerpt below is labelled with the document it came from "
    "and its page number. Cite that label for each claim you make, "
    "and do not cite a document or page that is not shown here.\n\n"
    "Context:\n{context}"
)

NOTHING_INGESTED = "No documents have been ingested yet. Please upload a PDF first."


def format_context(documents: list[str], metadatas: list[dict]) -> str:
    """Label every excerpt with its source, since the prompt tells the model to cite.

    The context used to be the chunk texts joined together with no filename or
    page number anywhere in it, while the system prompt said "always cite which
    source document and page number your answer comes from". The model was
    ordered to cite and given nothing to cite from, so any citation inside the
    answer text was invented. The `sources` list in the response was always right,
    because it is built from the metadata directly; it was the prose that could
    not be.
    """
    return "\n\n---\n\n".join(
        f"[source: {metadata.get('source', 'unknown')}, "
        f"page {metadata.get('page', '?')}]\n{document}"
        for document, metadata in zip(documents, metadatas)
    )


def retrieve(
    question: str, k: int | None = None, rerank: bool | None = None
) -> tuple[list[str], list[dict]]:
    """The `k` chunks closest to the question, best first, with their metadata.

    Split out of `query_documents` so retrieval can be measured on its own,
    without a model writing an answer. See app/evaluate.py.

    With `rerank` (default `settings.rerank`), a wider pool of candidates is
    fetched and re-ordered by app/rerank.py before the top `k` are kept.
    """
    k = k or settings.top_k
    rerank = settings.rerank if rerank is None else rerank
    pool = max(k, settings.rerank_candidates) if rerank else k

    collection = get_or_create_collection(get_chroma_client())
    results = collection.query(query_texts=[question], n_results=pool)
    if not results["documents"] or not results["documents"][0]:
        return [], []
    documents, metadatas = results["documents"][0], results["metadatas"][0]
    if not rerank:
        return documents, metadatas
    return rerank_chunks(
        question,
        documents,
        metadatas,
        results["distances"][0],
        k=k,
        weight=settings.rerank_weight,
    )


def query_documents(question: str, rerank: bool | None = None) -> dict:
    documents, metadatas = retrieve(question, rerank=rerank)
    if not documents:
        return {"answer": NOTHING_INGESTED, "sources": []}

    # One entry per document and page, keeping the snippet from the best-ranked
    # chunk of that page. Deduplicating on the whole record including the snippet
    # only ever collapsed byte-identical chunks, so a page that matched twice was
    # listed twice.
    sources = []
    seen = set()
    for document, metadata in zip(documents, metadatas):
        key = (metadata.get("source", "unknown"), metadata.get("page", 0))
        if key in seen:
            continue
        seen.add(key)
        sources.append({"filename": key[0], "page": key[1], "snippet": document[:200]})

    llm = ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
    )

    messages = [
        ("system", SYSTEM_PROMPT.format(context=format_context(documents, metadatas))),
        ("human", question),
    ]

    response = llm.invoke(messages)

    return {
        "answer": response.content,
        "sources": sources,
    }
