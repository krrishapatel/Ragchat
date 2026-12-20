import argparse
import sys

import uvicorn
from pypdf.errors import PdfReadError

from app.config import settings
from app.ingest import NoExtractableText, delete_document, ingest_pdf, list_documents
from app.query import query_documents


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ragchat",
        description="Chat with your documents using RAG.",
    )
    subparsers = parser.add_subparsers(dest="command")

    # ingest command
    ingest_parser = subparsers.add_parser("ingest", help="Ingest a PDF file")
    ingest_parser.add_argument("file", help="Path to the PDF file")

    # query command
    query_parser = subparsers.add_parser("query", help="Ask a question")
    query_parser.add_argument("question", help="Your question")
    query_parser.add_argument(
        "--rerank", action="store_true", default=None, help="Re-rank with BM25"
    )

    # documents commands
    subparsers.add_parser("documents", help="List ingested documents")
    forget_parser = subparsers.add_parser("forget", help="Remove an ingested document")
    forget_parser.add_argument("filename", help="Filename it was ingested as")

    # eval command
    eval_parser = subparsers.add_parser(
        "eval", help="Check retrieved and cited pages against examples/"
    )
    eval_parser.add_argument("--cases", default=None, help="Eval cases JSON file")
    eval_parser.add_argument("--k", type=int, default=3, help="Chunks to retrieve")
    eval_parser.add_argument(
        "--embedder",
        choices=["hashing", "ollama"],
        default="hashing",
        help="hashing runs offline; ollama uses the configured embedding model",
    )
    eval_parser.add_argument(
        "--answers",
        action="store_true",
        help="Also generate each answer and check the page it cites (needs Ollama)",
    )
    eval_parser.add_argument("--rerank", action="store_true", help="Re-rank with BM25")

    # serve command
    serve_parser = subparsers.add_parser("serve", help="Start the API server")
    serve_parser.add_argument("--host", default=settings.api_host)
    serve_parser.add_argument("--port", type=int, default=settings.api_port)
    serve_parser.add_argument(
        "--reload",
        action="store_true",
        help="Restart on code changes. For development only.",
    )

    return parser


def main():
    parser = _build_parser()
    args = parser.parse_args()

    if args.command == "ingest":
        # A missing file or an unreadable PDF is the user's typo, not a crash, so
        # it gets a message instead of a traceback.
        try:
            result = ingest_pdf(args.file)
        except (FileNotFoundError, NoExtractableText, PdfReadError) as err:
            print(f"error: {err}", file=sys.stderr)
            sys.exit(1)
        print(f"Ingested: {result['filename']}")
        print(f"  Pages: {result['pages']}")
        print(f"  Chunks: {result['chunks']}")

    elif args.command == "query":
        result = query_documents(args.question, rerank=args.rerank)
        print(f"\n{result['answer']}\n")
        if result["sources"]:
            print("Sources:")
            for src in result["sources"]:
                print(f"  - {src['filename']} (page {src['page']})")

    elif args.command == "documents":
        documents = list_documents()
        if not documents:
            print("No documents ingested yet.")
        for doc in documents:
            print(f"  - {doc['filename']} ({doc['chunks']} chunks)")

    elif args.command == "forget":
        removed = delete_document(args.filename)
        if not removed:
            print(f"error: no document named {args.filename}", file=sys.stderr)
            sys.exit(1)
        print(f"Removed {args.filename} ({removed} chunks)")

    elif args.command == "eval":
        from app import evaluate

        results = evaluate.run(
            cases_path=args.cases or evaluate.DEFAULT_CASES,
            k=args.k,
            embedder=args.embedder,
            answers=args.answers,
            rerank=args.rerank,
        )
        print(evaluate.report(results, args.k))

    elif args.command == "serve":
        # reload defaults off. It used to be on unconditionally, which watches the
        # filesystem and runs a reloader supervisor in what the README presents as
        # the way to run the server.
        uvicorn.run("app.api:app", host=args.host, port=args.port, reload=args.reload)

    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
