import argparse
import json
import sys

from .config import DEFAULT_MODEL, OS_MODELS, TOP_K


def cmd_download(args):
    from .llm import download_models
    download_models(args.models)


def cmd_app(args):
    from .app import launch
    launch(share=args.share, port=args.port)


def process_or_exit(pdfs, model):
    from .store import EnhancedDocumentStore

    store = EnhancedDocumentStore()
    success, stats = store.process_pdf(pdfs, model=model)
    if not success:
        sys.exit(f"Processing failed: {stats['error']}")

    print(json.dumps(stats, indent=4))
    for doc in store.get_document_structure():
        print(f"  - {doc['type']} (pages {doc['pages']}, {doc['source']}): {doc['chunks']} chunks")
    return store


def cmd_ask(args):
    store = process_or_exit(args.pdfs, args.model)

    for question in args.question:
        filter_type = None if args.filter in (None, "All") else args.filter
        result, metrics, _ = store.query(
            question, filter_type=filter_type, auto_route=not args.no_route, k=args.k, model=args.model)

        print("\n" + "=" * 100)
        print(f"Q: {question}")
        print("=" * 100)
        print(result["answer"])
        print("\nSources:")
        for src in result["sources"]:
            print(f"  - {src['doc_type']} (pages {src['pages']}), relevance {src['relevance']}")
        print(f"\nRoute: {result['filter_used']} | {metrics['Average Response Time']}")


def cmd_eval(args):
    from .evaluation import (evaluate_answer_quality, evaluate_retrieval, load_tests,
                             print_retrieved_chunks, summarize_query_metrics)

    tests = load_tests(args.tests)
    store = process_or_exit(args.pdfs, args.model)

    print("\nRetrieval metrics:")
    print(json.dumps(evaluate_retrieval(store.retriever, tests, k=args.k), indent=4))

    if args.judge:
        scores, metrics, retrieved = evaluate_answer_quality(store, tests, k=args.k, model=args.model)
        print("\nAnswer quality (human judged):")
        print(json.dumps(scores, indent=4))
        print("\nSystem performance:")
        print(json.dumps(summarize_query_metrics(metrics), indent=4))
        if args.show_chunks:
            print_retrieved_chunks(retrieved)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="docintel",
        description="Classify, split and chat with pharmaceutical supplier PDF bundles.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("download", help="download the GGUF models into models/")
    p.add_argument("--models", nargs="+", choices=list(OS_MODELS), help="default: all three")
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("app", help="start the Gradio chat app")
    p.add_argument("--share", action="store_true", help="create a public gradio.live link")
    p.add_argument("--port", type=int, default=None)
    p.set_defaults(func=cmd_app)

    for name, func, help_text in [
        ("ask", cmd_ask, "process PDFs and answer questions in the terminal"),
        ("eval", cmd_eval, "process PDFs and run the evaluation test set"),
    ]:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("pdfs", nargs="+", help="one or more PDF files")
        p.add_argument("--model", default=DEFAULT_MODEL, choices=list(OS_MODELS))
        p.add_argument("-k", type=int, default=TOP_K, help="chunks to retrieve")
        p.set_defaults(func=func)

        if name == "ask":
            p.add_argument("-q", "--question", action="append", required=True,
                           help="question to ask, repeat for several")
            p.add_argument("--filter", help="only search this document type")
            p.add_argument("--no-route", action="store_true", help="skip LLM query routing")
        else:
            p.add_argument("--tests", default="eval/tests.json")
            p.add_argument("--judge", action="store_true",
                           help="also generate answers and grade them by hand (y/n)")
            p.add_argument("--show-chunks", action="store_true")

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
