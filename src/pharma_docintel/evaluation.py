import json
import re
from pathlib import Path


def load_tests(path):
    return json.loads(Path(path).read_text())


def evaluate_retrieval(retriever, tests, k=4):
    recalls, precisions, reciprocal_ranks, hits = [], [], [], []

    for test in tests:
        query = test["query"]
        expected_types = set(test["expected_doc_types"])

        results = retriever.retrieve(query, k=k, auto_route=False)
        retrieved_types = [chunk.doc_type for chunk, _ in results]

        relevant_flags = [1 if dct in expected_types else 0 for dct in retrieved_types]
        num_relevant_retrieved = sum(relevant_flags)

        # Recall@K
        # Out of the expected doc types, how many showed up in the top K
        found_types = {dct for dct in retrieved_types if dct in expected_types}
        recall = len(found_types) / max(len(expected_types), 1)
        recalls.append(recall)

        # Precision@K
        # Out of what we retrieved, how much was relevant
        precision = num_relevant_retrieved / len(retrieved_types) if retrieved_types else 0
        precisions.append(precision)

        # MRR
        # Reciprocal rank of the first relevant hit
        rank = next((i + 1 for i, flag in enumerate(relevant_flags) if flag), None)
        reciprocal_ranks.append(1 / rank if rank else 0)

        # Hit Rate
        # Did at least one relevant chunk show up at all
        hits.append(1 if num_relevant_retrieved > 0 else 0)

    n = len(recalls)
    return {
        "Recall@K": f"{sum(recalls)/n:.1%}",
        "Precision@K": f"{sum(precisions)/n:.1%}",
        "MRR": f"{sum(reciprocal_ranks)/n:.2f}",
        "Hit Rate": f"{sum(hits)/n:.1%}",
        "n_queries_evaluated": n,
    }


def judge_answer(query, generated_answer):
    """
    Human-based testing
    Read the returned query result and evaluate if whether it is accurate, cited, grounded.
    Return Yes or No.
    """
    print(f"\nQuery:", query)
    print(f"\nGenerated Answer:\n{generated_answer}")
    return {
        "accurate": input("\nAccurate? (y/n)   ").strip().lower().startswith("y"),
        "cited": input("\nCited? (y/n)   ").strip().lower().startswith("y"),
        "grounded": input("\nFactual? (y/n)    ").strip().lower().startswith("y"),
    }


def evaluate_answer_quality(doc_store, tests, k=4, model=None, judge=judge_answer):
    """Runs every test query through the full pipeline and lets a human grade the answers"""
    results, query_metrics, retrieved = [], [], []

    for test in tests:
        kwargs = {"model": model} if model else {}
        result, metrics, retrieved_chunks = doc_store.query(test["query"], auto_route=False, k=k, **kwargs)
        query_metrics.append(metrics)
        retrieved.append({"query": test["query"], "chunks": retrieved_chunks})
        results.append(judge(test["query"], result["answer"]))

    n = len(results)
    scores = {
        "Answer Accuracy": f"{sum(r['accurate'] for r in results)/n:.1%} (evaluated on {n} test questions)",
        "Citation Accuracy": f"{sum(r['cited'] for r in results)/n:.1%}",
        "Factual Consistency": f"{sum(r['grounded'] for r in results)/n:.1%}",
    }
    return scores, query_metrics, retrieved


def numeric(text):
    return re.sub(r"[^\d.]", "", text)


def summarize_query_metrics(query_metrics):
    """Average the per-query timings collected during actual usage"""
    if not query_metrics:
        return {}

    llm_generation = 0
    avg_response_time = 0
    retrieval_latency = 0

    N = len(query_metrics)

    for metric in query_metrics:
        llm_generation += float(numeric(metric["LLM Generation"]))
        retrieval_latency += float(numeric(metric["Retrieval Latency"]))
        avg_response_time += float(numeric(metric["Average Response Time"]))

    return {
        "Average Response Time": f"{avg_response_time / N:.1f} seconds",
        "Retrieval Latency": f"{retrieval_latency / N:.1f} ms average",
        "LLM Generation": f"{llm_generation / N:.1f} seconds average",
        "n_queries": N,
    }


def print_retrieved_chunks(query_retrieved_chunks):
    for q in query_retrieved_chunks:
        print("=" * 60)
        print(q["query"])
        print("=" * 60)
        if q["chunks"]:
            for idx, (chunk, score) in enumerate(q["chunks"]):
                print(f"\n<<<<<----- Chunk {idx + 1} ({chunk.doc_type}, score {score:.2f}) ----->>>>>")
                print(chunk.text)
            print("*****".center(100))
