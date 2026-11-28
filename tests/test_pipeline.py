"""Tests for the parts that don't need a downloaded LLM.

The embedding model is swapped for a tiny bag-of-words fake, and the LLM
calls are patched, so these run in a couple of seconds.
"""
import numpy as np
import pytest

from pharma_docintel import classify, ingest, retriever as retriever_mod
from pharma_docintel.chunking import process_all_docs
from pharma_docintel.evaluation import evaluate_retrieval, summarize_query_metrics
from pharma_docintel.retriever import IntelligentRetriever
from pharma_docintel.schema import PageInfo

VOCAB = ["lot", "expiration", "packaging", "tray", "storage", "temperature", "silicone", "audit"]


class FakeEmbedder:
    def encode(self, texts, **kwargs):
        rows = [[text.lower().count(word) for word in VOCAB] + [1] for text in texts]
        return np.asarray(rows, dtype="float32")


PAGES = {
    "Cover Letter": "To Whom It May Concern, storage temperature should be 15-25 C.",
    "Certificate of Quality": "Lot number L-1. Expiration date 2029. Lot released.",
    "Packaging Specification": "Packaging: PETG tray, packaging case of 10 trays.",
}


@pytest.mark.parametrize("raw, expected", [
    ("Certificate Of Quality", "Certificate of Quality"),
    ('"Packaging Specification."', "Packaging Specification"),
    ("**BSE/TSE Declaration**\n", "BSE/TSE Declaration"),
    ("I think this is a chain of custody document", "Chain of Custody"),
    ("invoice", "Other"),
])
def test_clean_doc_type(raw, expected):
    assert classify.clean_doc_type(raw) == expected


def test_route_parses_json_wrapped_in_text(monkeypatch):
    monkeypatch.setattr(classify, "get_llama_response",
                        lambda *a, **k: 'Sure! {"type": "Certificate Of Quality", "confidence": 0.9} hope it helps')
    assert classify.predict_query_document_type("lot?") == ("Certificate of Quality", 0.9)


def test_route_falls_back_on_garbage(monkeypatch):
    monkeypatch.setattr(classify, "get_llama_response", lambda *a, **k: "no json here")
    assert classify.predict_query_document_type("lot?") == ("Other", 0.0)


def test_get_docs_groups_pages_across_files(monkeypatch):
    files = {
        "a.pdf": ["cover", "coq 1", "coq 2"],
        "b.pdf": ["coq 3"],
    }
    labels = {"cover": "Cover Letter"}
    monkeypatch.setattr(ingest, "read_pdf",
                        lambda f: [{"id": i, "text": t} for i, t in enumerate(files[f])])
    monkeypatch.setattr(ingest, "classify_document_type",
                        lambda text, model=None: labels.get(text, "Certificate of Quality"))

    pages, docs = ingest.get_docs(list(files))

    assert [p.page_num for p in pages] == [1, 2, 3, 4]
    # b.pdf starts a new document even though the type is the same
    assert [(d.doc_type, d.page_start, d.page_end, d.source_file) for d in docs] == [
        ("Cover Letter", 1, 1, "a.pdf"),
        ("Certificate of Quality", 2, 3, "a.pdf"),
        ("Certificate of Quality", 4, 4, "b.pdf"),
    ]
    # every page points at the document it belongs to
    for doc in docs:
        doc_pages = [p for p in pages if doc.page_start <= p.page_num <= doc.page_end]
        assert {p.doc_id for p in doc_pages} == {doc.doc_id}


def build_retriever():
    pages = [
        PageInfo(page_num=i + 1, doc_id=f"doc{i}", doc_type=doc_type, text=text, source_file="x.pdf")
        for i, (doc_type, text) in enumerate(PAGES.items())
    ]
    docs = ingest.get_logical_docs(pages)
    chunks = process_all_docs(docs)
    retriever = IntelligentRetriever(embed_model=FakeEmbedder())
    retriever.build_indices(chunks)
    return retriever


def test_chunks_keep_page_metadata():
    retriever = build_retriever()
    chunk = next(c for c in retriever.chunks_metadata if c.doc_type == "Packaging Specification")
    assert (chunk.page_start, chunk.page_end) == (3, 3)
    assert chunk.chunk_id == "doc2_chunk_0"


def test_retrieve_with_k_bigger_than_index():
    retriever = build_retriever()
    results = retriever.retrieve("lot expiration", k=10, auto_route=False)
    assert len(results) == 3
    assert results[0][0].doc_type == "Certificate of Quality"

    filtered = retriever.retrieve("lot", k=10, filter_doc_type="Cover Letter")
    assert [c.doc_type for c, _ in filtered] == ["Cover Letter"]


def test_auto_route_uses_type_index(monkeypatch):
    retriever = build_retriever()
    monkeypatch.setattr(retriever_mod, "predict_query_document_type",
                        lambda q, model=None: ("Packaging Specification", 0.9))
    results = retriever.retrieve("anything", k=4)
    assert [c.doc_type for c, _ in results] == ["Packaging Specification"]
    assert retriever.last_route.startswith("auto: Packaging Specification")


def test_evaluate_retrieval():
    retriever = build_retriever()
    tests = [
        {"query": "lot expiration", "expected_doc_types": ["Certificate of Quality"]},
        {"query": "storage temperature", "expected_doc_types": ["Cover Letter", "Material Description"]},
    ]
    scores = evaluate_retrieval(retriever, tests, k=1)
    assert scores["Hit Rate"] == "100.0%"
    assert scores["MRR"] == "1.00"
    assert scores["Recall@K"] == "75.0%"  # second query only finds 1 of its 2 types


def test_summarize_query_metrics():
    metrics = [
        {"Average Response Time": "10.0 seconds", "Retrieval Latency": "200ms", "LLM Generation": "8.0s average"},
        {"Average Response Time": "20.0 seconds", "Retrieval Latency": "400ms", "LLM Generation": "16.0s average"},
    ]
    summary = summarize_query_metrics(metrics)
    assert summary["Average Response Time"] == "15.0 seconds"
    assert summary["Retrieval Latency"] == "300.0 ms average"
