import os
import time
from datetime import datetime

from .chunking import process_all_docs
from .config import DEFAULT_MODEL, TEMPERATURE, TOP_K
from .generate import generate_answer_with_sources
from .ingest import get_docs
from .retriever import IntelligentRetriever


class EnhancedDocumentStore:
    """Holds one processed PDF batch: pages, logical docs, chunks and the retriever"""

    def __init__(self, embed_model=None):
        self.pages_info = []
        self.logical_docs = []
        self.chunks_metadata = []
        self.retriever = IntelligentRetriever(embed_model=embed_model)
        self.is_ready = False
        self.processing_stats = {}
        self.filename = None

    def process_pdf(self, pdf_files, model=DEFAULT_MODEL):
        self.filename = ", ".join(os.path.basename(f) for f in pdf_files)
        self.is_ready = False
        start_time = datetime.now()

        try:
            self.pages_info, self.logical_docs = get_docs(pdf_files, model=model)

            self.chunks_metadata = process_all_docs(self.logical_docs)

            self.retriever.build_indices(self.chunks_metadata)

            process_time = (datetime.now() - start_time).total_seconds()
            self.processing_stats = {
                'filename': self.filename,
                'total_pages': len(self.pages_info),
                'documents_found': len(self.logical_docs),
                'total_chunks': len(self.chunks_metadata),
                'document_types': sorted(set(doc.doc_type for doc in self.logical_docs)),
                'processing_time': f"{process_time:.1f}s"
            }

            self.is_ready = True
            return True, self.processing_stats

        except Exception as e:
            return False, {'error': str(e)}

    def query(self, question, filter_type=None, auto_route=True, k=TOP_K, model=DEFAULT_MODEL, temperature=TEMPERATURE):
        if not self.is_ready:
            result = {
                'answer': "Please upload and process a PDF first.",
                'sources': [],
                'confidence': 0.0,
                'filter_used': 'none',
            }
            return result, {}, []

        t0 = time.perf_counter()
        retrieved = self.retriever.retrieve(
            question, k=k,
            filter_doc_type=filter_type,
            auto_route=auto_route,
            model=model,
        )

        t1 = time.perf_counter()
        result = generate_answer_with_sources(question, retrieved, model=model, temperature=temperature)
        t2 = time.perf_counter()
        result['filter_used'] = self.retriever.last_route

        metrics = {
            "query": question,
            "model": model,
            "Average Response Time": f"{t2 - t0:.1f} seconds",
            "Retrieval Latency": f"{(t1 - t0) * 1000:.0f}ms",
            "LLM Generation": f"{t2 - t1:.1f}s average",
        }

        return result, metrics, retrieved

    def get_document_structure(self):
        if not self.logical_docs:
            return []

        structure = []
        for doc in self.logical_docs:
            structure.append({
                'id': doc.doc_id,
                'type': doc.doc_type,
                'source': doc.source_file,
                'pages': f"{doc.page_start}-{doc.page_end}",
                'chunks': len(doc.chunks),
                'preview': doc.text[:200] + "..." if len(doc.text) > 200 else doc.text
            })
        return structure
