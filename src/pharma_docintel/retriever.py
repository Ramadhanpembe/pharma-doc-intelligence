import faiss
import numpy as np

from .classify import predict_query_document_type
from .config import DEFAULT_MODEL, ROUTE_CONFIDENCE, TOP_K
from .llm import get_embed_model


# Intelligent Retriever
class IntelligentRetriever:
    """One global FAISS index, plus one index per document type for routed queries"""

    def __init__(self, embed_model=None):
        self.embed_model = embed_model
        self.index = None
        self.chunks_metadata = []
        self.doc_type_indices = {}
        self.last_route = "none"

    def _encode(self, texts, **kwargs):
        if self.embed_model is None:
            self.embed_model = get_embed_model()
        return np.asarray(self.embed_model.encode(texts, **kwargs), dtype="float32")

    def build_indices(self, chunks_metadata):
        if not chunks_metadata:
            raise ValueError("No chunks to index. Is the PDF blank or an unreadable scan?")

        self.chunks_metadata = chunks_metadata
        self.doc_type_indices = {}

        texts = [chunk.text for chunk in chunks_metadata]
        embeddings = self._encode(texts, show_progress_bar=True)

        for idx, chunk in enumerate(chunks_metadata):
            chunk.embedding = embeddings[idx]

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(embeddings)

        doc_types = set(chunk.doc_type for chunk in chunks_metadata)
        for doc_type in doc_types:
            type_indices = [
                i for i, chunk in enumerate(chunks_metadata) if chunk.doc_type == doc_type
            ]

            if type_indices:
                type_embeddings = embeddings[type_indices]
                type_index = faiss.IndexFlatL2(dim)
                type_index.add(type_embeddings)
                self.doc_type_indices[doc_type] = {
                    "index": type_index,
                    "mapping": type_indices,
                }
        print(f"Indexed {len(chunks_metadata)} chunks across {len(doc_types)} document types")

    def _search(self, query_embedding, k, doc_type=None):
        if doc_type:
            type_data = self.doc_type_indices[doc_type]
            index, mapping = type_data["index"], type_data["mapping"]
        else:
            index, mapping = self.index, list(range(len(self.chunks_metadata)))

        # FAISS pads with -1 when k is bigger than the index, so never ask for more than it has
        k = max(1, min(k, index.ntotal))
        D, I = index.search(query_embedding, k)
        chunk_indices = [mapping[i] for i in I[0] if i != -1]
        distances = [d for d, i in zip(D[0], I[0]) if i != -1]
        return chunk_indices, distances

    def retrieve(self, query, k=TOP_K, filter_doc_type=None, auto_route=True, model=DEFAULT_MODEL):
        query_embedding = self._encode([query])

        if filter_doc_type and filter_doc_type in self.doc_type_indices:
            chunk_indices, distances = self._search(query_embedding, k, filter_doc_type)
            self.last_route = f"filter: {filter_doc_type}"
        elif auto_route:
            predicted_type, confidence = predict_query_document_type(query, model=model)
            print(f"Query routed to: {predicted_type} (confidence: {confidence:.2f})")

            if confidence > ROUTE_CONFIDENCE and predicted_type in self.doc_type_indices:
                chunk_indices, distances = self._search(query_embedding, k, predicted_type)
                self.last_route = f"auto: {predicted_type} ({confidence:.0%})"
            else:
                chunk_indices, distances = self._search(query_embedding, k)
                self.last_route = "auto: all documents"
        else:
            chunk_indices, distances = self._search(query_embedding, k)
            self.last_route = "none"

        # MiniLM embeddings are unit length, so FAISS's squared L2 distance d = 2 - 2 * cosine.
        # Turning it back into cosine similarity gives a score that means the same thing on every
        # query (the notebook's (max - d) / max always gave the furthest chunk 0%).
        scores = [min(max(1 - d / 2, 0.0), 1.0) for d in distances]

        results = [(self.chunks_metadata[i], float(scores[idx]))
                   for idx, i in enumerate(chunk_indices)]

        return results
