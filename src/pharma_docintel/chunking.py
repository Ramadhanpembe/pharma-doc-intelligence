from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter

from .config import CHUNK_OVERLAP, CHUNK_SIZE
from .schema import ChunkMetadata


def chunk_docs(logical_doc, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    doc = Document(
        text=logical_doc.text,
        metadata={
            "doc_id": logical_doc.doc_id,
            "doc_type": logical_doc.doc_type,
            "page_start": logical_doc.page_start,
            "page_end": logical_doc.page_end,
            "source": f"{logical_doc.doc_type}_document"
        }
    )

    splitter = SentenceSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        paragraph_separator="\n\n",
        separator=" ",
    )

    nodes = splitter.get_nodes_from_documents([doc])

    chunks_metadata = []
    for node in nodes:
        # blank pages (failed OCR etc.) give empty nodes, nothing to search there
        if not node.text.strip():
            continue

        chunk_meta = ChunkMetadata(
            chunk_id=f"{logical_doc.doc_id}_chunk_{len(chunks_metadata)}",
            doc_id=logical_doc.doc_id,
            doc_type=logical_doc.doc_type,
            chunk_index=len(chunks_metadata),
            page_start=node.metadata.get("page_start", logical_doc.page_start),
            page_end=node.metadata.get("page_end", logical_doc.page_end),
            text=node.text
        )
        chunks_metadata.append(chunk_meta)

    return chunks_metadata


def process_all_docs(logical_docs):
    all_chunks = []

    for logical_doc in logical_docs:
        chunks = chunk_docs(logical_doc)
        logical_doc.chunks = chunks
        all_chunks += chunks
        print(f"  {logical_doc.doc_type}: Created {len(chunks)} chunks")

    return all_chunks
