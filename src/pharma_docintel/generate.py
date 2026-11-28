from .config import DEFAULT_MODEL, TEMPERATURE
from .llm import get_llama_response


def build_context(retrieved_chunks):
    context_parts = []
    sources = []

    for chunk_meta, score in retrieved_chunks:
        context_parts.append(
            f"[From {chunk_meta.doc_type}, Pages {chunk_meta.page_start}-{chunk_meta.page_end}]"
        )
        context_parts.append(chunk_meta.text)
        context_parts.append("")

        sources.append({
            'doc_type': chunk_meta.doc_type,
            'pages': f"{chunk_meta.page_start}-{chunk_meta.page_end}",
            'relevance': f"{score:.2%}",
            'preview': chunk_meta.text[:100] + "..."
        })

    return "\n".join(context_parts), sources


def generate_answer_with_sources(query, retrieved_chunks, model=DEFAULT_MODEL, temperature=TEMPERATURE):
    if not retrieved_chunks:
        return {
            'answer': "I couldn't find relevant information to answer your question.",
            'sources': [],
            'confidence': 0.0
        }

    context, sources = build_context(retrieved_chunks)

    prompt = f"""You are answering questions about pharmaceutical documentation
    including certificates of quality, packaging specifications, and compliance
    declarations. Use the provided context to answer the question accurately.
    Be specific and cite which document type and pages support your answer.

    Context:
    {context}

    Question: {query}

    Instructions:
    1. Answer based ONLY on the provided context
    2. Mention which document type(s) contain the information
    3. Be concise but complete
    4. If the context doesn't contain enough information, say so

    Answer:"""

    try:
        response = get_llama_response(prompt, model=model, temperature=temperature)
        answer = response.strip()

        avg_score = sum(s for _, s in retrieved_chunks) / len(retrieved_chunks)

        return {
            'answer': answer,
            'sources': sources,
            'confidence': avg_score,
            'chunks_used': len(retrieved_chunks)
        }
    except Exception as e:
        print(f"Answer generation error: {e}")
        return {
            'answer': f"Error generating answer: {str(e)}",
            'sources': sources,
            'confidence': 0.0
        }
