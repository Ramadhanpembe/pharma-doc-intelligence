import json
import re

from .config import CLASSIFY_MAX_CHARS, DEFAULT_MODEL, DOC_TYPES, OTHER
from .llm import get_llama_response


def clean_doc_type(response):
    """Map whatever the LLM replied to one of DOC_TYPES, or Other.

    Both the page classifier and the query router go through here, so the
    index keys and the routed type always use the same spelling.
    """
    cleaned = (
        response.strip()
        .replace('"', '')
        .replace('`', '')
        .replace('*', '')
        .replace("\n", " ")
        .replace(".", "")
        .lower()
        .strip()
    )
    for doc_type in DOC_TYPES:
        if doc_type.lower() in cleaned:
            return doc_type
    return OTHER


def classify_document_type(text, model=DEFAULT_MODEL):
    if not text.strip():
        return OTHER

    prompt = f"""
    You are a strict pharmaceutical document classifier. Based on the page
    content below, classify it into exactly ONE of these document types:

    - Cover Letter: A formal letter (often starting with "To Whom It
      May Concern") discussing product information or storage conditions.
    - Certificate of Quality: Contains lot numbers, manufacture dates,
      expiration dates, and test results (autoclave, gamma irradiation).
    - Packaging Specification: Describes packaging components, materials,
      part numbers, and configuration change history.
    - BSE/TSE Declaration: A declaration about animal-origin materials
      and transmissible spongiform encephalopathy compliance.
    - Material Description: Lists materials of construction, sterilization
      compatibility, and physical properties of a product.
    - Supplier Qualification: Contains supplier audit history,
      certifications (ISO 9001, ISO 13485), and approved product lists.
    - Chain of Custody: Lists manufactured assemblies, traceability
      information, and the manufacturing-to-shipment flow.
    - Other: Use ONLY if the content does not match any of the above.

    Each of the given types should be exclusive in your response. No more
    than one response allowed!

    Page Content:
    {text[:CLASSIFY_MAX_CHARS]}

    Respond with ONLY the document type name. No explanation. No commentaries,
    only a document type. The document type should be your only response, neither
    preceded nor followed by anything.

    Example Response:

    Supplier Qualification
    """
    response = get_llama_response(prompt, model=model, temperature=0.1, max_tokens=32)
    return clean_doc_type(response)


def predict_query_document_type(query, model=DEFAULT_MODEL):
    prompt = f"""Analyze this query and predict which pharmaceutical document type
    would most likely contain the answer.

    Query: "{query}"

    Choose the MOST LIKELY type from:
    - Cover Letter: Formal letters about product information or storage conditions
    - Certificate of Quality: Lot numbers, manufacture/expiration dates, test results
    - Packaging Specification: Packaging components, materials, part numbers
    - BSE/TSE Declaration: Animal-origin material declarations, TSE compliance
    - Material Description: Materials of construction, sterilization compatibility
    - Supplier Qualification: Supplier audits, ISO certifications, approved products
    - Chain of Custody: Manufactured assemblies, traceability, shipment flow
    - Other: General or unclear queries

    Respond in JSON format:
    {{"type": "DocumentType", "confidence": 0.85}}

    Confidence should be between 0.0 and 1.0. Reply with the JSON only, no explanation."""

    try:
        response = get_llama_response(prompt, model=model, temperature=0.1, max_tokens=128)
        # Local models like to add a sentence around the JSON, so pull out the {...} part
        match = re.search(r"\{.*?\}", response, re.S)
        result = json.loads(match.group(0)) if match else {}
        predicted = result.get("type", OTHER)
        confidence = float(result.get("confidence", 0.0))
        return clean_doc_type(str(predicted)), confidence
    except Exception as e:
        print(f"Query routing error: {e}")
        return OTHER, 0.0
