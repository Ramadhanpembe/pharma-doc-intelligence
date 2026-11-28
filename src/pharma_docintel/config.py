import os
from pathlib import Path


# Where the GGUF models and chat exports live. Relative to where you run the app.
MODELS_DIR = Path(os.getenv("DOCINTEL_MODELS_DIR", "models"))
EXPORTS_DIR = Path(os.getenv("DOCINTEL_EXPORTS_DIR", "exports"))

# Open-source models, all quantized GGUF files on Hugging Face (repo, filename)
OS_MODELS = {
    "Mistral": ("TheBloke/Mistral-7B-Instruct-v0.2-GGUF", "mistral-7b-instruct-v0.2.Q4_K_M.gguf"),
    "Qwen": ("Qwen/Qwen2.5-7B-Instruct-GGUF", "qwen2.5-7b-instruct-q3_k_m.gguf"),
    "Phi": ("TheBloke/phi-2-GGUF", "phi-2.Q4_K_M.gguf"),
}

# The model used for page classification and query routing
DEFAULT_MODEL = os.getenv("DOCINTEL_MODEL", "Mistral")

# llama.cpp settings. -1 offloads every layer to the GPU (Metal/CUDA) when the
# build supports it, a CPU-only build just ignores it.
N_GPU_LAYERS = int(os.getenv("DOCINTEL_N_GPU_LAYERS", "-1"))
N_CTX = int(os.getenv("DOCINTEL_N_CTX", "4096"))
MAX_TOKENS = 256
TEMPERATURE = 0.7

EMBED_MODEL = "all-MiniLM-L6-v2"

# Chunking
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

# Retrieval
TOP_K = 4
ROUTE_CONFIDENCE = 0.7  # below this, search the global index instead of a single doc type

# A page longer than this gets cut before classification, so the prompt fits in n_ctx
CLASSIFY_MAX_CHARS = 3000

# OCR resolution for scanned pages (PyMuPDF default is 72, too low for Tesseract)
OCR_DPI = 200

DOC_TYPES = [
    "Cover Letter", "Certificate of Quality", "Packaging Specification",
    "BSE/TSE Declaration", "Material Description", "Supplier Qualification",
    "Chain of Custody"]

OTHER = "Other"
