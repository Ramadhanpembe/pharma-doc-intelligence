# Pharma Doc Intelligence

Chat with bundled pharmaceutical supplier PDFs, fully offline.

Suppliers send compliance packs as one long PDF: a cover letter, a certificate of quality, packaging specs, a BSE/TSE declaration and so on, all stapled together with no bookmarks and sometimes a scanned page or two. Finding one lot number means scrolling through dozens of pages. This project reads the bundle, works out which document each page belongs to, splits it into separate documents and lets you ask questions in plain language. Answers come back with the document type and page numbers they came from.

Everything runs locally with open-source models (Mistral 7B, Qwen 2.5 7B or Phi-2 through llama.cpp), so no document leaves the machine.

I built it during a Pfizer-sponsored document intelligence externship (May to July 2026). The sample bundle in `examples/` is made up; no externship data is in this repo.

## How it works

```
PDF(s) ──► text extraction ──► page classification ──► logical documents ──► chunks
           (PyMuPDF, Tesseract     (LLM, 7 doc types)      (consecutive pages      (500 tokens,
            OCR for scans)                                  of the same type)       100 overlap)
                                                                                       │
answer + sources ◄── LLM answer ◄── retrieval ◄── query routing ◄── FAISS indices ◄────┘
                     (cites type    (top-k=4)     (LLM guesses       (one global index +
                      and pages)                   the doc type)      one per doc type)
```

1. **Read.** PyMuPDF pulls the text from every page. If a page has no text layer it's treated as a scan and goes through Tesseract.
2. **Classify.** The LLM labels each page as one of: Cover Letter, Certificate of Quality, Packaging Specification, BSE/TSE Declaration, Material Description, Supplier Qualification, Chain of Custody, or Other.
3. **Split.** Consecutive pages with the same label (from the same file) become one logical document.
4. **Chunk and embed.** LlamaIndex's `SentenceSplitter` cuts each document into 500-token chunks with 100 tokens of overlap. `all-MiniLM-L6-v2` embeds them.
5. **Index.** FAISS keeps one index for everything plus one per document type.
6. **Route.** For each question the LLM guesses which document type holds the answer. If it's more than 70% sure, only that type's index is searched. Otherwise the global one is.
7. **Answer.** The top chunks go into the prompt with their type and page range, and the model is told to answer only from them and say where the answer came from.

## Setup

You need Python 3.12 or 3.13, [uv](https://docs.astral.sh/uv/) and Tesseract.

```bash
# Tesseract, for scanned pages
brew install tesseract          # macOS
sudo apt install tesseract-ocr  # Debian/Ubuntu

git clone https://github.com/Ramadhanpembe/pharma-doc-intelligence.git
cd pharma-doc-intelligence
uv sync

# Pull the models into models/ (Mistral ~4.4 GB, Qwen ~3.8 GB, Phi ~1.8 GB)
uv run docintel download                  # all three
uv run docintel download --models Mistral # or just one
```

On a Mac, llama-cpp-python builds with Metal and runs the models on the GPU. On Linux with an NVIDIA card, install the CUDA build of llama-cpp-python first (see the [llama-cpp-python docs](https://github.com/abetlen/llama-cpp-python#installation)) or the model will run on the CPU and be slow.

## Usage

### Chat app

```bash
uv run docintel app            # http://127.0.0.1:7860
uv run docintel app --share    # adds a public gradio.live link
```

Upload one or more PDFs, click **Process Docs** and wait while every page gets classified. The right panel then shows the document map (which pages are which document) and the type filter fills in. Ask away. You can pin a question to one document type, turn auto-routing off, change the number of chunks and switch models. **Export Chat** saves the conversation to `exports/`.

### Terminal

```bash
uv run python scripts/make_sample.py   # rebuilds examples/sample_supplier_bundle.pdf

uv run docintel ask examples/sample_supplier_bundle.pdf \
    -q "What is the lot number and expiration date?" \
    -q "How should the kit be stored?"
```

### Evaluation

```bash
uv run docintel eval examples/sample_supplier_bundle.pdf            # retrieval metrics
uv run docintel eval examples/sample_supplier_bundle.pdf --judge    # + answer quality, graded by you
```

The test questions are in `eval/tests.json`. Retrieval is scored automatically (Recall@K, Precision@K, MRR, hit rate) by checking whether the retrieved chunks come from the expected document types. With `--judge` the pipeline also generates answers and asks you, one by one, whether each is accurate, cited and grounded, the same manual check I used during the externship.

### Settings

Environment variables, all optional:

| Variable | Default | What it does |
|---|---|---|
| `DOCINTEL_MODEL` | `Mistral` | Model for classification and routing in the CLI (the app uses the dropdown) |
| `DOCINTEL_MODELS_DIR` | `models` | Where the GGUF files live |
| `DOCINTEL_N_GPU_LAYERS` | `-1` | Layers to offload to the GPU (`0` for CPU only) |
| `DOCINTEL_N_CTX` | `4096` | Context window. Raise it if you retrieve more than ~6 chunks |

Chunk size, top-k, the routing threshold and the document types are in `src/pharma_docintel/config.py`.

## Results from the externship

Measured on the real supplier bundle on a Colab T4 GPU with Mistral 7B, over one day of testing with three test questions. That's a small sample, so read the numbers as a sanity check, not a benchmark.

| Metric | Result |
|---|---|
| Recall@K | 100% (target was > 80%) |
| MRR | 1.0 |
| Precision@K | 33.3% |
| Hit rate | 100% |
| Answer accuracy | 100% |
| Citation accuracy | 66.7% |
| Factual consistency | 66.7% |
| Average response time | 197.9 s |
| LLM generation | 131.2 s average |

Local inference was the main bottleneck. The notebook offloaded only one layer to the GPU, sent prompts without the model's chat template (so Mistral rambled on until it hit the token limit), and routing adds a second LLM call per question. Precision is low because k=4 pulls in chunks from neighbouring documents even when the first hit is right.

Recall@K was counted per relevant chunk in the original notebook, which can overstate it when one question expects two document types. `evaluate_retrieval` now counts per expected document type.

### On the sample bundle

Running this repo on `examples/sample_supplier_bundle.pdf` (8 pages, the last one a scan) with Mistral 7B on an Apple Silicon Mac:

- all 8 pages classified correctly, 7 logical documents, page 8 read through OCR
- processing the bundle: about 10 seconds
- each answer, routing included: 4 to 7 seconds
- `docintel eval`: Recall@K 100%, Precision@K 33.3%, MRR 1.0, hit rate 100%

Routing still slips sometimes. In one run "What are the required storage conditions for this product?" was routed to the Certificate of Quality with 95% confidence, and the model replied that the context didn't have the answer. At least it said so instead of making something up. Turning auto-route off, or filtering to Cover Letter, gets the right answer.

## Design choices

- **all-MiniLM-L6-v2 for embeddings.** Small (384 dimensions, ~80 MB) and fast on a CPU. A bigger model would retrieve a bit better, but latency mattered more here.
- **In-memory FAISS, one index per document type.** No database server to run. I looked at ChromaDB and LlamaIndex's VectorStoreIndex, but plain FAISS was enough. The per-type indices are what make routing work: once the router picks "Certificate of Quality", the search can't drift into the packaging spec.
- **Sentence-aware chunks of 500 with 100 overlap.** Keeps sentences whole, and the overlap stops context getting cut at a chunk edge. Bigger chunks risked overflowing the 4096-token context.
- **Local GGUF models.** Supplier compliance files are sensitive, so nothing goes to an API and there's no inference bill. The cost is speed and some reasoning quality.
- **LLM routing.** It's an extra model call per question, which I accepted for the accuracy gain on bundles with seven document types.

## Limitations

- Classification is one LLM call per page, so processing a long bundle takes a while on a laptop.
- OCR only runs when a page has no text layer at all. A page with a few stray characters on top of a scan won't be OCR'd.
- Questions that span several document types ("summarize this bundle") get thin answers, since only k chunks are retrieved and routing picks one type.
- Routing can pick the wrong type when a question really belongs to two.
- Indices live in memory. Restarting the app means processing the PDFs again.
- The app holds one document store, so it's meant for one person at a time.

## Project layout

```
src/pharma_docintel/
  config.py       models, document types, chunk and retrieval settings
  schema.py       PageInfo, LogicalDoc, ChunkMetadata
  llm.py          model download, llama.cpp loading, embedding model
  ingest.py       PDF reading, OCR fallback, splitting into logical documents
  classify.py     page classification and query routing prompts
  chunking.py     sentence-aware chunking
  retriever.py    FAISS indices and routed retrieval
  generate.py     answer prompt with sources
  store.py        EnhancedDocumentStore, ties the pipeline together
  evaluation.py   retrieval metrics, human-judged answer quality, timings
  app.py          Gradio chat app
  cli.py          docintel command
notebooks/
  colab_pipeline.ipynb   the original Colab notebook this package came from
scripts/make_sample.py   builds the fictional sample bundle
eval/tests.json          evaluation questions
tests/                   unit tests (no model download needed)
```

## Changes from the notebook

The notebook in `notebooks/` still runs on Colab as it was. While moving it into a package I fixed a few things:

- The model dropdown and temperature slider weren't passed through to the answer step, so every answer used Mistral. They are now, and the chosen model also classifies the pages.
- Each logical document took the ID of the document after it. Each one now keeps its own.
- Page numbers restarted at 0 for every uploaded file. They're now 1-based and keep counting across files, and a new file always starts a new document.
- The classifier and router spelled types differently ("Certificate Of Quality" vs "Certificate of Quality"), so routing never matched some type indices. Both now map to the same names, and anything unrecognised becomes "Other".
- Asking for more chunks than an index held made FAISS return `-1`, which silently pulled in the last chunk. `k` is now capped.
- Prompts were sent as raw text completion, so the model often carried on writing the prompt ("Response: ...") instead of answering. They now go through `create_chat_completion`, which applies the chat template stored in each GGUF file. On the sample bundle this fixed a misclassified cover letter and cut processing from about 65 seconds to 10.
- The router now finds the JSON inside a chatty reply instead of failing on it, and long pages are trimmed before classification so they fit the context window.
- Relevance was `(max - d) / max`, which always gave the furthest chunk 0%, and a single result 0% too. Since MiniLM embeddings are unit length, the L2 distance now converts to cosine similarity, so 40% means the same thing on every question.
- OCR renders scans at 200 DPI instead of 72, and models download with `huggingface_hub` instead of `wget`.

## Running the tests

```bash
uv run pytest
```

The tests use a fake embedder and patch the LLM calls, so they don't need any model downloaded.

## License

MIT, see [LICENSE](LICENSE).
