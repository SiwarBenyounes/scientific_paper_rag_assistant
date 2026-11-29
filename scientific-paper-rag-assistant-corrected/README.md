# Scientific Paper RAG Assistant

A production-grade **Retrieval-Augmented Generation (RAG)** system engineered for complex scientific literature—handling multi-column academic PDFs, ruled statistical tables, exact biomedical/ML terminology, hybrid dense-sparse retrieval with ONNX cross-encoder reranking, strict inline citations, and an automated LLM-as-a-Judge evaluation suite.

> **Live Demo:** _Add your Streamlit Community Cloud URL here after Step 7 deployment_  
> **API Docs (Swagger):** _Add your `https://<render-app>.onrender.com/docs` URL here_

---

## System Architecture

```text
┌─────────────────────────────┐         REST / JSON         ┌──────────────────────────────────────────┐
│  Streamlit Research UI      │ ──────────────────────────▶ │  FastAPI Backend (Render Free Tier)      │
│  (Streamlit Cloud)          │                             │  backend/main.py                         │
│                             │ ◀────────────────────────── │                                          │
│ • PDF Upload & Corpus Mgmt  │   Answers + Citations +     │  ┌────────────────────────────────────┐  │
│ • Side-by-Side Evidence     │   Rank Diagnostics          │  │ Scientific PDF Parser              │  │
│ • Highlighted Excerpts      │                             │  │ PyMuPDF4LLM (2-col) + pdfplumber   │  │
│ • Eval Benchmark Dashboard  │                             │  └─────────────────┬──────────────────┘  │
└─────────────────────────────┘                             │                    ▼                     │
                                                            │  ┌────────────────────────────────────┐  │
                                                            │  │ Hybrid Index & Retrieval Engine    │  │
                                                            │  │ • ChromaDB (MiniLM-L6-v2, local)   │  │
                                                            │  │ • BM25Okapi (scientific tokenizer) │  │
                                                            │  │ • Reciprocal Rank Fusion (k=60)    │  │
                                                            │  │ • FlashRank ONNX Reranker (~40 MB) │  │
                                                            │  └─────────────────┬──────────────────┘  │
                                                            │                    ▼                     │
                                                            │  ┌────────────────────────────────────┐  │
                                                            │  │ Grounded Groq Synthesis            │  │
                                                            │  │ • Groq Chat Completions API        │  │
                                                            │  │ • Structured JSON + [Title,Sec,Pg] │  │
                                                            │  │ • Insufficient-evidence guardrail  │  │
                                                            │  └────────────────────────────────────┘  │
                                                            └──────────────────────────────────────────┘
```

---

## Key Engineering Highlights

1. **Layout-Aware Scientific PDF Parsing (`backend/core/pdf_parser.py`):**
   - Uses `pymupdf4llm` to preserve multi-column reading order and mathematical formulas, paired with `pdfplumber` to extract ruled statistical tables as **atomic `table` chunks** (preventing mid-row splits across `p-values`, confidence intervals, and `±` metrics).
   - Tracks scientific section transitions (`Abstract`, `Methodology`, `Results`, `Discussion`), repairs soft line-wrap hyphens without corrupting math signs, excludes noisy `References` by default, and attaches full provenance metadata to every chunk.
2. **Hybrid Search + Reciprocal Rank Fusion + ONNX Reranking (`backend/core/retriever.py`):**
   - Combines **ChromaDB** cosine similarity (`sentence-transformers/all-MiniLM-L6-v2`, local 384-dimensional embeddings) with **BM25Okapi** using a custom scientific tokenizer that preserves compound IDs (`BNT162b2`, `SARS-CoV-2`) and decimals (`0.001`).
   - Reconstructs BM25 directly from persistent ChromaDB on startup so dense and sparse indexes never drift.
   - Fuses candidates via **RRF** ($k=60$) and re-scores with **FlashRank** (`ms-marco-MiniLM-L-12-v2` quantized ONNX, ~40 MB footprint—fitting comfortably within Render's **512 MB RAM** free tier without PyTorch OOM crashes).
3. **Strict Grounding & Anti-Hallucination Guardrail (`backend/core/rag_pipeline.py`):**
   - Enforces structured JSON output requiring verbatim `[Paper Title, Section, Page X]` inline citations for every claim and sets `insufficient_evidence: true` with an explicit explanation whenever evidence is absent.
4. **Local Embeddings and Groq Generation (`backend/core/local_embedder.py`, `backend/core/groq_client.py`):**
   - Embeddings run locally and are cached in memory; answer generation and evaluation use Groq chat completions with structured JSON output.
5. **Automated RAG Evaluation Suite (`evaluation/comprehensive.py` & `evaluation/run_eval.py`):**
   - Compares Dense, BM25, Hybrid RRF, and Hybrid RRF + FlashRank using the same isolated PDF corpus and questions.
   - Reports exact-chunk Recall@K, Precision@K, MRR, nDCG@K; LLM-judged generation metrics; citation and abstention quality; latency, P95, and token counts.
   - Keeps retrieval, generation, judge, and operational outcomes separate; unavailable quality scores stay null.
   - Records per-stage failures, prompt/schema fingerprints, retrieved chunk IDs, and FlashRank initialization/tokenization/ONNX timings.
   - Uses paired bootstrap intervals over valid matched quality scores and every planned case for operational success.

---

## Automated RAG Benchmark Results

Run `python evaluation/run_eval.py` to create a new run directory under
`evaluation/reports/runs/<run_id>/`; prior reports and artifacts are not overwritten.
Each run contains the Markdown/JSON report, per-question and summary CSV, charts,
and stage diagnostics. The default benchmark uses the
frozen 36-question `evaluation/test_dataset_expanded_v1.json`; its settings are
recorded in `evaluation/benchmark_config_expanded_v1.json`. Answerable items
carry manually checked chunk IDs, while unanswerable items are excluded from
retrieval-ranking metrics. Generation and judge failures do not invalidate
completed retrieval results; the report includes metric sample sizes and a
question-ID/stage failure report.

---


## Corrected configuration and evaluation notes

- `backend/config.py` is the single source of truth for chunking: 900 characters, 150 overlap, references excluded. Production ingestion, parser defaults, the comprehensive benchmark, and RAGAS all import these values.
- Citation tags are validated against the exact retrieved source tags. Invalid or missing citations cause a safe insufficient-evidence response; malformed model JSON is never returned as a user answer.
- RAGAS runs write an atomic checkpoint after each case. Resume a compatible run with `--resume`; the checkpoint is rejected if the dataset hash, PDF paths, or top-K differ. Existing generated answers and contexts are reused so judge-rate-limit failures do not trigger answer regeneration.
- RAGAS dependencies are isolated in `requirements-evaluation.txt`; they are not installed in the lightweight Render backend image.
- The ZIP intentionally excludes local ChromaDB indexes, model caches, `.env` secrets, and the bundled Node.js executable/distribution. Re-ingest PDFs after extraction to build a fresh index with the shared chunking configuration.

Install evaluation dependencies locally with:

```powershell
python -m pip install -r requirements-backend.txt
python -m pip install -r requirements-evaluation.txt
```

Run RAGAS and resume after a quota interruption with:

```powershell
python -m evaluation.run_ragas --pdf data/raw_pdfs/sample_paper.pdf --dataset evaluation/test_dataset_expanded_v1.json --top-k 4
python -m evaluation.run_ragas --pdf data/raw_pdfs/sample_paper.pdf --dataset evaluation/test_dataset_expanded_v1.json --top-k 4 --resume
```

## Repository Structure

```text
├── backend/
│   ├── config.py                    # Pydantic Settings (.env loader + validation)
│   ├── main.py                      # FastAPI server (/health, /papers, /query, /evaluation/latest)
│   ├── schemas/rag.py               # Typed Pydantic API contracts
│   └── core/
│       ├── groq_client.py           # Groq generation adapter
│       ├── local_embedder.py        # Cached, batched local MiniLM embeddings
│       ├── pdf_parser.py            # Multi-column & statistical table chunker
│       ├── retriever.py             # ChromaDB + BM25 + RRF + FlashRank reranker
│       └── rag_pipeline.py          # Grounded synthesis + inline citations
├── frontend/
│   ├── app.py                       # Interactive Streamlit research workspace
│   ├── requirements.txt             # Lean deps for Streamlit Community Cloud
│   └── .streamlit/config.toml       # UI theme configuration
├── evaluation/
│   ├── evaluator.py                 # Legacy focused evaluator used by unit tests
│   ├── comprehensive.py             # Retrieval/generation/citation/abstention metrics
│   ├── run_eval.py                  # Four-way corpus-isolated benchmark runner
│   ├── test_dataset.json            # Original 8-question dataset
│   ├── test_dataset_expanded_review.json # Reviewed 36-question benchmark dataset
│   ├── test_dataset_expanded_v1.json # Frozen expanded benchmark dataset
│   ├── benchmark_config_expanded_v1.json # Frozen run settings and provenance
│   └── reports/runs/<run_id>/        # Immutable run-specific reports and diagnostics
├── scripts/                         # Step-by-step smoke & live verification scripts
├── tests/                           # Fast offline unit & FastAPI integration tests
├── render.yaml                      # Render Free Web Service IaC blueprint
├── requirements.txt                 # Full local development dependencies
├── requirements-backend.txt         # Lean backend dependencies for Render
└── .env.example                     # Environment variable template
```

The comprehensive benchmark compares Dense, BM25, Hybrid RRF, and Hybrid RRF +
FlashRank. It uses each question's exact `relevant_chunk_ids` for retrieval
relevance and the dataset's `ground_truth` for answer evaluation. Configurations
are run in a fixed-seed, question-paired order, each against a fresh temporary
index built only from the evaluation PDF corpus. Initialization is recorded
separately from steady-state retrieval timing. Bootstrap intervals use valid
matched quality scores, while operational-success comparisons include every
planned question. Per-case traces, judge rationales, failures, and limitations
are included in each generated report.

---

## Local Quickstart

```bash
# 1. Clone & set up Python 3.11+ virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\Activate.ps1
pip install --upgrade pip && pip install -r requirements.txt

# 2. Configure environment variables
cp .env.example .env
# Add your Groq key to GROQ_API_KEY in .env

# 3. Run offline unit & API integration tests
python -m unittest discover -s tests -v

# 4. Run the comprehensive, corpus-isolated RAG evaluation benchmark
python evaluation/run_eval.py

# 5. Start FastAPI backend (Terminal 1)
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload

# 6. Start Streamlit frontend (Terminal 2)
streamlit run frontend/app.py
```

---

## Free Cloud Deployment Architecture ($0 / No Credit Card)

1. **Backend (FastAPI + ChromaDB + FlashRank) on Render:**
   - Uses `render.yaml` (`plan: free`, `requirements-backend.txt`, `--workers 1` for 512 MB RAM safety, health check `/health`).
   - Add `GROQ_API_KEY` in Render Environment Variables.
2. **Frontend (Streamlit) on Streamlit Community Cloud:**
   - Connects to GitHub repo with Main file path `frontend/app.py` (automatically installs lean `frontend/requirements.txt`).
   - Add `API_BASE_URL = "https://<your-render-service>.onrender.com"` in Streamlit App Secrets.

---

## FastAPI Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | Service health, indexed paper/chunk counts, active Groq and embedding models |
| `GET` | `/papers` | List all indexed papers with section and table counts |
| `POST` | `/papers/ingest` | Parse PDF (2-column + tables), embed, and upsert into ChromaDB + BM25 |
| `DELETE` | `/papers/{paper_id}` | Remove paper chunks from ChromaDB and refresh BM25 |
| `POST` | `/query` | Hybrid search + RRF + FlashRank + grounded synthesis with citations |
| `GET` | `/evaluation/latest` | Serve latest automated benchmark report (`latest_benchmark.json`) |
