# Local Hybrid RAG Document Assistant

A privacy-preserving, 100% local Retrieval-Augmented Generation (RAG) engine built to query complex cybersecurity and cloud architecture documentation without external APIs or cloud dependencies.

It combines **dense semantic search (ChromaDB + `nomic-embed-text`)** with **sparse lexical retrieval (`BM25`)** fused via **Reciprocal Rank Fusion (RRF)**, backed by **`qwen3:4b` via Ollama**, an automated **stratified synthetic evaluation suite**, and an adaptive **Streamlit** web interface.

---

## Key Features

- **Zero-Cloud Privacy:** All document parsing, embedding, vector storage, keyword indexing, and LLM generation run locally on-device via Ollama and ChromaDB.
- **Hybrid Retrieval (BM25 + Dense Vector RRF):** Fuses semantic similarity rankings with exact keyword and control-code matching (`rrf_k = 60`) so technical identifiers (e.g., `SEC01-BP02`, `RC.RP-06`, `AML.T0010`) and conceptual queries retrieve accurately.
- **Incremental Batched Ingestion:** Parses PDFs into 800-character chunks (80-character overlap), assigns deterministic `source:page:chunk` IDs, and embeds in batches of 50 to prevent local runner timeouts while skipping already-indexed chunks.
- **Document-Level Scope Filtering:** Query across the entire multi-PDF corpus simultaneously or restrict retrieval to specific PDFs via ChromaDB metadata filtering.
- **Stratified Synthetic Evaluation (`evaluate.py`):** Automatically samples substantive chunks equally across every indexed PDF, synthesizes ground-truth test questions, compares Vector-Only vs. Hybrid RRF **Hit@5**, measures retrieval/generation latency, and runs an **LLM-as-a-Judge** faithfulness check.
- **Adaptive Streamlit Dashboard (`app.py`):** Automatically adapts to the OS/browser Light or Dark display mode and provides live RAG Triad telemetry, expandable source citations, in-app PDF upload/indexing, and an interactive Evaluation Benchmarks tab.

---

## System Architecture

```text
PDF Documents (data/)
       |
       v
PyPDFDirectoryLoader + RecursiveCharacterTextSplitter (800 chars, 80 overlap)
       |
       +--> Ollama (nomic-embed-text) --> ChromaDB Persistent Vector Store (chroma/)
       |
       +--> In-Memory BM25 Index (rank_bm25)

User Query (+ Optional PDF Metadata Filter)
       |
       +--> Dense Vector Search (Top-2K) --+
       |                                   +--> Reciprocal Rank Fusion (RRF, k=60) --> Top-K Context Chunks
       +--> Sparse BM25 Retrieval (Top-2K) +                                                    |
                                                                                                v
                                                                                      Ollama (qwen3:4b)
                                                                                                |
                                                                                                +--> Grounded Answer + Page Citations
                                                                                                +--> LLM-as-a-Judge Faithfulness Check
```

---

## Empirical Evaluation Benchmarks

Evaluated across **1,916 indexed chunks** spanning **4 technical PDFs** (4 stratified synthetic queries per document = 16 queries total):
1. `NIST.CSWP.29.pdf` (NIST Cybersecurity Framework 2.0)
2. `owasp-genai-llm-top-10-2026-v1-0.pdf` (OWASP Top 10 for LLM Applications 2026)
3. `wellarchitected-operational-excellence-pillar.pdf` (AWS Well-Architected Operational Excellence Pillar)
4. `wellarchitected-security-pillar.pdf` (AWS Well-Architected Security Pillar)

| Metric | Dense Vector Only | Hybrid Search (BM25 + Vector RRF) |
| :--- | :---: | :---: |
| **Hit@5 Retrieval Accuracy** | 93.8% (15/16) | **100.0% (16/16)** |
| **Avg. Retrieval Latency** | 97.6 ms | **41.2 ms** |
| **Avg. Generation Latency (`qwen3:4b`)** | -- | **11.84 s** |
| **Answer Faithfulness (LLM Judge)** | -- | **93.8% (15/16)** |

Full per-query logs and summary metrics are saved in `benchmark_results.csv`, `benchmark_summary.json`, and `generated_eval_set.json`.

---

## Project Structure

```text
rag-tutorial-v2/
|-- app.py                        # Adaptive Streamlit UI (Q&A, PDF upload, telemetry & benchmarks)
|-- populate_database.py          # Batched PDF ingestion & deduplicated ChromaDB indexing
|-- query_data.py                 # CLI Hybrid RAG query runner (BM25 + Vector RRF)
|-- evaluate.py                   # Stratified synthetic benchmark & LLM-as-a-Judge evaluator
|-- get_embedding_function.py     # Local Ollama embedding configuration (nomic-embed-text)
|-- benchmark_summary.json        # Aggregated evaluation metrics
|-- benchmark_results.csv         # Per-query Hit@5, latency, and faithfulness breakdown
|-- generated_eval_set.json       # Reproducible synthetic Q&A test set
|-- requirements.txt              # Python dependencies
+-- data/                         # Source PDF corpus directory
```

---

## Setup & Usage

### 1. Prerequisites
Install [Ollama](https://ollama.com/) and pull the required local models:
```bash
ollama pull qwen3:4b
ollama pull nomic-embed-text
```

### 2. Install Python Dependencies
```bash
python -m venv venv
venv\\Scripts\\activate
pip install -r requirements.txt
```

### 3. Index Documents
Place your PDFs inside `data/` and build the local vector store:
```bash
python populate_database.py --reset
```
*(Run `python populate_database.py` without `--reset` later to incrementally index newly added PDFs.)*

### 4. Launch the Web Interface
```bash
streamlit run app.py
```

### 5. Run CLI Queries or Benchmarks
```bash
# Query directly from the terminal
python query_data.py "What are the best practices under SEC01-BP02 for securing the AWS account root user?"

# Run the automated evaluation suite
python evaluate.py
```
