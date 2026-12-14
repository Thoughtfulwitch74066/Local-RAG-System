import html
import json
import os
import re
import time
import pandas as pd
import streamlit as st
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.retrievers import BM25Retriever
from langchain_ollama import OllamaLLM

from get_embedding_function import get_embedding_function
from populate_database import DATA_PATH, add_to_chroma, load_documents, split_documents
from query_data import CHROMA_PATH, PROMPT_TEMPLATE

st.set_page_config(
    page_title="Local Hybrid RAG Engine",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Rich SaaS visual layer (adaptive to Light & Dark OS modes)
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2.5rem;
        max-width: 1220px;
    }
    /* Deep Navy-Cobalt-Teal Hero Banner */
    .hero-header {
        padding: 1.65rem 2rem;
        border-radius: 14px;
        background: linear-gradient(125deg, #0F172A 0%, #1E3A8A 58%, #0F766E 100%);
        border: 1px solid rgba(59, 130, 246, 0.45);
        box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.18);
        margin-bottom: 1.5rem;
    }
    .hero-eyebrow {
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #93C5FD;
        margin-bottom: 0.35rem;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        color: #FFFFFF;
        margin: 0 0 0.4rem 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        font-size: 0.96rem;
        color: #E2E8F0;
        margin: 0;
        line-height: 1.5;
    }
    .stat-pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.65rem;
        margin-top: 1.1rem;
    }
    .stat-pill {
        font-size: 0.8rem;
        font-weight: 600;
        padding: 0.32rem 0.8rem;
        border-radius: 999px;
        background-color: rgba(255, 255, 255, 0.12);
        color: #FFFFFF;
        border: 1px solid rgba(255, 255, 255, 0.25);
        backdrop-filter: blur(4px);
    }
    /* Sidebar Section Headers */
    .sidebar-card-title {
        font-size: 0.85rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #2563EB;
        border-bottom: 2px solid rgba(37, 99, 235, 0.25);
        padding-bottom: 0.35rem;
        margin-bottom: 0.75rem;
    }
    /* Synthesized Answer Card */
    .answer-card {
        background: linear-gradient(180deg, rgba(37, 99, 235, 0.07) 0%, rgba(15, 118, 110, 0.04) 100%);
        border: 1px solid rgba(37, 99, 235, 0.3);
        border-left: 5px solid #2563EB;
        border-radius: 12px;
        padding: 1.4rem 1.65rem;
        margin: 0.75rem 0 1.4rem 0;
        color: var(--text-color);
        line-height: 1.7;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
    }
    /* Evidence Chunk Box */
    .source-box {
        background-color: rgba(13, 148, 136, 0.06);
        border: 1px solid rgba(13, 148, 136, 0.28);
        border-left: 4px solid #0D9488;
        padding: 1rem 1.2rem;
        margin-bottom: 0.5rem;
        color: var(--text-color);
        font-size: 0.88rem;
        border-radius: 8px;
        white-space: pre-wrap;
        line-height: 1.6;
    }
    /* Metric Cards */
    div[data-testid="stMetric"] {
        background: linear-gradient(180deg, rgba(37, 99, 235, 0.08) 0%, rgba(13, 148, 136, 0.04) 100%);
        border: 1px solid rgba(37, 99, 235, 0.28);
        border-top: 4px solid #2563EB;
        padding: 0.85rem 1.05rem;
        border-radius: 10px;
    }
    /* Sample Query Buttons: Wrap Text Cleanly */
    div[data-testid="stHorizontalBlock"] button[kind="secondary"] {
        height: auto !important;
        min-height: 3.4rem !important;
        white-space: normal !important;
        text-align: left !important;
        line-height: 1.35 !important;
        padding: 0.6rem 0.85rem !important;
        border: 1px solid rgba(37, 99, 235, 0.28) !important;
        background-color: rgba(37, 99, 235, 0.04) !important;
        font-size: 0.84rem !important;
    }
    div[data-testid="stHorizontalBlock"] button[kind="secondary"]:hover {
        border-color: #2563EB !important;
        background-color: rgba(37, 99, 235, 0.1) !important;
    }
    /* Primary Run Query Button */
    button[kind="primary"] {
        background: linear-gradient(90deg, #1D4ED8 0%, #0F766E 100%) !important;
        color: #FFFFFF !important;
        border: none !important;
        font-weight: 600 !important;
        height: 2.75rem !important;
        border-radius: 8px !important;
    }
    button[kind="primary"]:hover {
        opacity: 0.92 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

JUDGE_PROMPT = """
You are an impartial RAG faithfulness evaluator.
Determine if the ANSWER is strictly supported by the CONTEXT without fabricating external facts.
Reply with ONLY '1' if fully grounded in the context, or '0' if it hallucinates or contradicts the context.

CONTEXT:
{context}

ANSWER:
{answer}

SCORE (1 or 0):
"""


@st.cache_resource
def load_vector_db():
    embedding_function = get_embedding_function()
    return Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)


@st.cache_resource
def load_bm25_index(_db: Chroma, doc_count: int):
    stored = _db.get(include=["documents", "metadatas"])
    all_docs = [
        Document(page_content=text, metadata=meta or {})
        for text, meta in zip(stored["documents"], stored["metadatas"])
    ]
    if not all_docs:
        return None
    retriever = BM25Retriever.from_documents(all_docs)
    retriever.k = 15
    return retriever


def retrieve_documents(
    db: Chroma,
    bm25_retriever: BM25Retriever | None,
    query_text: str,
    mode: str,
    k: int = 5,
    selected_sources: list[str] | None = None,
) -> list[Document]:
    chroma_filter = {"source": {"$in": selected_sources}} if selected_sources else None

    if mode == "Vector Search Only" or bm25_retriever is None:
        return db.similarity_search(query_text, k=k, filter=chroma_filter)

    rrf_k = 60
    vector_results = db.similarity_search(query_text, k=k * 2, filter=chroma_filter)

    raw_bm25 = bm25_retriever.invoke(query_text)
    if selected_sources:
        bm25_results = [
            d for d in raw_bm25 if d.metadata.get("source") in selected_sources
        ]
    else:
        bm25_results = raw_bm25

    fused_scores: dict[str, float] = {}
    doc_map: dict[str, Document] = {}

    for rank, doc in enumerate(vector_results):
        doc_id = doc.metadata.get("id", doc.page_content[:50])
        doc_map[doc_id] = doc
        fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank + 1)

    for rank, doc in enumerate(bm25_results):
        doc_id = doc.metadata.get("id", doc.page_content[:50])
        doc_map[doc_id] = doc
        fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank + 1)

    sorted_ids = sorted(fused_scores.keys(), key=lambda x: fused_scores[x], reverse=True)
    return [doc_map[doc_id] for doc_id in sorted_ids[:k]]


def strip_thinking(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def format_source_label(chunk_id: str) -> str:
    parts = chunk_id.split(":")
    if len(parts) >= 3:
        filename = os.path.basename(parts[0])
        page_num = int(parts[1]) + 1 if parts[1].isdigit() else parts[1]
        chunk_idx = parts[2]
        return f"{filename}  |  Page {page_num}  |  Chunk #{chunk_idx}"
    return chunk_id


def main():
    db = load_vector_db()
    corpus_count = db._collection.count()
    bm25_retriever = load_bm25_index(db, corpus_count)

    stored_meta = db.get(include=["metadatas"])["metadatas"] or []
    available_sources = sorted(
        {m.get("source") for m in stored_meta if m and m.get("source")}
    )

    if "query_input" not in st.session_state:
        st.session_state.query_input = ""

    # Sidebar: Controls & Ingestion
    with st.sidebar:
        st.markdown('<div class="sidebar-card-title">Retrieval Controls</div>', unsafe_allow_html=True)
        retrieval_mode = st.radio(
            "Retrieval Strategy",
            ["Hybrid (BM25 + Vector RRF)", "Vector Search Only"],
            index=0,
        )
        selected_sources = st.multiselect(
            "Filter by Document (empty = all)",
            options=available_sources,
            format_func=os.path.basename,
            default=[],
        )
        top_k = st.slider("Top-K Context Chunks", min_value=2, max_value=8, value=5)
        run_faithfulness = st.checkbox(
            "Verify Groundedness (LLM Judge)", value=True
        )

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="sidebar-card-title">Knowledge Base Ingestion</div>', unsafe_allow_html=True)
        uploaded_files = st.file_uploader(
            "Upload PDF documents", type=["pdf"], accept_multiple_files=True
        )
        if uploaded_files and st.button("Index Uploaded PDFs", use_container_width=True):
            os.makedirs(DATA_PATH, exist_ok=True)
            for uf in uploaded_files:
                file_path = os.path.join(DATA_PATH, uf.name)
                with open(file_path, "wb") as f:
                    f.write(uf.getbuffer())
            with st.spinner("Chunking and embedding PDFs into ChromaDB..."):
                docs = load_documents()
                chunks = split_documents(docs)
                add_to_chroma(chunks)
                st.cache_resource.clear()
            st.success("Indexing complete. Reloading corpus.")
            st.rerun()

    # Hero Banner
    scope_label = (
        f"{len(selected_sources)} Selected PDF(s)"
        if selected_sources
        else f"All {len(available_sources)} Indexed PDFs"
    )
    st.markdown(
        f"""
        <div class="hero-header">
            <div class="hero-eyebrow">Privacy-First Enterprise Knowledge Engine</div>
            <div class="hero-title">Local Hybrid RAG Document Assistant</div>
            <p class="hero-subtitle">
                Zero-cloud retrieval-augmented generation combining dense semantic embeddings with sparse BM25 Reciprocal Rank Fusion.
            </p>
            <div class="stat-pill-row">
                <span class="stat-pill">Corpus: {corpus_count:,} Chunks</span>
                <span class="stat-pill">Scope: {scope_label}</span>
                <span class="stat-pill">Generator: qwen3:4b</span>
                <span class="stat-pill">Embeddings: nomic-embed-text</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_qa, tab_bench = st.tabs(["Document Q&A", "Evaluation Benchmarks"])

    with tab_qa:
        with st.container(border=True):
            st.caption("Quick Sample Queries — Click to Populate")
            sample_cols = st.columns(3)
            samples = [
                "What are the best practices under SEC01-BP02 for securing the root user?",
                "What is declared when incident recovery ends per RC.RP-06?",
                "What is SEC08-BP03 and how does it protect data at rest?",
            ]
            for col, sample_q in zip(sample_cols, samples):
                if col.button(sample_q, use_container_width=True):
                    st.session_state.query_input = sample_q

            input_col, btn_col = st.columns([5, 1], vertical_alignment="bottom")
            with input_col:
                query_text = st.text_input(
                    "Ask a technical question:",
                    key="query_input",
                    placeholder="Enter a question about your indexed security or architecture documents...",
                )
            with btn_col:
                run_clicked = st.button("Run Query", type="primary", use_container_width=True)

        if run_clicked and query_text.strip():
            if corpus_count == 0:
                st.error("The vector database is empty. Upload a PDF in the sidebar first.")
                return

            # 1. Retrieval
            t0 = time.perf_counter()
            results = retrieve_documents(
                db,
                bm25_retriever,
                query_text,
                retrieval_mode,
                k=top_k,
                selected_sources=selected_sources or None,
            )
            retrieval_ms = (time.perf_counter() - t0) * 1000

            if not results:
                st.warning("No matching chunks found in the selected document scope.")
                return

            context_text = "\n\n---\n\n".join([doc.page_content for doc in results])
            prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE).format(
                context=context_text, question=query_text
            )

            # 2. Generation
            llm = OllamaLLM(model="qwen3:4b")
            with st.spinner("Generating grounded response via qwen3:4b..."):
                t1 = time.perf_counter()
                raw_answer = llm.invoke(prompt)
                gen_s = time.perf_counter() - t1
                answer = strip_thinking(raw_answer)

            # 3. Groundedness Verification
            grounded_label = "Skipped"
            if run_faithfulness:
                with st.spinner("Verifying faithfulness against retrieved chunks..."):
                    judge_input = ChatPromptTemplate.from_template(JUDGE_PROMPT).format(
                        context=context_text, answer=answer
                    )
                    judge_raw = strip_thinking(llm.invoke(judge_input))
                    is_grounded = "1" in judge_raw.splitlines()[-1]
                    grounded_label = (
                        "Grounded (1/1)" if is_grounded else "Review Needed (0/1)"
                    )

            st.markdown("<br>", unsafe_allow_html=True)

            # Telemetry Metric Cards
            col1, col2, col3, col4 = st.columns(4)
            col1.metric(
                "Retrieval Mode",
                "Hybrid RRF" if "Hybrid" in retrieval_mode else "Vector Only",
            )
            col2.metric("Retrieval Latency", f"{retrieval_ms:.1f} ms")
            col3.metric("Generation Time", f"{gen_s:.1f} s")
            col4.metric("Faithfulness Check", grounded_label)

            # Grounded Answer Section
            st.subheader("Synthesized Answer")
            st.markdown(f'<div class="answer-card">{answer}</div>', unsafe_allow_html=True)

            # Retrieved Evidence Chunks
            st.subheader(f"Retrieved Evidence ({len(results)} Chunks)")
            for idx, doc in enumerate(results, start=1):
                chunk_id = doc.metadata.get("id", "Unknown Source")
                readable_title = format_source_label(chunk_id)
                escaped_content = html.escape(doc.page_content)
                with st.expander(f"Evidence {idx}  —  {readable_title}", expanded=(idx == 1)):
                    st.markdown(
                        f'<div class="source-box">{escaped_content}</div>',
                        unsafe_allow_html=True,
                    )

    with tab_bench:
        st.subheader("Offline Retrieval & Groundedness Benchmarks")
        if os.path.exists("benchmark_summary.json"):
            with open("benchmark_summary.json", "r", encoding="utf-8") as f:
                summary = json.load(f)

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Evaluated PDFs", f"{summary.get('evaluated_pdfs', 1)}")
            m2.metric("Indexed Chunks", f"{summary['corpus_chunks']:,}")
            m3.metric(
                "Hybrid Hit@5",
                f"{summary['hybrid_hit_rate_at_5_pct']}%",
                delta=f"+{round(summary['hybrid_hit_rate_at_5_pct'] - summary['vector_hit_rate_at_5_pct'], 1)}% vs Vector",
            )
            m4.metric("Hybrid Latency", f"{summary['avg_hybrid_retrieval_ms']} ms")
            m5.metric("Faithfulness", f"{summary['faithfulness_rate_pct']}%")

            chart_df = pd.DataFrame(
                {
                    "Retrieval Strategy": ["Dense Vector Only", "Hybrid (BM25 + Vector RRF)"],
                    "Hit@5 Accuracy (%)": [
                        summary["vector_hit_rate_at_5_pct"],
                        summary["hybrid_hit_rate_at_5_pct"],
                    ],
                }
            ).set_index("Retrieval Strategy")

            st.markdown("#### Hit@5 Accuracy Comparison")
            st.bar_chart(chart_df, color="#2563EB", height=260)

            if os.path.exists("benchmark_results.csv"):
                st.markdown("#### Per-Query Evaluation Log")
                df = pd.read_csv("benchmark_results.csv")
                st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.info(
                "Run `python evaluate.py` first to generate benchmark_summary.json and benchmark_results.csv."
            )


if __name__ == "__main__":
    main()