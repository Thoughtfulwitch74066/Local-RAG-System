from collections import defaultdict
import csv
import json
import random
import re
import time
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.retrievers import BM25Retriever
from langchain_ollama import OllamaLLM

from get_embedding_function import get_embedding_function
from query_data import CHROMA_PATH, PROMPT_TEMPLATE

QUESTION_GEN_PROMPT = """
Read the document excerpt below and write ONE specific, factual question that can be answered directly from this excerpt.
Output ONLY the question text—no preamble, numbering, or quotes.

EXCERPT:
{chunk_text}

QUESTION:
"""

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


def build_bm25_retriever(all_docs: list[Document], k: int = 10) -> BM25Retriever:
    retriever = BM25Retriever.from_documents(all_docs)
    retriever.k = k
    return retriever


def retrieve_vector_only(db: Chroma, query_text: str, k: int = 5) -> list[Document]:
    return db.similarity_search(query_text, k=k)


def retrieve_hybrid_rrf(
    db: Chroma, bm25_retriever: BM25Retriever, query_text: str, k: int = 5, rrf_k: int = 60
) -> list[Document]:
    vector_results = db.similarity_search(query_text, k=k * 2)
    bm25_results = bm25_retriever.invoke(query_text)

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


def generate_synthetic_eval_set(
    all_docs: list[Document], llm: OllamaLLM, samples_per_pdf: int = 4, seed: int = 42
) -> list[dict]:
    substantive_docs = [d for d in all_docs if len(d.page_content.strip()) > 350]
    rng = random.Random(seed)

    # Group chunks by source PDF so every PDF is tested equally
    docs_by_source: dict[str, list[Document]] = defaultdict(list)
    for doc in substantive_docs:
        source = doc.metadata.get("source", "unknown")
        docs_by_source[source].append(doc)

    sampled_docs: list[Document] = []
    for source, source_docs in sorted(docs_by_source.items()):
        sampled_docs.extend(rng.sample(source_docs, min(samples_per_pdf, len(source_docs))))

    qgen_template = ChatPromptTemplate.from_template(QUESTION_GEN_PROMPT)
    eval_cases = []

    print(
        f"Generating {len(sampled_docs)} synthetic test questions across "
        f"{len(docs_by_source)} PDF(s)..."
    )
    for idx, doc in enumerate(sampled_docs, start=1):
        prompt = qgen_template.format(chunk_text=doc.page_content)
        raw_q = llm.invoke(prompt).strip()
        clean_q = re.sub(r"<think>.*?</think>", "", raw_q, flags=re.DOTALL).strip()
        clean_q = clean_q.splitlines()[-1].strip('" ')

        eval_cases.append(
            {
                "question": clean_q,
                "source_pdf": doc.metadata.get("source"),
                "target_chunk_id": doc.metadata.get("id"),
                "source_preview": doc.page_content[:120].replace("\n", " "),
            }
        )
        print(f"  [{idx}/{len(sampled_docs)}] ({doc.metadata.get('source')}) {clean_q}")

    with open("generated_eval_set.json", "w", encoding="utf-8") as f:
        json.dump(eval_cases, f, indent=2)

    return eval_cases


def run_benchmark(samples_per_pdf: int = 4):
    print("Loading ChromaDB and building BM25 index...")
    embedding_function = get_embedding_function()
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)

    stored = db.get(include=["documents", "metadatas"])
    all_docs = [
        Document(page_content=text, metadata=meta or {})
        for text, meta in zip(stored["documents"], stored["metadatas"])
    ]
    bm25_retriever = build_bm25_retriever(all_docs, k=10)

    llm = OllamaLLM(model="qwen3:4b")
    eval_cases = generate_synthetic_eval_set(all_docs, llm, samples_per_pdf=samples_per_pdf)

    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    judge_template = ChatPromptTemplate.from_template(JUDGE_PROMPT)

    rows = []
    for idx, case in enumerate(eval_cases, start=1):
        q = case["question"]
        target_id = case["target_chunk_id"]
        source_pdf = case.get("source_pdf", "unknown")
        print(f"\n[{idx}/{len(eval_cases)}] ({source_pdf}) Evaluating: {q}")

        # 1. Dense Vector Retrieval Hit@5
        t0 = time.perf_counter()
        vec_docs = retrieve_vector_only(db, q, k=5)
        vec_latency_ms = (time.perf_counter() - t0) * 1000
        vec_hit = 1 if any(d.metadata.get("id") == target_id for d in vec_docs) else 0

        # 2. Hybrid RRF Retrieval Hit@5
        t1 = time.perf_counter()
        hyb_docs = retrieve_hybrid_rrf(db, bm25_retriever, q, k=5)
        hyb_latency_ms = (time.perf_counter() - t1) * 1000
        hyb_hit = 1 if any(d.metadata.get("id") == target_id for d in hyb_docs) else 0

        # 3. Generate Answer & Score Faithfulness
        context_text = "\n\n---\n\n".join([d.page_content for d in hyb_docs])
        prompt = prompt_template.format(context=context_text, question=q)

        t2 = time.perf_counter()
        answer = llm.invoke(prompt)
        gen_latency_s = time.perf_counter() - t2

        judge_input = judge_template.format(context=context_text, answer=answer)
        judge_raw = re.sub(r"<think>.*?</think>", "", llm.invoke(judge_input), flags=re.DOTALL).strip()
        faithful = 1 if "1" in judge_raw.splitlines()[-1] else 0

        print(
            f"   Vector Hit@5: {vec_hit} ({vec_latency_ms:.1f} ms) | "
            f"Hybrid Hit@5: {hyb_hit} ({hyb_latency_ms:.1f} ms) | "
            f"Gen: {gen_latency_s:.1f}s | Faithful: {faithful}"
        )

        rows.append(
            {
                "source_pdf": source_pdf,
                "question": q,
                "target_chunk_id": target_id,
                "vector_hit_at_5": vec_hit,
                "hybrid_hit_at_5": hyb_hit,
                "vector_retrieval_ms": round(vec_latency_ms, 2),
                "hybrid_retrieval_ms": round(hyb_latency_ms, 2),
                "generation_latency_s": round(gen_latency_s, 2),
                "faithfulness_score": faithful,
            }
        )

    n = len(rows)
    distinct_pdfs = len({r["source_pdf"] for r in rows})
    summary = {
        "total_queries": n,
        "evaluated_pdfs": distinct_pdfs,
        "corpus_chunks": len(all_docs),
        "vector_hit_rate_at_5_pct": round(sum(r["vector_hit_at_5"] for r in rows) / n * 100, 1),
        "hybrid_hit_rate_at_5_pct": round(sum(r["hybrid_hit_at_5"] for r in rows) / n * 100, 1),
        "avg_vector_retrieval_ms": round(sum(r["vector_retrieval_ms"] for r in rows) / n, 1),
        "avg_hybrid_retrieval_ms": round(sum(r["hybrid_retrieval_ms"] for r in rows) / n, 1),
        "avg_generation_latency_s": round(sum(r["generation_latency_s"] for r in rows) / n, 2),
        "faithfulness_rate_pct": round(sum(r["faithfulness_score"] for r in rows) / n * 100, 1),
    }

    with open("benchmark_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    with open("benchmark_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n================ BENCHMARK SUMMARY ================")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print("Saved benchmark_results.csv, benchmark_summary.json, and generated_eval_set.json")


if __name__ == "__main__":
    run_benchmark(samples_per_pdf=4)