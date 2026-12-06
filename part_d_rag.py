"""part_d_rag.py -- Part D Task 4: Retrieval-Augmented Policy Assistant."""
import os
import re
import chromadb
from chromadb.utils import embedding_functions
import pandas as pd

import mock_llm
from llm_client import call_llm

POL_DIR = os.path.join("data", "policies")
RAW_DIR = os.path.join("data", "raw")
OUT_DIR = "outputs"


def chunk_text(text: str, size: int = 400, overlap: int = 60) -> list[str]:
    chunks, step, start = [], size - overlap, 0
    while start == 0 or start + overlap < len(text):
        chunks.append(text[start : start + size])
        start += step
    return chunks


def _get_embedding_fn():
    try:
        return embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    except Exception:
        return embedding_functions.ONNXMiniLM_L6_V2()


def build_policy_collection(size: int = 400, overlap: int = 60, name: str = "tata_policies"):
    client = chromadb.Client()
    try:
        client.delete_collection(name)
    except Exception:
        pass
    col = client.create_collection(name=name, embedding_function=_get_embedding_fn(), metadata={"hnsw:space": "cosine"})
    docs, metas, ids, counts = [], [], [], {}
    for fname in sorted(os.listdir(POL_DIR)):
        if not fname.endswith(".txt"):
            continue
        text = open(os.path.join(POL_DIR, fname), "r", encoding="utf-8").read().strip()
        chunks = chunk_text(text, size=size, overlap=overlap)
        counts[fname] = len(chunks)
        for i, ch in enumerate(chunks):
            ids.append(f"{fname}__c{i}")
            docs.append(ch)
            metas.append({"source": fname, "chunk": i})
    col.add(ids=ids, documents=docs, metadatas=metas)
    return col, counts


def retrieve(collection, query: str, k: int = 3) -> list[dict]:
    res = collection.query(query_texts=[query], n_results=k, include=["documents", "metadatas", "distances"])
    return [{"source": m["source"], "similarity": float(1.0 - d), "text": doc}
            for doc, m, d in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])]


def answer_policy_question(collection, question: str, threshold: float, grounded: bool = True):
    hits = retrieve(collection, question, k=3)
    if grounded and (not hits or hits[0]["similarity"] < threshold):
        return "I don't have enough information to answer that.", hits
    sys_msg = ("POLICY ASSISTANT. Answer the question using ONLY the context below."
               if grounded else "POLICY ASSISTANT. Answer the question.")
    ctx_block = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
    reply, _ = call_llm([{"role": "system", "content": sys_msg},
                         {"role": "user", "content": f"CONTEXT:\n{ctx_block}\n\nQUESTION:\n{question}"}],
                        temperature=0.0, max_tokens=300)
    return reply, hits


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    col, counts = build_policy_collection(size=400, overlap=60, name="tata_policies_400")
    eval_df = pd.read_csv(os.path.join(RAW_DIR, "policy_eval.csv")).fillna("")
    ans_sims, unans_sims, rows_eval = [], [], []
    for _, row in eval_df.iterrows():
        q, exp_f = row["question"], row["expected_file"]
        hits = retrieve(col, q, k=3)
        hit3 = any(h["source"] == exp_f for h in hits) if exp_f else False
        (ans_sims if exp_f else unans_sims).append(hits[0]["similarity"])
        rows_eval.append((q, exp_f, row["expected_fact"], hits[0]["source"], hits[0]["similarity"], hit3))

    threshold = 0.5 * (min(ans_sims) + max(unans_sims))
    mock_llm.reset()
    rag_rows = []
    for q, exp_f, _, top1_s, top1_sim, hit3 in rows_eval:
        g_ans, _ = answer_policy_question(col, q, threshold=threshold, grounded=True)
        u_ans, _ = answer_policy_question(col, q, threshold=threshold, grounded=False)
        rag_rows.append({"question": q, "expected_file": exp_f, "top1_source": top1_s,
                         "top1_similarity": round(top1_sim, 4), "hit_at_3": hit3,
                         "grounded_answer": g_ans, "ungrounded_answer": u_ans})
    pd.DataFrame(rag_rows).to_csv(os.path.join(OUT_DIR, "rag_eval.csv"), index=False)


if __name__ == "__main__":
    main()
