import json, os, sqlite3
from typing import Literal
import chromadb
from chromadb.utils import embedding_functions
import joblib
import numpy as np
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, ValidationError

import mock_llm
from features import ALL_FEATURES, build_feature_table
from llm_client import call_llm

DB_PATH = os.path.join("data", "tataplay.db")
OUT_DIR = "outputs"


class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def _build_policy_col():
    client = chromadb.Client()
    try:
        client.delete_collection("tata_policies_copilot")
    except Exception:
        pass
    emb = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    col = client.create_collection("tata_policies_copilot", embedding_function=emb, metadata={"hnsw:space": "cosine"})
    docs, metas, ids = [], [], []
    for fn in sorted(os.listdir("data/policies")):
        if fn.endswith(".txt"):
            txt = open(os.path.join("data/policies", fn)).read().strip()
            start = 0
            idx = 0
            while start == 0 or start + 60 < len(txt):
                ids.append(f"{fn}__{idx}")
                docs.append(txt[start : start + 400])
                metas.append({"source": fn})
                start += 340
                idx += 1
    col.add(ids=ids, documents=docs, metadatas=metas)
    return col


def build_brief(subscriber_id: str, conn=None, model=None, seg_df=None, prio_df=None, col=None) -> dict:
    close_conn = conn is None
    if conn is None: conn = sqlite3.connect(DB_PATH)
    if model is None: model = joblib.load(os.path.join(OUT_DIR, "churn_model.joblib"))
    if seg_df is None: seg_df = pd.read_csv(os.path.join(OUT_DIR, "segments.csv"))
    if prio_df is None: prio_df = pd.read_csv(os.path.join(OUT_DIR, "retention_priority.csv"))
    if col is None: col = _build_policy_col()

    try:
        # (i) SQL query for tenure_months and n_failed_6m as of 2026-03-31
        sql_df = pd.read_sql_query(
            """SELECT s.tenure_months,
                      COALESCE(SUM(CASE WHEN r.status='failed' AND r.recharge_date<='2026-03-31' THEN 1 ELSE 0 END), 0) AS n_failed_6m
               FROM subscribers s LEFT JOIN recharges r ON s.subscriber_id = r.subscriber_id
               WHERE s.subscriber_id = ? GROUP BY s.subscriber_id, s.tenure_months""",
            conn, params=(subscriber_id,),
        )
        ten = int(sql_df.iloc[0]["tenure_months"])
        nf = int(sql_df.iloc[0]["n_failed_6m"])

        sub_row = pd.read_sql_query("SELECT * FROM subscribers WHERE subscriber_id = ?", conn, params=(subscriber_id,))
        rech_rows = pd.read_sql_query("SELECT * FROM recharges WHERE subscriber_id = ?", conn, params=(subscriber_id,))
        feat_df = build_feature_table(sub_row, rech_rows).replace({None: np.nan})

        # (ii) Re-score with saved Part B model & assert match
        rescored = float(model.predict_proba(feat_df[ALL_FEATURES])[:, 1][0])
        m = prio_df[prio_df["subscriber_id"] == subscriber_id]
        if not m.empty:
            file_prob = float(m.iloc[0]["churn_probability"])
            assert round(rescored, 4) == round(file_prob, 4)
            prob = file_prob
        else:
            prob = rescored
        risk_band = "High" if prob >= 0.40 else ("Medium" if prob >= 0.20 else "Low")

        # (iii) Segment name
        sm = seg_df[seg_df["subscriber_id"] == subscriber_id]
        seg_name = str(sm.iloc[0]["segment_name"]) if not sm.empty else "Unknown"

        # (iv) Retrieve top 3 policy chunks
        q = f"retention offer for a {risk_band} risk subscriber with {ten} months tenure and {nf} failed recharges"
        res = col.query(query_texts=[q], n_results=3, include=["documents", "metadatas"])
        ctx = "\n\n".join(f"[{meta['source']}]\n{doc}" for doc, meta in zip(res["documents"][0], res["metadatas"][0]))

        # (v) Call LLM + validate with Pydantic
        parser = PydanticOutputParser(pydantic_object=RetentionBrief)
        sys_msg = "RETENTION BRIEF. Reply with one JSON object only and use only the policy context.\n" + parser.get_format_instructions()
        user_msg = (f"FACTS:\nsubscriber_id: {subscriber_id}\nrisk_band: {risk_band}\n"
                    f"tenure_months: {ten}\nfailed_recharges_6m: {nf}\nsegment: {seg_name}\n\nPOLICY CONTEXT:\n{ctx}")
        msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]

        valid_files = set(os.listdir("data/policies"))
        for attempt in range(3):
            reply, _ = call_llm(msgs, temperature=0.0, max_tokens=300)
            try:
                obj = parser.parse(reply)
                if obj.subscriber_id != subscriber_id or obj.risk_band != risk_band or obj.policy_source not in valid_files:
                    raise ValueError("Consistency check failed")
                return json.loads(obj.model_dump_json())
            except (OutputParserException, ValidationError, ValueError) as exc:
                if attempt < 2:
                    msgs.extend([{"role": "assistant", "content": reply}, {"role": "user", "content": f"VALIDATION ERROR: {exc}"}])
                else:
                    raise
    finally:
        if close_conn:
            conn.close()


def main():
    mock_llm.reset()
    conn = sqlite3.connect(DB_PATH)
    model = joblib.load(os.path.join(OUT_DIR, "churn_model.joblib"))
    seg_df = pd.read_csv(os.path.join(OUT_DIR, "segments.csv"))
    prio_df = pd.read_csv(os.path.join(OUT_DIR, "retention_priority.csv"))
    col = _build_policy_col()

    briefs = [build_brief(sid, conn, model, seg_df, prio_df, col) for sid in prio_df["subscriber_id"]]
    conn.close()

    with open(os.path.join(OUT_DIR, "retention_briefs.jsonl"), "w", encoding="utf-8") as f:
        for b in briefs:
            f.write(json.dumps(b) + "\n")

    print("Saved 15 retention briefs to outputs/retention_briefs.jsonl")
    print("Risk bands:", pd.Series([b["risk_band"] for b in briefs]).value_counts().to_dict())
    print("Actions:", pd.Series([b["recommended_action"] for b in briefs]).value_counts().to_dict())


if __name__ == "__main__":
    main()
