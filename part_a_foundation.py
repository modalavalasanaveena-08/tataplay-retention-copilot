"""part_a_foundation.py -- Part A: Audit, Clean, Store, and Query."""
import os
import sqlite3
import pandas as pd
import numpy as np

RAW_DIR = os.path.join("data", "raw")
CLEAN_DIR = os.path.join("data", "clean")
DB_PATH = os.path.join("data", "tataplay.db")
SQL_PATH = os.path.join("sql", "queries.sql")


def audit_raw():
    subs_raw = pd.read_csv(os.path.join(RAW_DIR, "subscribers.csv"), keep_default_na=True)
    rech_raw = pd.read_csv(os.path.join(RAW_DIR, "recharges.csv"), keep_default_na=True)
    print("=== PART A: TASK 2 — RAW DATA AUDIT ===")
    for name, df in [("subscribers.csv", subs_raw), ("recharges.csv", rech_raw)]:
        print(f"\n--- {name}: shape={df.shape} ---")
        for col in df.columns:
            miss = int(df[col].isna().sum())
            print(f"  {col:26s} dtype={str(df[col].dtype):10s} missing={miss:4d} ({100.0*miss/len(df):5.2f}%)")
    return subs_raw, rech_raw


def clean_and_save(subs_raw, rech_raw):
    os.makedirs(CLEAN_DIR, exist_ok=True)
    plans = pd.read_csv(os.path.join(RAW_DIR, "plans.csv"))
    subs = subs_raw.drop_duplicates().copy()
    city_map = {
        "chennai": "Chennai", "madras": "Chennai",
        "mumbai": "Mumbai", "bombay": "Mumbai",
        "bengaluru": "Bengaluru", "bangalore": "Bengaluru",
        "delhi": "Delhi", "new delhi": "Delhi",
        "hyderabad": "Hyderabad", "hyd": "Hyderabad",
        "pune": "Pune", "kolkata": "Kolkata", "calcutta": "Kolkata",
    }
    subs["city"] = subs["city"].astype(str).str.strip().str.lower().map(city_map)
    subs["auto_renew"] = subs["auto_renew"].astype(str).str.strip().str.lower().map(
        {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"}
    )
    subs["age"] = pd.to_numeric(subs["age"], errors="coerce")
    subs.loc[(subs["age"] < 10) | (subs["age"] > 100), "age"] = np.nan

    rech = rech_raw.drop_duplicates().copy()
    rech = rech[rech["subscriber_id"].isin(subs["subscriber_id"])].copy()
    rech["status"] = rech["status"].astype(str).str.strip().str.lower()
    amt_parsed = pd.to_numeric(rech["amount_inr"], errors="coerce")
    sub_monthly_map = subs.set_index("subscriber_id")["monthly_recharge_inr"]
    rech["amount_inr"] = amt_parsed.fillna(rech["subscriber_id"].map(sub_monthly_map))
    rech["recharge_date"] = pd.to_datetime(rech["recharge_date"]).dt.strftime("%Y-%m-%d")

    subs.to_csv(os.path.join(CLEAN_DIR, "subscribers.csv"), index=False)
    rech.to_csv(os.path.join(CLEAN_DIR, "recharges.csv"), index=False)
    plans.to_csv(os.path.join(CLEAN_DIR, "plans.csv"), index=False)
    print(f"Clean subscribers={len(subs)}, clean recharges={len(rech)}")
    return subs, rech, plans


def store_and_query(subs, rech, plans):
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    conn = sqlite3.connect(DB_PATH)
    subs.to_sql("subscribers", conn, index=False, if_exists="replace")
    rech.to_sql("recharges", conn, index=False, if_exists="replace")
    plans.to_sql("plans", conn, index=False, if_exists="replace")
    with open(SQL_PATH, "r", encoding="utf-8") as f:
        statements = [s.strip() for s in f.read().split(";") if s.strip()]
    for i, sql in enumerate(statements, 1):
        print(f"\n--- Q{i} ---")
        print(pd.read_sql_query(sql, conn).head(10).to_string(index=False))
    conn.close()


if __name__ == "__main__":
    subs_raw, rech_raw = audit_raw()
    subs, rech, plans = clean_and_save(subs_raw, rech_raw)
    store_and_query(subs, rech, plans)
