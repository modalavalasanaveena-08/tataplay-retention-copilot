import pandas as pd
import numpy as np

SNAPSHOT_DATE = pd.Timestamp("2026-03-31")

NUMERIC_FEATURES = [
    "tenure_months", "age", "add_on_count", "monthly_recharge_inr",
    "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week",
    "channels_watched", "support_calls_90d",
    "n_success_6m", "n_failed_6m", "recency_days",
]

CATEGORICAL_FEATURES = ["city", "plan_id", "payment_mode", "auto_renew"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_feature_table(subs_df, rech_df):
    df = subs_df.copy().replace({None: np.nan})
    r = rech_df.copy()
    r["recharge_date_dt"] = pd.to_datetime(r["recharge_date"])
    r = r[r["recharge_date_dt"] <= SNAPSHOT_DATE]

    succ = r[r["status"] == "success"]
    fail = r[r["status"] == "failed"]

    df = df.merge(succ.groupby("subscriber_id").size().rename("n_success_6m"), on="subscriber_id", how="left")
    df = df.merge(fail.groupby("subscriber_id").size().rename("n_failed_6m"), on="subscriber_id", how="left")
    last_succ = succ.groupby("subscriber_id")["recharge_date_dt"].max()
    df = df.merge((SNAPSHOT_DATE - last_succ).dt.days.rename("recency_days"), on="subscriber_id", how="left")

    df["n_success_6m"] = df["n_success_6m"].fillna(0).astype(int)
    df["n_failed_6m"] = df["n_failed_6m"].fillna(0).astype(int)
    return df
