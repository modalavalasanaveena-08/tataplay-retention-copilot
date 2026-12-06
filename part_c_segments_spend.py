"""part_c_segments_spend.py -- Part C: Segments, Spend Model and Revenue at Risk."""
import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CLEAN_DIR = os.path.join("data", "clean")
OUT_DIR = "outputs"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    subs = pd.read_csv(os.path.join(CLEAN_DIR, "subscribers.csv"))

    cluster_cols = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
    scaler_km = StandardScaler()
    X_km = scaler_km.fit_transform(subs[cluster_cols])

    km_models = {}
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X_km)
        km_models[k] = (km, labels)
        print(f"K={k}: inertia={km.inertia_:.1f}, silhouette={silhouette_score(X_km, labels):.3f}")

    km4, labels4 = km_models[4]
    subs_seg = subs.copy()
    subs_seg["segment_id"] = labels4
    profiles = subs_seg.groupby("segment_id").agg(
        size=("subscriber_id", "count"),
        mean_tenure=("tenure_months", "mean"),
        mean_hours=("hours_watched_per_week", "mean"),
        mean_monthly=("monthly_recharge_inr", "mean"),
        churn_rate=("churned", "mean"),
    )
    prem_id = profiles["mean_monthly"].idxmax()
    risk_id = profiles["churn_rate"].idxmax()
    name_map = {prem_id: "Premium", risk_id: "At-Risk"}
    rem = sorted([i for i in profiles.index if i not in name_map], key=lambda i: profiles.loc[i, "mean_tenure"], reverse=True)
    for idx, nm in zip(rem, ["Loyal Mid-Tier", "Budget Casual"]):
        name_map[idx] = nm

    subs_seg["segment_name"] = subs_seg["segment_id"].map(name_map)
    subs_seg[["subscriber_id", "segment_id", "segment_name"]].to_csv(os.path.join(OUT_DIR, "segments.csv"), index=False)

    new_scaled = (np.array([[4.0, 15.0, 520.0]]) - scaler_km.mean_) / scaler_km.scale_
    dists = np.linalg.norm(km4.cluster_centers_ - new_scaled, axis=1)
    assert int(np.argmin(dists)) == int(km4.predict(new_scaled)[0])

    spend_df = subs[subs["churned"] == 0].copy()
    spend_features = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week",
                      "hd_hours_per_week", "sports_hours_per_week", "channels_watched", "support_calls_90d"]
    X_tr, X_te, y_tr, y_te = train_test_split(spend_df[spend_features], spend_df["next_cycle_recharge_inr"].astype(float), test_size=0.2, random_state=42)
    alphas = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]
    ols = Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())]).fit(X_tr, y_tr)
    ridge = GridSearchCV(Pipeline([("scaler", StandardScaler()), ("reg", Ridge())]), {"reg__alpha": alphas}, cv=5, scoring="r2").fit(X_tr, y_tr)
    lasso = GridSearchCV(Pipeline([("scaler", StandardScaler()), ("reg", Lasso(max_iter=10000))]), {"reg__alpha": alphas}, cv=5, scoring="r2").fit(X_tr, y_tr)

    for lbl, m in [("OLS", ols), ("Ridge", ridge.best_estimator_), ("Lasso", lasso.best_estimator_)]:
        p = m.predict(X_te)
        print(f"{lbl}: R2={r2_score(y_te, p):.4f}, MAE={mean_absolute_error(y_te, p):.2f}, RMSE={np.sqrt(mean_squared_error(y_te, p)):.2f}")

    test_scores = pd.read_csv(os.path.join(OUT_DIR, "test_scores.csv"))
    merged = test_scores.merge(subs[["subscriber_id"] + spend_features], on="subscriber_id", how="left")
    merged = merged.merge(subs_seg[["subscriber_id", "segment_name"]], on="subscriber_id", how="left")
    merged["predicted_next_recharge_inr"] = ridge.best_estimator_.predict(merged[spend_features])
    merged["revenue_at_risk_inr"] = merged["churn_probability"] * merged["predicted_next_recharge_inr"]
    top15 = merged.sort_values("revenue_at_risk_inr", ascending=False).head(15)
    top15[["subscriber_id", "churn_probability", "predicted_next_recharge_inr", "revenue_at_risk_inr", "segment_name", "churned"]].to_csv(
        os.path.join(OUT_DIR, "retention_priority.csv"), index=False
    )


if __name__ == "__main__":
    main()
