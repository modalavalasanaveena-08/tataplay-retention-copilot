"""part_b_churn.py -- Part B: Churn Prediction You Can Trust."""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_feature_table

CLEAN_DIR = os.path.join("data", "clean")
OUT_DIR = "outputs"


def make_preprocessor(num_cols=None, cat_cols=None):
    num_cols = NUMERIC_FEATURES if num_cols is None else num_cols
    cat_cols = CATEGORICAL_FEATURES if cat_cols is None else cat_cols
    return ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])


def eval_cost(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return int(tn), int(fp), int(fn), int(tp), 1200 * int(fn) + 300 * int(fp)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    subs = pd.read_csv(os.path.join(CLEAN_DIR, "subscribers.csv"))
    rech = pd.read_csv(os.path.join(CLEAN_DIR, "recharges.csv"))
    df = build_feature_table(subs, rech)

    X_all, y_all = df[ALL_FEATURES], df["churned"].astype(int)
    idx_tv, idx_test = train_test_split(df.index, test_size=0.2, stratify=y_all, random_state=42)
    idx_train, idx_val = train_test_split(idx_tv, test_size=0.25, stratify=y_all.loc[idx_tv], random_state=42)
    X_train, y_train = X_all.loc[idx_train], y_all.loc[idx_train]
    X_val, y_val = X_all.loc[idx_val], y_all.loc[idx_val]
    X_test, y_test = X_all.loc[idx_test], y_all.loc[idx_test]

    # Leakage experiment
    leak_num = NUMERIC_FEATURES + ["next_cycle_recharge_inr"]
    leak_cat = CATEGORICAL_FEATURES + ["closure_request_logged"]
    rf_leak = Pipeline([("prep", make_preprocessor(leak_num, leak_cat)), ("clf", RandomForestClassifier(n_estimators=100, random_state=42))])
    rf_leak.fit(df.loc[idx_train, leak_num + leak_cat], y_train)
    rf_clean = Pipeline([("prep", make_preprocessor()), ("clf", RandomForestClassifier(n_estimators=100, random_state=42))]).fit(X_train, y_train)
    print("Leakage val F1:", round(f1_score(y_val, rf_leak.predict(df.loc[idx_val, leak_num + leak_cat])), 3),
          "| Clean val F1:", round(f1_score(y_val, rf_clean.predict(X_val)), 3))

    # Baselines & depth sweep
    for d in range(1, 11):
        dt = Pipeline([("prep", make_preprocessor()), ("clf", DecisionTreeClassifier(max_depth=d, random_state=42))]).fit(X_train, y_train)
        print(f"depth={d:2d}: train_acc={accuracy_score(y_train, dt.predict(X_train)):.3f}, val_F1={f1_score(y_val, dt.predict(X_val)):.3f}")

    # 5-fold GridSearchCV
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    lr_grid = GridSearchCV(Pipeline([("prep", make_preprocessor()), ("clf", LogisticRegression(max_iter=1000))]),
                           {"clf__C": [0.01, 0.1, 1, 10, 100]}, cv=cv, scoring="f1", n_jobs=-1).fit(X_train, y_train)
    rf_grid = GridSearchCV(Pipeline([("prep", make_preprocessor()), ("clf", RandomForestClassifier(random_state=42))]),
                           {"clf__n_estimators": [50, 100, 150], "clf__max_depth": [3, 4, 5, 6, 8], "clf__max_features": [3, 4, 5]},
                           cv=cv, scoring="f1", n_jobs=-1).fit(X_train, y_train)

    thresholds = np.round(np.arange(0.10, 0.91, 0.05), 2)
    val_best = {}
    for name, mdl in [("RandomForest", rf_grid.best_estimator_), ("LogisticRegression", lr_grid.best_estimator_)]:
        pv = mdl.predict_proba(X_val)[:, 1]
        best_t, best_c = min(((float(t), eval_cost(y_val, (pv >= t).astype(int))[4]) for t in thresholds), key=lambda x: x[1])
        val_best[name] = (best_t, best_c, mdl)
        print(f"Val {name}: thr={best_t:.2f}, cost=INR {best_c:,}")

    sel_name = min(val_best, key=lambda k: val_best[k][1])
    sel_thr, _, sel_model = val_best[sel_name]
    pt = sel_model.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp, cost = eval_cost(y_test, (pt >= sel_thr).astype(int))
    print(f"Selected {sel_name} test: TN={tn} FP={fp} FN={fn} TP={tp}, rec={recall_score(y_test, (pt >= sel_thr).astype(int)):.3f}, F1={f1_score(y_test, (pt >= sel_thr).astype(int)):.3f}, cost=INR {cost:,}")

    joblib.dump(sel_model, os.path.join(OUT_DIR, "churn_model.joblib"))
    pd.DataFrame({"subscriber_id": df.loc[idx_test, "subscriber_id"].values, "churn_probability": pt, "churned": y_test.values}).to_csv(os.path.join(OUT_DIR, "test_scores.csv"), index=False)


if __name__ == "__main__":
    main()
