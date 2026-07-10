"""Step 3: Train models with a TIME-BASED split (no leakage).

Train: matches before 2023-01-01
Test:  matches from 2023-01-01 onward (includes WC 2026 games so far)

Baselines to beat:
  1. Majority class ("always Home Win")
  2. Elo favorite (higher adjusted Elo wins, never predict draw)
"""
import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, log_loss
from xgboost import XGBClassifier

df = pd.read_csv("data/processed/features.csv", parse_dates=["date"])

FEATURES = [
    "home_elo", "away_elo", "elo_diff",
    "home_form5", "away_form5",
    "home_goals_avg5", "away_goals_avg5",
    "home_conceded_avg5", "away_conceded_avg5",
    "h2h_balance", "neutral", "is_worldcup", "is_qualifier", "is_friendly",
]
LABELS = {"Away Win": 0, "Draw": 1, "Home Win": 2}
INV = {v: k for k, v in LABELS.items()}

df["y"] = df["result"].map(LABELS)

train = df[df["date"] < "2023-01-01"]
test = df[df["date"] >= "2023-01-01"]
X_tr, y_tr = train[FEATURES], train["y"]
X_te, y_te = test[FEATURES], test["y"]
print(f"Train: {len(train)} matches (up to 2022) | Test: {len(test)} matches (2023 - Jul 2026)\n")

# ---------- Baselines ----------
maj = np.full(len(y_te), LABELS["Home Win"])
print(f"BASELINE 1 - Always 'Home Win':    acc = {accuracy_score(y_te, maj):.3f}")

elo_fav = np.where(test["elo_diff"] > 0, LABELS["Home Win"], LABELS["Away Win"])
print(f"BASELINE 2 - Elo favorite wins:    acc = {accuracy_score(y_te, elo_fav):.3f}\n")

# ---------- Models ----------
scaler = StandardScaler().fit(X_tr)

models = {
    "LogisticRegression": LogisticRegression(max_iter=2000, C=0.5),
    "RandomForest": RandomForestClassifier(
        n_estimators=300, max_depth=12, min_samples_leaf=20,
        random_state=42, n_jobs=-1),
    "XGBoost": XGBClassifier(
        n_estimators=400, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        objective="multi:softprob", num_class=3,
        random_state=42, n_jobs=-1, eval_metric="mlogloss"),
}

results = {}
for name, model in models.items():
    Xtr = scaler.transform(X_tr) if name == "LogisticRegression" else X_tr
    Xte = scaler.transform(X_te) if name == "LogisticRegression" else X_te
    model.fit(Xtr, y_tr)
    proba = model.predict_proba(Xte)
    pred = proba.argmax(axis=1)
    acc = accuracy_score(y_te, pred)
    ll = log_loss(y_te, proba)
    results[name] = (acc, ll, model)
    print(f"{name:20s} acc = {acc:.3f} | log_loss = {ll:.3f}")

best_name = max(results, key=lambda k: results[k][0])
best_model = results[best_name][2]
print(f"\nBEST MODEL: {best_name}\n")

Xte_best = scaler.transform(X_te) if best_name == "LogisticRegression" else X_te
print(classification_report(y_te, best_model.predict(Xte_best),
                            target_names=["Away Win", "Draw", "Home Win"]))

# Feature importance (tree models)
if hasattr(best_model, "feature_importances_"):
    imp = pd.Series(best_model.feature_importances_, index=FEATURES).sort_values(ascending=False)
    print("Top features:")
    print(imp.head(8).round(3).to_string())

# ---------- Save artifacts ----------
joblib.dump(best_model, "models/match_predictor.pkl")
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump({"features": FEATURES, "labels": LABELS, "model_name": best_name},
            "models/metadata.pkl")
print("\nSaved: models/match_predictor.pkl, scaler.pkl, metadata.pkl")
