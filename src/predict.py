"""Step 4: Predict any matchup using current team state.

Usage:
    python3 src/predict.py "England" "France"
    python3 src/predict.py "England" "France" --neutral --worldcup

This is the exact function your Gen AI (RAG) layer will call later:
it returns probabilities + the feature context, ready to feed into an
LLM prompt for a grounded natural-language answer.
"""
import sys
import pandas as pd
import numpy as np
import joblib

def build_team_state():
    """Rebuild each team's CURRENT Elo/form from the feature dataset."""
    feat = pd.read_csv("data/processed/features.csv", parse_dates=["date"])
    state = {}
    for team_col, elo_col, form_col, gf_col, ga_col in [
        ("home_team", "home_elo", "home_form5", "home_goals_avg5", "home_conceded_avg5"),
        ("away_team", "away_elo", "away_form5", "away_goals_avg5", "away_conceded_avg5"),
    ]:
        for r in feat[[team_col, elo_col, form_col, gf_col, ga_col, "date"]].itertuples(index=False):
            t = r[0]
            if t not in state or r.date > state[t]["date"]:
                state[t] = {"date": r.date, "elo": r[1], "form5": r[2],
                            "goals_avg5": r[3], "conceded_avg5": r[4]}
    return state, feat

def h2h_balance(feat, home, away):
    m = feat[((feat.home_team == home) & (feat.away_team == away)) |
             ((feat.home_team == away) & (feat.away_team == home))].tail(10)
    bal = 0
    for r in m.itertuples(index=False):
        if r.result == "Home Win":
            bal += 1 if r.home_team == home else -1
        elif r.result == "Away Win":
            bal += 1 if r.away_team == home else -1
    return bal

def predict(home, away, neutral=False, worldcup=False):
    model = joblib.load("models/match_predictor.pkl")
    scaler = joblib.load("models/scaler.pkl")
    meta = joblib.load("models/metadata.pkl")

    state, feat = build_team_state()
    for t in (home, away):
        if t not in state:
            raise ValueError(f"Team '{t}' not found. Check spelling (e.g. 'South Korea', 'United States').")

    h, a = state[home], state[away]
    HOME_ADV = 100
    row = pd.DataFrame([{
        "home_elo": h["elo"], "away_elo": a["elo"],
        "elo_diff": h["elo"] - a["elo"] + (0 if neutral else HOME_ADV),
        "home_form5": h["form5"], "away_form5": a["form5"],
        "home_goals_avg5": h["goals_avg5"], "away_goals_avg5": a["goals_avg5"],
        "home_conceded_avg5": h["conceded_avg5"], "away_conceded_avg5": a["conceded_avg5"],
        "h2h_balance": h2h_balance(feat, home, away),
        "neutral": int(neutral), "is_worldcup": int(worldcup),
        "is_qualifier": 0, "is_friendly": 0,
    }])[meta["features"]]

    X = scaler.transform(row) if meta["model_name"] == "LogisticRegression" else row
    proba = model.predict_proba(X)[0]
    inv = {v: k for k, v in meta["labels"].items()}
    probs = {inv[i]: round(float(p), 3) for i, p in enumerate(proba)}

    context = {
        "home_team": home, "away_team": away,
        "home_elo": round(h["elo"]), "away_elo": round(a["elo"]),
        "home_form_last5_pts": h["form5"], "away_form_last5_pts": a["form5"],
        "neutral_venue": neutral, "world_cup_match": worldcup,
        "model": meta["model_name"],
    }
    return probs, context

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = {a for a in sys.argv[1:] if a.startswith("--")}
    if len(args) != 2:
        print('Usage: python3 src/predict.py "England" "France" [--neutral] [--worldcup]')
        sys.exit(1)
    probs, ctx = predict(args[0], args[1],
                         neutral="--neutral" in flags,
                         worldcup="--worldcup" in flags)
    print(f"\n{ctx['home_team']} (Elo {ctx['home_elo']}) vs {ctx['away_team']} (Elo {ctx['away_elo']})")
    print(f"Neutral: {ctx['neutral_venue']} | World Cup: {ctx['world_cup_match']}\n")
    for outcome, p in sorted(probs.items(), key=lambda x: -x[1]):
        label = outcome.replace("Home Win", f"{ctx['home_team']} win").replace("Away Win", f"{ctx['away_team']} win")
        print(f"  {label:20s} {p*100:5.1f}%")
