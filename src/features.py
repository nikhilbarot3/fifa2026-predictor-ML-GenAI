"""Step 2: Feature engineering.

Every feature is computed ONLY from matches BEFORE the current one
(chronological pass) - this prevents data leakage.

Features:
  - Elo rating per team (computed from scratch, eloratings.net method)
  - Recent form: points in last 5 matches (W=3, D=1, L=0)
  - Avg goals scored / conceded in last 5 matches
  - Head-to-head balance (last 10 meetings)
  - Neutral venue flag, tournament importance
"""
import pandas as pd
import numpy as np
from collections import defaultdict, deque

df = pd.read_csv("data/processed/results_with_target.csv", parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

# ---- Tournament importance (Elo K-factor) ----
def k_factor(t):
    t = t.lower()
    if "fifa world cup" in t and "qualification" not in t:
        return 60
    if any(x in t for x in ["euro", "copa américa", "african cup", "afc asian cup", "gold cup"]) and "qualification" not in t:
        return 50
    if "qualification" in t:
        return 40
    if "friendly" in t:
        return 20
    return 30

df["k"] = df["tournament"].apply(k_factor)
df["is_worldcup"] = (df["tournament"] == "FIFA World Cup").astype(int)
df["is_qualifier"] = df["tournament"].str.contains("qualification", case=False).astype(int)
df["is_friendly"] = df["tournament"].str.contains("Friendly", case=False).astype(int)
df["neutral"] = df["neutral"].astype(bool).astype(int)

# ---- Chronological pass: Elo + form + h2h ----
elo = defaultdict(lambda: 1500.0)
form = defaultdict(lambda: deque(maxlen=5))       # list of points (3/1/0)
goals_for = defaultdict(lambda: deque(maxlen=5))
goals_against = defaultdict(lambda: deque(maxlen=5))
h2h = defaultdict(lambda: deque(maxlen=10))        # key: (teamA,teamB) sorted; values: winner name or "draw"

rows = []
HOME_ADV = 100  # Elo points for home advantage (standard ~100)

for r in df.itertuples(index=False):
    h, a = r.home_team, r.away_team
    key = tuple(sorted([h, a]))

    # --- record PRE-match features ---
    h_elo, a_elo = elo[h], elo[a]
    h_form = sum(form[h]) if form[h] else np.nan
    a_form = sum(form[a]) if form[a] else np.nan
    h_gf = np.mean(goals_for[h]) if goals_for[h] else np.nan
    a_gf = np.mean(goals_for[a]) if goals_for[a] else np.nan
    h_ga = np.mean(goals_against[h]) if goals_against[h] else np.nan
    a_ga = np.mean(goals_against[a]) if goals_against[a] else np.nan
    meetings = h2h[key]
    h2h_balance = sum(1 if w == h else (-1 if w == a else 0) for w in meetings) if meetings else 0
    n_prev_home = len(form[h])
    n_prev_away = len(form[a])

    rows.append({
        "date": r.date, "home_team": h, "away_team": a, "result": r.result,
        "home_elo": h_elo, "away_elo": a_elo,
        "elo_diff": h_elo - a_elo + (0 if r.neutral else HOME_ADV),
        "home_form5": h_form, "away_form5": a_form,
        "home_goals_avg5": h_gf, "away_goals_avg5": a_gf,
        "home_conceded_avg5": h_ga, "away_conceded_avg5": a_ga,
        "h2h_balance": h2h_balance,
        "neutral": r.neutral,
        "is_worldcup": r.is_worldcup, "is_qualifier": r.is_qualifier,
        "is_friendly": r.is_friendly,
        "n_prev_home": n_prev_home, "n_prev_away": n_prev_away,
    })

    # --- update state AFTER the match (Elo, form, h2h) ---
    hs, as_ = r.home_score, r.away_score
    exp_home = 1.0 / (1.0 + 10 ** ((a_elo - (h_elo + (0 if r.neutral else HOME_ADV))) / 400.0))
    actual = 1.0 if hs > as_ else (0.0 if hs < as_ else 0.5)
    gd = abs(hs - as_)
    g_mult = 1.0 if gd <= 1 else (1.5 if gd == 2 else (11 + gd) / 8.0)
    delta = r.k * g_mult * (actual - exp_home)
    elo[h] += delta
    elo[a] -= delta

    form[h].append(3 if hs > as_ else (1 if hs == as_ else 0))
    form[a].append(3 if as_ > hs else (1 if hs == as_ else 0))
    goals_for[h].append(hs); goals_against[h].append(as_)
    goals_for[a].append(as_); goals_against[a].append(hs)
    h2h[key].append(h if hs > as_ else (a if as_ > hs else "draw"))

feat = pd.DataFrame(rows)

# Drop matches where either team has <5 prior matches (unreliable features)
feat = feat[(feat["n_prev_home"] >= 5) & (feat["n_prev_away"] >= 5)].copy()
feat = feat.dropna()

feat.to_csv("data/processed/features.csv", index=False)
print(f"Feature dataset: {feat.shape[0]} matches, {feat.shape[1]} columns")
print(feat.tail(3)[["date", "home_team", "away_team", "home_elo", "away_elo", "result"]].to_string(index=False))

# Sanity check: current top-10 Elo ratings should look sensible
top = sorted(elo.items(), key=lambda x: -x[1])[:10]
print("\nTop 10 Elo ratings (sanity check - should be famous football nations):")
for t, e in top:
    print(f"  {t:15s} {e:.0f}")
