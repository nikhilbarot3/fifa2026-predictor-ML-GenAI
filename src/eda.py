"""Step 1: EDA - understand the data before touching any model."""
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

DATA_URL = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
DATA_PATH = Path("data/raw/results.csv")


def load_results() -> pd.DataFrame:
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        try:
            urlretrieve(DATA_URL, DATA_PATH)
            print(f"Downloaded missing dataset to {DATA_PATH}")
        except Exception as exc:
            raise FileNotFoundError(
                f"Missing dataset: {DATA_PATH}. Download it from {DATA_URL} "
                "or run the curl command in README.md before rerunning this script."
            ) from exc

    return pd.read_csv(DATA_PATH)


df = load_results()
df["date"] = pd.to_datetime(df["date"])
df["year"] = df["date"].dt.year

print("=" * 60)
print("SHAPE:", df.shape)
print("=" * 60)
print("\nMISSING VALUES:")
print(df.isnull().sum())

# Target variable
def get_result(r):
    if r["home_score"] > r["away_score"]:
        return "Home Win"
    elif r["home_score"] < r["away_score"]:
        return "Away Win"
    return "Draw"

df = df.dropna(subset=["home_score", "away_score"]).copy()
df["result"] = df.apply(get_result, axis=1)

print("\nCLASS BALANCE (all matches):")
print(df["result"].value_counts(normalize=True).round(3))

print("\nCLASS BALANCE (neutral venue only):")
print(df[df["neutral"] == True]["result"].value_counts(normalize=True).round(3))

print("\nTOP TOURNAMENTS:")
print(df["tournament"].value_counts().head(8))

print("\nMATCHES PER DECADE:")
print(df.groupby(df["year"] // 10 * 10).size().tail(8))

print("\nDATE RANGE:", df["date"].min().date(), "->", df["date"].max().date())

# Competitive vs friendly
friendly = df["tournament"].str.contains("Friendly", case=False, na=False)
print(f"\nFriendlies: {friendly.sum()} | Competitive: {(~friendly).sum()}")

df.to_csv("data/processed/results_with_target.csv", index=False)
print("\nSaved: data/processed/results_with_target.csv")
