"""Phase 2 - Step 1: Build the knowledge base + FAISS index (Gemini version).

Uses gemini-embedding-001 (free tier) with output_dimensionality=768.

Run:  GEMINI_API_KEY=...  python3 app/build_index.py
Dry run without a key (random vectors, retrieval quality meaningless):
      python3 app/build_index.py --fake-embeddings
"""
import os
import sys
import json
import time
import numpy as np
import pandas as pd
import faiss

EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768  # gemini-embedding-001 supports reduced output dimensionality


def build_team_documents():
    feat = pd.read_csv("data/processed/features.csv", parse_dates=["date"])
    docs = []
    teams = sorted(set(feat["home_team"]) | set(feat["away_team"]))

    for team in teams:
        matches = feat[(feat.home_team == team) | (feat.away_team == team)].sort_values("date")
        if len(matches) < 5:
            continue
        last = matches.iloc[-1]
        is_home = last["home_team"] == team
        elo = last["home_elo"] if is_home else last["away_elo"]
        form = last["home_form5"] if is_home else last["away_form5"]

        recent = []
        for r in matches.tail(5).itertuples(index=False):
            if r.home_team == team:
                opp, res = r.away_team, r.result
                outcome = "won" if res == "Home Win" else ("lost" if res == "Away Win" else "drew")
            else:
                opp, res = r.home_team, r.result
                outcome = "won" if res == "Away Win" else ("lost" if res == "Home Win" else "drew")
            recent.append(f"{outcome} vs {opp} ({r.date.date()})")

        text = (
            f"Team: {team}. Current Elo rating: {elo:.0f}. "
            f"Form (points from last 5 matches, max 15): {form:.0f}. "
            f"Last 5 results: {'; '.join(recent)}. "
            f"Last match date: {last['date'].date()}."
        )
        docs.append({"team": team, "text": text})
    return docs


# def embed(texts, fake=False):
#     if fake:
#         rng = np.random.default_rng(42)
#         return rng.normal(size=(len(texts), EMBED_DIM)).astype("float32")
#     from google import genai
#     from google.genai import types
#     client = genai.Client()  # uses GEMINI_API_KEY env var
#     vecs = []
#     BATCH = 50
#     for i in range(0, len(texts), BATCH):
#         resp = client.models.embed_content(
#             model=EMBED_MODEL,
#             contents=texts[i:i + BATCH],
#             config=types.EmbedContentConfig(
#                 task_type="RETRIEVAL_DOCUMENT",
#                 output_dimensionality=EMBED_DIM,
#             ),
#         )
#         vecs.extend(e.values for e in resp.embeddings)
#         time.sleep(1)  # stay friendly to free-tier rate limits
#         print(f"  embedded {min(i + BATCH, len(texts))}/{len(texts)}")
#     return np.array(vecs, dtype="float32")

def embed(texts, fake=False):
    if fake:
        rng = np.random.default_rng(42)
        return rng.normal(size=(len(texts), EMBED_DIM)).astype("float32")
    from google import genai
    from google.genai import types
    from google.genai import errors
    client = genai.Client()  # uses GEMINI_API_KEY env var
    vecs = []
    BATCH = 25          # smaller batches
    WAIT = 20           # seconds between batches -> ~75 requests/min, under the 100 limit
    i = 0
    while i < len(texts):
        batch = texts[i:i + BATCH]
        try:
            resp = client.models.embed_content(
                model=EMBED_MODEL,
                contents=batch,
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_DOCUMENT",
                    output_dimensionality=EMBED_DIM,
                ),
            )
            vecs.extend(e.values for e in resp.embeddings)
            i += BATCH
            print(f"  embedded {min(i, len(texts))}/{len(texts)}")
            if i < len(texts):
                time.sleep(WAIT)
        except errors.ClientError as e:
            if e.code == 429:
                print("  rate limited - waiting 65s and retrying...")
                time.sleep(65)   # wait out the per-minute window, then retry same batch
            else:
                raise
    return np.array(vecs, dtype="float32")    


if __name__ == "__main__":
    fake = "--fake-embeddings" in sys.argv
    if not fake and not os.environ.get("GEMINI_API_KEY"):
        sys.exit("Set GEMINI_API_KEY (from aistudio.google.com), or use --fake-embeddings for a dry run.")

    docs = build_team_documents()
    print(f"Built {len(docs)} team documents")

    vectors = embed([d["text"] for d in docs], fake=fake)
    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(EMBED_DIM)
    index.add(vectors)

    os.makedirs("app/index", exist_ok=True)
    faiss.write_index(index, "app/index/teams.faiss")
    with open("app/index/docs.json", "w") as f:
        json.dump(docs, f)
    print(f"Saved FAISS index ({index.ntotal} vectors) -> app/index/")
