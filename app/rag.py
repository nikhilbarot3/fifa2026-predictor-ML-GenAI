"""RAG core (Gemini version): FAISS retrieval + Phase 1 ML model + Gemini chat.

Flow for "Who wins England vs France?":
  1. Extract the two team names (exact match against known teams)
  2. FAISS semantic search -> retrieve team documents
  3. Call Phase 1 predict() -> real probabilities
  4. Grounded prompt -> Gemini 2.5 Flash -> natural-language answer
"""
import json
import re
import sys
import numpy as np
import faiss

sys.path.insert(0, "src")
from predict import predict  # Phase 1 model
from guardrails import SYSTEM_PROMPT

EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768
CHAT_MODEL = "gemini-2.5-flash"  # free tier; swap to gemini-2.5-flash-lite for more requests/day


def load_index():
    index = faiss.read_index("app/index/teams.faiss")
    with open("app/index/docs.json") as f:
        docs = json.load(f)
    return index, docs


def extract_teams(query, known_teams):
    """Find team names in the query (longest first, so 'South Korea' beats 'Korea')."""
    q = query.lower()
    found = []
    for t in sorted(known_teams, key=len, reverse=True):
        if re.search(r"\b" + re.escape(t.lower()) + r"\b", q):
            if not any(t.lower() in f.lower() for f in found):
                found.append(t)
    return found[:2]


def retrieve(query, index, docs, client, k=4):
    from google.genai import types
    resp = client.models.embed_content(
        model=EMBED_MODEL,
        contents=[query],
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=EMBED_DIM,
        ),
    )
    vec = np.array([resp.embeddings[0].values], dtype="float32")
    faiss.normalize_L2(vec)
    _, ids = index.search(vec, k)
    return [docs[i]["text"] for i in ids[0] if i != -1]


def answer(query, client):
    from google.genai import types
    index, docs = load_index()
    known_teams = [d["team"] for d in docs]
    teams = extract_teams(query, known_teams)

    model_block = "No specific matchup detected in the question."
    if len(teams) == 2:
        probs, ctx = predict(teams[0], teams[1], neutral=True, worldcup=True)
        model_block = (
            f"MODEL PREDICTION for {teams[0]} vs {teams[1]} "
            f"(neutral venue, World Cup context):\n"
            f"  {teams[0]} win: {probs['Home Win']*100:.1f}%\n"
            f"  Draw: {probs['Draw']*100:.1f}%\n"
            f"  {teams[1]} win: {probs['Away Win']*100:.1f}%\n"
            f"  Elo: {ctx['home_elo']} vs {ctx['away_elo']} | "
            f"Form (last 5, max 15 pts): {ctx['home_form_last5_pts']:.0f} vs "
            f"{ctx['away_form_last5_pts']:.0f}"
        )

    retrieved = retrieve(query, index, docs, client)
    context = "\n".join(f"- {t}" for t in retrieved)

    user_prompt = (
        f"{model_block}\n\nRETRIEVED TEAM DATA:\n{context}\n\n"
        f"USER QUESTION: {query}"
    )

    resp = client.models.generate_content(
        model=CHAT_MODEL,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            max_output_tokens=1500,
            temperature=0.3,
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        ),
    )
    return resp.text, user_prompt
