# ⚽ FIFA 2026 Match Predictor

A full-stack ML + Gen AI project that predicts international football match outcomes and lets users ask about them in plain English — built as an end-to-end learning project covering data engineering, classical ML, and a grounded RAG (Retrieval-Augmented Generation) chat layer.

**🔗 Try it live:** https://fifa2026-predictor-ml-genai-wbn5twgaqiacc4s2iznhpq.streamlit.app/

> This is a prototype / passion project built for learning — not a production system. There's genuine room for improvement (see [Limitations & Next Steps](#limitations--next-steps)).

![Live app screenshot](assets/app_screenshot_live.png)

---

## Table of Contents
- [What This Project Does](#what-this-project-does)
- [Architecture Overview](#architecture-overview)
- [Phase 1: ML Prediction Model](#phase-1-ml-prediction-model)
- [Phase 2: Gen AI Chat Layer (RAG)](#phase-2-gen-ai-chat-layer-rag)
- [Live Deployment](#live-deployment)
- [Clone & Run Locally](#clone--run-locally)
- [Deploy Your Own Copy](#deploy-your-own-copy)
- [Project Structure](#project-structure)
- [Limitations & Next Steps](#limitations--next-steps)

---

## What This Project Does

Ask it things like:
- *"Who will win England vs France?"*
- *"How is Brazil's recent form?"*
- *"Spain vs Belgium, who wins?"*

And it responds with a probability-based prediction, grounded entirely in real computed data — not the LLM's imagination.

**The core design principle:** the ML model predicts, the LLM only explains. A classical machine learning model trained on 48,000+ real matches computes the actual win/draw/loss probabilities. The Gemini LLM never invents a number — it's constrained by a system prompt and a retrieval pipeline to only describe probabilities and stats that were computed locally and handed to it as text.

This distinction is what separates this app from just asking ChatGPT or Gemini directly, which would happily guess or hallucinate a plausible-sounding answer with no real statistical basis.

---

## Architecture Overview

```
User question ("Who wins England vs France?")
        │
        ▼
  Guardrails (topic / injection / betting checks)
        │
        ▼
  Team name extraction
        │
        ├──────────────┬───────────────────┐
        ▼              ▼                   
  Trained ML model   FAISS semantic search  
  (runs locally,     (retrieves team stat   
  outputs real        documents)            
  probabilities)                            
        │              │
        └──────┬───────┘
               ▼
   Grounded prompt assembled
   (real numbers + retrieved facts)
               │
               ▼
     Gemini 2.5 Flash — explains
     the numbers in natural language
     (never predicts, never invents)
               │
               ▼
          Streamlit chat UI
```

Two independent pieces, evaluated independently:
- The **ML model** is evaluated with accuracy / log-loss against honest baselines (see Phase 1).
- The **RAG/Gen AI layer** is evaluated with RAGAS (faithfulness, answer relevancy) — see Phase 2.

---

## Phase 1: ML Prediction Model

### Problem framing
A 3-class classification task: given two teams and match context, predict **Home Win / Draw / Away Win**. This is deliberately *not* a score predictor — exact scorelines are far noisier and less reliable to model; outcome classification is the honest, defensible framing for a project like this.

### Data
- **48,187 international football matches**, spanning **1872 to July 2026**
- Source: the `martj42/international_results` dataset (also mirrored on Kaggle), maintained and periodically updated by its author
- Columns: date, home_team, away_team, home_score, away_score, tournament, city, country, neutral

### Feature engineering (the part that took the most care)
All features are computed **chronologically, match by match**, using only information that would have been known *before* that match was played. This is the single most important design decision in Phase 1 — computing any of these features on the full dataset first (before a train/test split) would leak future information into the past and silently inflate accuracy. This is the classic "too good to be true" trap in sports prediction projects.

Features computed from scratch:
- **Elo ratings** — implemented from first principles (not pulled from an external ranking file), using the standard `eloratings.net` update formula, home-advantage adjustment (+100 Elo for non-neutral venues), and tournament-weighted K-factors (World Cup matches move ratings more than friendlies)
- **Recent form** — points from each team's last 5 matches (win=3, draw=1, loss=0)
- **Goals scored / conceded averages** — rolling average over the last 5 matches
- **Head-to-head balance** — net result of the last 10 meetings between the two specific teams
- **Context flags** — neutral venue, World Cup match, qualifier, friendly

**Sanity check performed:** after computing Elo ratings across the full historical dataset, the top 10 teams by current rating were Spain, Argentina, France, England, Colombia, Brazil, Morocco, Belgium, Portugal, Netherlands — which matches real-world football knowledge and gave confidence the Elo implementation was correct before training anything on top of it.

### Train / test split
A **strict time-based split**, not a random one:
- **Train:** all matches before January 1, 2023 (~44,500 matches)
- **Test:** matches from January 2023 through July 2026 (~3,680 matches)

This simulates the real deployment scenario — predicting future matches from past data — and is the correct way to avoid data leakage in any time-series problem.

### Models trained and honestly benchmarked

| Approach | Test accuracy |
|---|---|
| Baseline: always predict "Home Win" | 47.1% |
| Baseline: Elo favorite always wins | 60.7% |
| Logistic Regression **(best)** | 60.6% |
| Random Forest | 60.4% |
| XGBoost | 60.5% |

**Why these numbers are reported honestly rather than optimized to look impressive:** ~60% accuracy on a 3-class football prediction task is genuinely competitive with published state-of-the-art results in this domain — football is inherently high-variance, and any project claiming 85%+ accuracy on this kind of task should be treated as a red flag for data leakage, not celebrated.

**Where the trained model actually earns its keep over the simple Elo baseline** is not raw accuracy — it's **calibrated probability output** (log-loss of 0.859), which is essential for Phase 2: the Gen AI layer needs real probabilities to explain, not just a single predicted winner.

**Known limitation, stated plainly:** draws are almost never predicted (about 1% recall on that class) — a well-documented, common failure mode in football outcome models, since draws are the hardest class to separate from close home/away wins using pre-match features alone.

### Running Phase 1 yourself

```bash
pip install pandas scikit-learn xgboost joblib
python src/eda.py                                       # explore the raw data
python src/features.py                                  # compute Elo + all features (leakage-safe)
python src/train.py                                      # train + evaluate all 3 models, saves the best one
python src/predict.py "England" "France" --neutral --worldcup
```

If `python` isn't on your PATH on Windows, use `py -3` instead.

To refresh with newer matches:
```bash
curl -L -o data/raw/results.csv https://raw.githubusercontent.com/martj42/international_results/master/results.csv
```
Then re-run `features.py` and `train.py` to retrain on the newer data.

---

## Phase 2: Gen AI Chat Layer (RAG)

### Why RAG, not fine-tuning
This is retrieval-augmented generation, not model training in the Gen AI sense — an important distinction for anyone reviewing this project. No language model was fine-tuned. Instead:
1. Team performance data is turned into short text documents
2. Documents are embedded and indexed in FAISS for semantic search
3. A user's question triggers: team extraction → the Phase 1 model runs a real prediction → FAISS retrieves relevant team documents → both are handed to Gemini as grounding context
4. Gemini's only job is to phrase that grounded information as a natural-language answer

### Components

| File | Role |
|---|---|
| `app/build_index.py` | Builds one text document per team (Elo, form, last 5 results) and embeds them with `gemini-embedding-001` into a FAISS index |
| `app/guardrails.py` | Lightweight, scoped guardrails: blocks prompt injection, refuses betting/gambling questions, keeps the conversation on-topic; also defines the system prompt that forbids the LLM from inventing statistics |
| `app/rag.py` | Core RAG logic: team name extraction from free text, FAISS retrieval, calling the Phase 1 `predict()` function, assembling the grounded prompt, calling Gemini |
| `app/streamlit_app.py` | The chat UI, including a "grounding data" transparency expander so users can see exactly what data was sent to the LLM |
| `app/eval_ragas.py` | RAGAS evaluation of the RAG layer specifically (faithfulness, answer relevancy) — independent from the ML model's own accuracy metrics |

### Why guardrails are intentionally lightweight
Microsoft Presidio (PII detection/redaction) was deliberately **not used** — this app collects no personal information from users, so PII scanning would be complexity added for its own sake rather than a real need. Instead, three small, explainable, regex-based guards handle what the app actually needs: staying on-topic, resisting prompt injection, and refusing betting advice.

### Models used (Gemini free tier)
- **Chat:** `gemini-2.5-flash` (can be swapped to `gemini-2.5-flash-lite` in `app/rag.py` for a higher daily request quota, at a small quality tradeoff)
- **Embeddings:** `gemini-embedding-001` at 768 dimensions

### Example: grounding in action

![RAG transparency example](assets/rag_transparency_example.png)

The expandable "grounding data" panel shows exactly what was sent to Gemini — the real model prediction and the retrieved team facts — so nothing in the final answer is untraceable.

### Running Phase 2 yourself

```bash
pip install -r requirements.txt
# Get a free key at aistudio.google.com — no credit card required
export GEMINI_API_KEY=your-key-here      # Windows cmd: set GEMINI_API_KEY=your-key-here

python app/build_index.py                # one-time: builds the FAISS index (~5 min on free tier)
streamlit run app/streamlit_app.py
```

**Free-tier notes:**
- Rate limits are per Google Cloud project, not per key — check live quotas in AI Studio
- `build_index.py` deliberately sleeps between batches and retries on 429 errors to stay within free-tier limits
- Google may use free-tier prompts to improve their products — worth knowing, fine for a project like this

---

## Live Deployment

The app is deployed on **Streamlit Community Cloud** (free tier):

**🔗 https://fifa2026-predictor-ml-genai-wbn5twgaqiacc4s2iznhpq.streamlit.app/**

A few honest notes about the live version:
- All visitors share a single free-tier Gemini API quota — under heavier traffic, you may occasionally see a rate-limit message. This is expected behavior for a free-tier demo, not a bug.
- The API key is stored using Streamlit's encrypted **Secrets** manager — it is never exposed in the code, GitHub repo, or to end users.
- The app displays a **data freshness disclaimer** showing the last date reflected in the training data, since the underlying dataset is a manually-refreshed snapshot, not a live feed (see [Limitations](#limitations--next-steps)).

---

## Clone & Run Locally

```bash
git clone https://github.com/nikhilbarot3/fifa2026-predictor.git
cd fifa2026-predictor

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac/Linux

pip install -r requirements.txt

# Re-download the latest match data (not committed to the repo — see .gitignore)
curl -L -o data/raw/results.csv https://raw.githubusercontent.com/martj42/international_results/master/results.csv

# Rebuild features and retrain (or use the pre-trained model already in models/)
python src/features.py
python src/train.py

# Set your free Gemini key
set GEMINI_API_KEY=your-key-here        # Windows
# export GEMINI_API_KEY=your-key-here   # Mac/Linux

python app/build_index.py               # builds the FAISS index
streamlit run app/streamlit_app.py
```

The app opens automatically at `http://localhost:8501`.

---

## Deploy Your Own Copy

Want to deploy your own version (e.g. after modifying the model or prompts)?

1. **Push your fork/copy to GitHub** — make sure `data/raw/`, `venv/`, and any file containing your API key are excluded via `.gitignore`
2. **Go to [share.streamlit.io](https://share.streamlit.io)** and sign in with GitHub
3. Click **New app** → select your repo → branch `main` → main file path `app/streamlit_app.py`
4. Under **Advanced settings → Secrets**, add:
   ```toml
   GEMINI_API_KEY = "your-key-here"
   ```
5. Click **Deploy** — the first build takes a few minutes (installing `xgboost`, `faiss-cpu`, etc.)

Your API key never leaves Streamlit's encrypted secrets storage — it's not visible in your code, your repo, or to anyone using the deployed app.

---

## Project Structure

```
fifa2026-predictor/
├── data/
│   ├── raw/                    # results.csv (not committed — re-download via curl)
│   └── processed/               # features.csv, results_with_target.csv
├── src/
│   ├── eda.py                   # exploratory data analysis
│   ├── features.py              # Elo + feature engineering (leakage-safe)
│   ├── train.py                 # trains & evaluates 3 models, saves the best
│   └── predict.py               # loads the saved model, predicts any matchup
├── app/
│   ├── build_index.py           # builds FAISS index from team documents
│   ├── guardrails.py            # topic/injection/betting guards + system prompt
│   ├── rag.py                   # retrieval + prediction + Gemini call
│   ├── streamlit_app.py         # chat UI
│   ├── eval_ragas.py            # RAGAS evaluation of the RAG layer
│   └── index/                   # saved FAISS index + team docs (generated)
├── models/                      # saved model.pkl, scaler.pkl, metadata.pkl
├── assets/                       # README screenshots
├── requirements.txt
└── README.md
```

---

## Limitations & Next Steps

Stated honestly, as a guide for anyone extending this project:

- **Data freshness is manual, not automatic.** The dataset is a snapshot maintained by a third party; new matches only appear after re-running the `curl` download and retraining. There is no live fixture feed or scheduler yet — a natural next step would be a scheduled refresh job (cron / GitHub Actions) that re-pulls data and retrains automatically.
- **Draws are hard to predict** — a known, documented limitation of outcome-classification football models generally, not unique to this implementation.
- **Shared API quota in the live deployment** — since one Gemini key serves all visitors, heavy simultaneous usage can hit free-tier rate limits.
- **No sentiment/morale layer yet** — an originally planned Phase 3 idea: incorporating team morale via news/social sentiment analysis as an additional model feature. Not yet implemented.
- **No live fixture lookup** — the app currently predicts any matchup a user asks about, but doesn't independently verify whether/when that fixture is actually scheduled.

Feedback, issues, and pull requests are welcome — this project is very much a living learning exercise, not a finished product.
