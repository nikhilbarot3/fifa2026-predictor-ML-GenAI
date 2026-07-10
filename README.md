# FIFA 2026 Match Predictor — Phase 1 (ML Model)

## What this is
A 3-class match outcome predictor (Home Win / Draw / Away Win) trained on
48,187 international matches (1872 – July 2026, martj42 dataset from GitHub).

## Results (honest)
| Approach | Test accuracy (2023 – Jul 2026, 3,682 matches) |
|---|---|
| Always predict "Home Win" | 47.1% |
| Elo favorite wins (baseline) | 60.7% |
| Logistic Regression (best) | 60.6% |
| Random Forest | 60.4% |
| XGBoost | 60.5% |

Key takeaways:
- ~60% is state-of-the-art territory for international football. Do not trust
  any model claiming 85%+ (that means data leakage).
- The ML model's value over the Elo baseline is CALIBRATED PROBABILITIES
  (log_loss 0.859) — needed for the Gen AI layer.
- Draws are almost never predicted (1% recall) — a known limitation of
  football models. Discuss this in your report.

## How to run
    pip install pandas scikit-learn xgboost joblib
  python src/eda.py           # step 1: explore data
  python src/features.py      # step 2: Elo + form features (no leakage)
  python src/train.py         # step 3: train + evaluate 3 models
  python src/predict.py "England" "France" --neutral --worldcup

  # If `python` is not on your PATH on Windows, try:
  py -3 src/eda.py

## Data source
data/raw/results.csv from github.com/martj42/international_results
(same author as the Kaggle dataset). Re-download anytime for fresh matches:
    curl -L -o data/raw/results.csv https://raw.githubusercontent.com/martj42/international_results/master/results.csv

## Next: Phase 2 (Gen AI layer)
predict.py's `predict()` function returns (probabilities, context) —
feed both into your OpenAI prompt in the Streamlit app so the LLM explains
the model's numbers instead of inventing its own.

## Phase 2: Gen AI chat layer (RAG)

Files:
    app/build_index.py    - builds team docs + FAISS index (OpenAI embeddings)
    app/guardrails.py     - topic / injection / betting guards + grounded system prompt
    app/rag.py            - retrieval + ML prediction + prompt assembly + LLM call
    app/streamlit_app.py  - chat UI with a transparency expander
    app/eval_ragas.py     - RAGAS eval (faithfulness, answer_relevancy) of the RAG layer

Run (Gemini API - free tier):
    pip install -r requirements.txt
    # Get a free API key at aistudio.google.com (no credit card needed)
    export GEMINI_API_KEY=your-key-here
  python app/build_index.py           # one-time: builds FAISS index
    streamlit run app/streamlit_app.py

Models used (free tier):
    Chat:       gemini-2.5-flash   (~10 req/min free; swap to gemini-2.5-flash-lite in app/rag.py for a higher daily quota)
    Embeddings: gemini-embedding-001 (dim=768)

Free-tier notes:
    - Limits are per Google Cloud project; check live quotas in AI Studio
    - Free-tier prompts may be used by Google to improve products
    - build_index.py sleeps between batches to respect rate limits

Design decisions (be ready to defend these):
  - The LLM never predicts. The ML model predicts; the LLM explains.
  - Numbers in answers come only from predict() output + FAISS-retrieved docs.
  - Guardrails are deliberately lightweight (no Presidio - the app collects no PII).
  - RAGAS evaluates the RAG layer only; the ML model is evaluated in src/train.py.
