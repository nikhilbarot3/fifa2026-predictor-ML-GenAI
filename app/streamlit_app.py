"""FIFA 2026 Match Predictor - Streamlit chat app (Gemini version).

Run:
    export GEMINI_API_KEY=...   # free key from aistudio.google.com
    python3 app/build_index.py  # once, builds FAISS index
    streamlit run app/streamlit_app.py
"""
import os
import sys

import streamlit as st
import pandas as pd

sys.path.insert(0, "app")
sys.path.insert(0, "src")

from guardrails import check
from rag import answer

st.set_page_config(page_title="FIFA 2026 Predictor", page_icon="⚽")
st.title("⚽ FIFA 2026 Match Predictor")
_last_date = pd.read_csv("data/processed/features.csv", usecols=["date"])["date"].max()


st.caption(
    "Predictions come from an ML model trained on 48k+ international matches "
    "(1872–2026). ~60% historical accuracy — football is genuinely unpredictable. "
    "Not betting advice."
)

st.info(f"📅 Data last updated: {_last_date}. Matches after this date are not yet reflected — "
           "predictions for very recent fixtures may not account for the latest results.")

# if not os.environ.get("GEMINI_API_KEY"):
#     st.error("Set the GEMINI_API_KEY environment variable and restart. "
#              "Get a free key at aistudio.google.com")
#     st.stop()

api_key = os.environ.get("GEMINI_API_KEY") or st.secrets.get("GEMINI_API_KEY", None)
if not api_key:
    st.error("GEMINI_API_KEY not set.")
    st.stop()
os.environ["GEMINI_API_KEY"] = api_key

from google import genai
client = genai.Client()

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if query := st.chat_input("Who will win England vs France?"):
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    ok, refusal = check(query)
    with st.chat_message("assistant"):
        if not ok:
            st.markdown(refusal)
            st.session_state.messages.append({"role": "assistant", "content": refusal})
        else:
            with st.spinner("Retrieving data and asking the model..."):
                try:
                    reply, prompt_used = answer(query, client)
                except Exception as e:
                    reply, prompt_used = f"Something went wrong: {e}", ""
            st.markdown(reply)
            if prompt_used:
                with st.expander("🔍 Grounding data sent to the LLM (transparency)"):
                    st.code(prompt_used)
            st.session_state.messages.append({"role": "assistant", "content": reply})
