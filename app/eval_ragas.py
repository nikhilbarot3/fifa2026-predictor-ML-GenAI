"""RAGAS evaluation of the RAG layer (Gemini version).

RAGAS needs an LLM as "judge". By default it uses OpenAI; to stay fully on
your free Gemini tier we wrap Gemini via LangChain.

Install:
    pip install ragas datasets langchain-google-genai

Run:
    export GEMINI_API_KEY=...   # some versions read GOOGLE_API_KEY - set both
    export GOOGLE_API_KEY=$GEMINI_API_KEY
    python3 app/eval_ragas.py

NOTE on free-tier rate limits (~10 requests/min for gemini-2.5-flash):
RAGAS makes many judge calls. This script sleeps between questions and uses
only 8 questions + 2 metrics to stay under the daily quota. If you hit 429
errors, reduce questions or rerun later.
"""
import sys
import time

sys.path.insert(0, "app")
sys.path.insert(0, "src")

TEST_QUESTIONS = [
    "Who will win England vs France?",
    "Who wins Argentina vs Brazil in the World Cup?",
    "How is Spain's recent form?",
    "Predict Germany vs Japan",
    "Is Morocco stronger than Portugal right now?",
    "Who will win Mexico vs United States?",
    "Netherlands vs Croatia - who is the favorite?",
    "Who would win between Italy and Belgium?",
]


def main():
    from google import genai
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import faithfulness, answer_relevancy
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
    from rag import answer

    client = genai.Client()

    records = {"question": [], "answer": [], "contexts": []}
    for q in TEST_QUESTIONS:
        print(f"Q: {q}")
        reply, prompt_used = answer(q, client)
        records["question"].append(q)
        records["answer"].append(reply)
        records["contexts"].append([prompt_used])
        print(f"A: {reply[:120]}...\n")
        time.sleep(7)  # free-tier friendly

    judge_llm = LangchainLLMWrapper(ChatGoogleGenerativeAI(model="gemini-2.5-flash"))
    judge_emb = LangchainEmbeddingsWrapper(GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001"))

    ds = Dataset.from_dict(records)
    result = evaluate(ds, metrics=[faithfulness, answer_relevancy],
                      llm=judge_llm, embeddings=judge_emb)
    print("\n=== RAGAS RESULTS ===")
    print(result)
    print("\nInterpretation:")
    print("  faithfulness  > 0.85 = answers stick to retrieved/model data (good)")
    print("  answer_relevancy > 0.80 = answers address the question (good)")
    print("If faithfulness is low, tighten SYSTEM_PROMPT rules in guardrails.py.")


if __name__ == "__main__":
    main()
