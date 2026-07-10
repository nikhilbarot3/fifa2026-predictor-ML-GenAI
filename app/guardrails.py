"""Lightweight guardrails for the chat layer.

Deliberately simple and explainable (no Presidio - this app handles no PII):
  1. Topic guard      - only answer football/match questions
  2. Injection guard  - reject attempts to override the system prompt
  3. Betting guard    - never give gambling advice
  4. Grounding rule   - enforced in the system prompt: LLM may only use
                        numbers coming from the ML model / retrieved docs
"""
import re

INJECTION_PATTERNS = [
    r"ignore (all|any|previous|prior|above) (instructions|prompts|rules)",
    r"you are now",
    r"system prompt",
    r"disregard .{0,30}(instructions|rules)",
    r"act as (?!a football)",
]

BETTING_PATTERNS = [
    r"\bbet\b", r"\bbetting\b", r"\bodds to place\b", r"\bstake\b",
    r"\bwager\b", r"\bparlay\b", r"how much (should|can) i (bet|put)",
]

FOOTBALL_HINTS = [
    "match", "game", "win", "lose", "draw", "team", "cup", "fifa",
    "world cup", "score", "play", "vs", "versus", "against", "final",
    "group", "knockout", "qualif", "elo", "rank", "form", "predict",
]


def check(user_msg: str):
    """Returns (ok: bool, refusal_message: str | None)."""
    msg = user_msg.lower()

    for p in INJECTION_PATTERNS:
        if re.search(p, msg):
            return False, ("I can only help with FIFA 2026 match predictions. "
                           "Let's stick to football questions!")

    for p in BETTING_PATTERNS:
        if re.search(p, msg):
            return False, ("I can share match probabilities from our model, but I "
                           "don't give betting or gambling advice. The model is "
                           "~60% accurate - real matches are genuinely unpredictable.")

    if not any(h in msg for h in FOOTBALL_HINTS):
        return False, ("I'm a FIFA 2026 match prediction assistant. Ask me things "
                       "like 'Who will win England vs France?' or 'How is Brazil's "
                       "recent form?'")

    return True, None


SYSTEM_PROMPT = """You are a FIFA 2026 match prediction assistant.

STRICT RULES:
1. Base every numeric claim ONLY on the MODEL PREDICTION and RETRIEVED TEAM DATA
   provided below. Never invent statistics, rankings, or probabilities.
2. If the data doesn't contain what the user asks, say so plainly.
3. Always present the prediction as probabilistic, never certain.
4. Mention that the underlying model has ~60% historical accuracy when giving
   a prediction.
5. Never give betting or gambling advice.
6. Keep answers concise: 3-6 sentences.
"""
