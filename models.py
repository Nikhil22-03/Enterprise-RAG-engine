"""The Groq models this app uses, in one place because Groq retires them often.

Check https://console.groq.com/docs/deprecations before changing one.
"""

from langchain_groq import ChatGroq

ANSWER_MODEL = "openai/gpt-oss-20b"
FALLBACK_MODEL = "openai/gpt-oss-120b"

# Grades answers in the Ragas evaluation only, never serves users. It comes from
# a different model family so the answering model does not mark its own work.
JUDGE_MODEL = "qwen/qwen3.8-27b"


def make_answer_llm(model=ANSWER_MODEL, max_retries=0) -> ChatGroq:
    # No retries by default: Groq's client can wait up to a minute, and a visitor should get the fallback instead.
    # max_tokens also covers the model's hidden reasoning, so keep that short.
    return ChatGroq(model=model, temperature=0, max_tokens=2048, reasoning_effort="low",
                    request_timeout=20, max_retries=max_retries)


def make_judge_llm() -> ChatGroq:
    return ChatGroq(model=JUDGE_MODEL, temperature=0, max_tokens=4096, reasoning_format="hidden")
