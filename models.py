"""The Groq models this app uses, in one place because Groq retires them often.

Check https://console.groq.com/docs/deprecations before changing one.
"""

from langchain_groq import ChatGroq

ANSWER_MODEL = "openai/gpt-oss-20b"

# Grades answers in the Ragas evaluation only, never serves users. It comes from
# a different model family so the answering model does not mark its own work.
JUDGE_MODEL = "qwen/qwen3.8-27b"


def make_answer_llm() -> ChatGroq:
    # max_tokens also covers the model's hidden reasoning, so keep that short.
    return ChatGroq(model=ANSWER_MODEL, temperature=0, max_tokens=2048, reasoning_effort="low")


def make_judge_llm() -> ChatGroq:
    return ChatGroq(model=JUDGE_MODEL, temperature=0, max_tokens=4096, reasoning_format="hidden")
