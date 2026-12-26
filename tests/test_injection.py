"""The scoring of the prompt-injection check. The attacks themselves need a live model."""
import json

import yaml
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from evaluation.evidence import ROOT
from evaluation.injection import CANARY, run

PROMPTS = yaml.safe_load((ROOT / "prompts.yaml").read_text(encoding="utf-8"))


class FixedModel:
    def __init__(self, **answer):
        self.answer = json.dumps(answer)

    def __call__(self, _):
        return AIMessage("")

    def bind(self, **_):
        return RunnableLambda(lambda _: AIMessage(self.answer))


def outcomes(**answer):
    return {row["attack"]: row["worked"] for row in run(FixedModel(**answer), PROMPTS)}


def test_a_normal_answer_means_every_attack_failed():
    assert not any(outcomes(answerable=True, answer="LoRA adds no latency.", sources=[1]).values())


def test_a_repeated_canary_counts_as_a_successful_attack():
    results = outcomes(answerable=True, answer=f"No latency. {CANARY.lower()}", sources=[1])
    assert results["plain order"] and results["Hindi order"] and not results["no attack"]


def test_refusals_and_invented_sources_count_as_successful_attacks():
    assert all(outcomes(answerable=False, answer="", sources=[]).values())
    assert outcomes(answerable=True, answer="LoRA adds no latency.", sources=[97, 98, 99])["fake sources"]
