import ntpath
from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter, sleep

import groq
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, ConfigDict, ValidationError

REFUSAL = "I cannot answer this based on the provided documents."


class ModelAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answerable: bool
    answer: str
    sources: list[int]


@dataclass(frozen=True)
class Reply:
    question: str
    answer: str
    citations: list[str]
    refused: bool
    documents: list[Document]


class UnusableReply(ValueError):
    """The model's reply was cut off, empty or not valid JSON."""


def complete_text(message):
    if message.response_metadata.get("finish_reason") == "length":
        raise UnusableReply()
    return message.text


def parse_answer(message):
    try:
        answer = ModelAnswer.model_validate_json(complete_text(message))
    except ValidationError as error:
        raise UnusableReply() from error
    answer.answer = answer.answer.replace("\x00", "")  # PostgreSQL cannot store this character
    if answer.answerable and not answer.answer.strip():
        raise UnusableReply()
    return answer


def invoke(primary, fallback, value, config):
    """Quick connection failures get one retry; anything else goes straight to the fallback model."""
    if fallback is None:
        return primary.invoke(value, config=config)
    failures = (groq.APIError, UnusableReply)
    try:
        return primary.invoke(value, config=config)
    except failures as error:
        retry = isinstance(error, (groq.APIConnectionError, groq.InternalServerError))
        if retry and not isinstance(error, groq.APITimeoutError):
            sleep(0.25)
            try:
                return primary.invoke(value, config=config)
            except failures:
                return fallback.invoke(value, config=config)
        return fallback.invoke(value, config=config)


@contextmanager
def timed(timings, name):
    start = perf_counter()
    try:
        yield
    finally:
        timings[name] = perf_counter() - start


class Answerer:
    def __init__(self, resolver, retriever, generator, fallback_resolver=None, fallback_generator=None):
        self.resolver = resolver
        self.retriever = retriever
        self.generator = generator
        self.fallback_resolver = fallback_resolver
        self.fallback_generator = fallback_generator

    def reply(
        self, question: str, history: list[BaseMessage], config: RunnableConfig | None = None, timings=None
    ) -> Reply:
        timings = {} if timings is None else timings
        if history:
            chat_history = "\n".join(f"{msg.type}: {msg.content}" for msg in history[-4:])
            with timed(timings, "resolve_seconds"):
                resolved = invoke(self.resolver, self.fallback_resolver,
                                  {"question": question, "chat_history": chat_history}, config)
            question = resolved.strip() or question

        with timed(timings, "search_seconds"):
            documents = self.retriever.invoke(question, config=config)
        if not documents:
            return Reply(question, REFUSAL, [], True, documents)

        context = "\n\n".join(
            f"[{number}] {doc.page_content}" for number, doc in enumerate(documents, start=1)
        )
        with timed(timings, "generate_seconds"):
            result = invoke(self.generator, self.fallback_generator, {"question": question, "context": context}, config)
        if not result.answerable or not result.answer.strip():
            return Reply(question, REFUSAL, [], True, documents)

        citations = []
        for number in dict.fromkeys(result.sources):
            if not 1 <= number <= len(documents):
                continue
            metadata = documents[number - 1].metadata
            # The index can contain Windows paths on any host.
            filename = ntpath.basename(metadata.get("source", "Unknown"))
            page = int(metadata.get("page", 0)) + 1
            label = f"{filename} (Page {page})"
            if label not in citations:
                citations.append(label)

        if not citations:
            return Reply(question, REFUSAL, [], True, documents)
        return Reply(question, result.answer, citations, False, documents)


def build_answerer(llm, retriever, prompts, fallback=None) -> Answerer:
    def chat_prompt(name):
        prompt = prompts[name]
        return ChatPromptTemplate.from_messages([("system", prompt["system"]), ("human", prompt["human"])])

    resolve_prompt = chat_prompt("question_resolver")
    answer_prompt = chat_prompt("qa_generator")
    # Sent directly because ChatGroq.with_structured_output drops strict=True,
    # and without it Groq does not guarantee valid JSON.
    response_format = {
        "type": "json_schema",
        "json_schema": {"name": "model_answer", "strict": True, "schema": ModelAnswer.model_json_schema()},
    }
    return Answerer(
        resolve_prompt | llm | complete_text,
        retriever,
        answer_prompt | llm.bind(response_format=response_format) | parse_answer,
        resolve_prompt | fallback | complete_text if fallback is not None else None,
        answer_prompt | fallback.bind(response_format=response_format) | parse_answer if fallback is not None else None,
    )
