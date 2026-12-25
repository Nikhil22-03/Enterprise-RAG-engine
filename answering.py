import logging
import ntpath
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, ConfigDict

REFUSAL = "I cannot answer this based on the provided documents."

logger = logging.getLogger("rag_engine")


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


class Answerer:
    def __init__(self, resolver, retriever, generator):
        self.resolver = resolver
        self.retriever = retriever
        self.generator = generator

    def reply(
        self, question: str, history: list[BaseMessage], config: RunnableConfig | None = None
    ) -> Reply:
        if history:
            chat_history = "\n".join(f"{msg.type}: {msg.content}" for msg in history[-4:])
            logger.info("Optimizing query...")
            resolved = self.resolver.invoke(
                {"question": question, "chat_history": chat_history}, config=config
            )
            question = resolved.strip() or question
            logger.info(f"Rewritten as: {question}")

        logger.info("Retrieving chunks...")
        documents = self.retriever.invoke(question, config=config)
        if not documents:
            return Reply(question, REFUSAL, [], True, documents)

        context = "\n\n".join(
            f"[{number}] {doc.page_content}" for number, doc in enumerate(documents, start=1)
        )
        logger.info("Generating response...")
        result = self.generator.invoke({"question": question, "context": context}, config=config)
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


def build_answerer(llm, retriever, prompts) -> Answerer:
    def chat_prompt(name):
        prompt = prompts[name]
        return ChatPromptTemplate.from_messages([("system", prompt["system"]), ("human", prompt["human"])])

    resolver = chat_prompt("question_resolver") | llm | StrOutputParser()
    # Sent directly because ChatGroq.with_structured_output drops strict=True,
    # and without it Groq does not guarantee valid JSON.
    response_format = {
        "type": "json_schema",
        "json_schema": {"name": "model_answer", "strict": True, "schema": ModelAnswer.model_json_schema()},
    }
    generator = (
        chat_prompt("qa_generator")
        | llm.bind(response_format=response_format)
        | StrOutputParser()
        | ModelAnswer.model_validate_json
    )
    return Answerer(resolver, retriever, generator)
