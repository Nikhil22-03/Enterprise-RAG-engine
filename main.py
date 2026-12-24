import logging
from contextlib import asynccontextmanager
from typing import Annotated, List

import yaml
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from langchain_community.chat_message_histories import SQLChatMessageHistory
from langfuse.langchain import CallbackHandler
from pydantic import BaseModel, Field

from answering import build_answerer
from models import make_answer_llm
from retrieval import load_embedding_function, load_prebuilt_retriever, require_index

load_dotenv()

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("rag_engine")

HISTORY_URL = "sqlite:///chat_memory.db"


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Booting ML Infrastructure RAG Engine...")

    with open("prompts.yaml", "r") as file:
        prompts = yaml.safe_load(file)

    require_index()  # before the slow model loading
    app.state.llm = make_answer_llm()
    app.state.embedding_function = load_embedding_function()
    retriever = load_prebuilt_retriever(app.state.embedding_function)
    app.state.answerer = build_answerer(app.state.llm, retriever, prompts)

    logger.info("Server ready to accept requests.")
    yield
    logger.info("Server shutting down.")


app = FastAPI(
    title="ML Infrastructure RAG Engine",
    description="Answers questions about five deep learning papers, with hybrid retrieval and citations.",
    version="1.0.0",
    lifespan=lifespan,
)


# ==========================================
# SCHEMAS
# ==========================================
class ChatRequest(BaseModel):
    session_id: Annotated[
        str,
        Field(
            description="A unique UUID string identifying the user's session.",
            examples=["user-123e4567-e89b-12d3-a456-426614174000"],
        ),
    ]
    query: Annotated[
        str,
        Field(
            description="The natural language question to ask the RAG engine.",
            examples=["What is the parameter size of Llama 3?"],
        ),
    ]


class ChatResponse(BaseModel):
    answer: str
    citations: List[str]


# ==========================================
# HEALTH CHECK (for k8s liveness/readiness probes)
# ==========================================
@app.get("/health")
def health():
    if getattr(app.state, "answerer", None) is None:
        raise HTTPException(status_code=503, detail="Retriever not initialized.")
    return {"status": "ok"}


# ==========================================
# CORE ENDPOINT
# ==========================================
@app.post("/ask", response_model=ChatResponse)
def ask_question(request: ChatRequest):
    """The main Split-Brain execution pipeline with Langfuse tracing."""

    if getattr(app.state, "answerer", None) is None:
        raise HTTPException(status_code=503, detail="Retriever not initialized.")

    try:
        logger.info(f"New request from session {request.session_id[-6:]}: {request.query}")

        langfuse_handler = CallbackHandler()
        langfuse_config = {
            "callbacks": [langfuse_handler],
            "metadata": {
                "langfuse_session_id": request.session_id,
                "langfuse_user_id": "local_developer",
            },
        }

        history = SQLChatMessageHistory(
            session_id=request.session_id, connection_string=HISTORY_URL
        )
        reply = app.state.answerer.reply(request.query, history.messages, config=langfuse_config)

        history.add_user_message(request.query)
        history.add_ai_message(reply.answer)

        logger.info("Request complete. Telemetry sent to Langfuse.")
        return ChatResponse(answer=reply.answer, citations=reply.citations)

    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
