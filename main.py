import logging
import math
import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from threading import BoundedSemaphore
from typing import Annotated

import yaml
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from langfuse import Langfuse
from opentelemetry.sdk.trace import TracerProvider
from pydantic import BaseModel, ConfigDict, StringConstraints

from answering import build_answerer
from models import FALLBACK_MODEL, make_answer_llm
from request_safety import BUSY, ModelUsage, RequestMiddleware, network_hash
from retrieval import load_embedding_function, load_prebuilt_retriever, require_index
from storage import DEFAULT_URL, SESSION_AGE, Storage

load_dotenv()

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("rag_engine")
# The access logger includes client IPs and the Groq debug logs include payloads.
for name in ("uvicorn.access", "groq._base_client", "groq._response", "langchain_core.callbacks.manager"):
    logging.getLogger(name).disabled = True
for name in ("httpx", "httpx2", "sentence_transformers"):  # at INFO: a line per call, and progress bars
    logging.getLogger(name).setLevel(logging.WARNING)

PROCESS_IP_KEY = secrets.token_bytes(32)

# Questions answered at the same time. More are turned away at once instead of waiting,
# so they cannot hold all of the server's 40 threads.
asking = BoundedSemaphore(8)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Booting ML Infrastructure RAG Engine...")

    with open("prompts.yaml", "r", encoding="utf-8") as file:
        app.state.prompts = yaml.safe_load(file)

    require_index()  # before the slow model loading
    app.state.llm = make_answer_llm()
    app.state.embedding_function = load_embedding_function()
    app.state.retriever = load_prebuilt_retriever(app.state.embedding_function)
    app.state.answerer = build_answerer(app.state.llm, app.state.retriever, app.state.prompts,
                                        fallback=make_answer_llm(FALLBACK_MODEL))
    app.state.trusted_hops = int(os.getenv("TRUSTED_PROXY_HOPS", "0"))
    app.state.cookie_secure = os.getenv("COOKIE_SECURE", "true").lower() != "false"
    key = os.getenv("IP_HASH_KEY")
    app.state.ip_key = key.encode("utf-8") if key else PROCESS_IP_KEY
    app.state.storage = Storage(os.getenv("DATABASE_URL", DEFAULT_URL))
    app.state.langfuse = None
    if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
        try:
            app.state.langfuse = Langfuse(tracer_provider=TracerProvider())
        except Exception:
            pass

    logger.info("Server ready to accept requests.")
    try:
        yield
    finally:
        app.state.storage.engine.dispose()
        if app.state.langfuse is not None:
            try:
                app.state.langfuse.flush()
                app.state.langfuse.shutdown()
            except Exception:
                pass
        logger.info("Server shutting down.")


app = FastAPI(
    title="ML Infrastructure RAG Engine",
    description="Answers questions about five deep learning papers, with hybrid retrieval and citations.",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(RequestMiddleware)
app.mount("/static", StaticFiles(directory="static"))

# Only these files can be downloaded, so a visitor can open a cited page.
PAPERS = {path.name: path for path in Path("data").glob("*.pdf") if path.is_file()}

PAGE_HEADERS = {
    # The page may only run its own script and talk to this server.
    "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; img-src data:; "
                               "connect-src 'self'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


NO_NUL = r"^[^\x00]*$"  # PostgreSQL cannot store this character


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500, pattern=NO_NUL)]


class Message(BaseModel):
    role: str
    content: str
    citations: list[str]


class ChatResponse(BaseModel):
    answer: str
    citations: list[str]
    refused: bool


def limit_message(name: str, seconds: int) -> str:
    count, unit = (math.ceil(seconds / 60), "minute") if seconds < 3600 else (math.ceil(seconds / 3600), "hour")
    reason = "The app has" if name == "global_day" else "You have"
    return f"{reason} reached the question limit. Please try again in about {count} {unit}{'s' * (count > 1)}."


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, error: RequestValidationError):
    request.state.error_class = type(error).__name__
    return JSONResponse({"detail": "Please send a question between 1 and 500 characters."}, 422)


@app.get("/", include_in_schema=False)
def page():
    return FileResponse("page.html", headers=PAGE_HEADERS)


@app.get("/papers/{name}", include_in_schema=False)
def paper(name: str):
    if name not in PAPERS:
        raise HTTPException(status_code=404, detail="Not found.")
    return FileResponse(PAPERS[name], headers={"X-Content-Type-Options": "nosniff"})


@app.get("/health")
async def health():  # async, so it answers even when every thread is busy
    if getattr(app.state, "answerer", None) is None:
        raise HTTPException(status_code=503, detail="Retriever not initialized.")
    return {"status": "ok"}


@app.post("/ask", response_model=ChatResponse)
def ask_question(chat: ChatRequest, request: Request):
    if getattr(app.state, "answerer", None) is None:
        raise HTTPException(status_code=503, detail="Retriever not initialized.")
    if not asking.acquire(blocking=False):  # checked first, so it uses up none of the visitor's questions
        raise HTTPException(status_code=503, detail=BUSY)
    try:
        return answer_question(chat, request)
    finally:
        asking.release()


def answer_question(chat: ChatRequest, request: Request) -> ChatResponse:
    storage = app.state.storage
    token, issued = storage.open_session(request.cookies.get("session"))
    network = network_hash(request, app.state.trusted_hops, app.state.ip_key)
    limit = storage.take_slot(token, network)
    if limit is not None:
        if issued:
            storage.delete_session(token)  # so blocked visitors cannot fill the database
        name, seconds = limit
        raise HTTPException(status_code=429, detail=limit_message(name, seconds), headers={"Retry-After": str(seconds)})

    request.state.usage = ModelUsage()
    request.state.timings = {}
    config = {"callbacks": [request.state.usage]}
    try:
        reply = app.state.answerer.reply(
            chat.query, storage.history(token), config=config, timings=request.state.timings
        )
        request.state.refused = reply.refused
        storage.save_exchange(token, chat.query, reply.answer, reply.citations)
    finally:
        # Sent with every answer, so the cookie lasts 30 days from the last question, like the chat.
        # Not sent if the chat was deleted meanwhile: it would replace the cookie of a newer chat.
        if storage.has_session(token):
            response = Response()
            response.set_cookie("session", token, max_age=int(SESSION_AGE.total_seconds()), path="/",
                                httponly=True, samesite="strict", secure=app.state.cookie_secure)
            request.state.session_cookie = response.headers["set-cookie"].encode("latin1")
    return ChatResponse(answer=reply.answer, citations=reply.citations, refused=reply.refused)


@app.get("/history", response_model=list[Message])
def history(request: Request, response: Response):
    response.headers["Cache-Control"] = "no-store"
    return app.state.storage.transcript(request.cookies.get("session"))


@app.delete("/session", status_code=204)
def delete_session(request: Request):
    app.state.storage.delete_session(request.cookies.get("session"))
    response = Response(status_code=204)
    response.delete_cookie("session", path="/", httponly=True, samesite="strict", secure=app.state.cookie_secure)
    return response
