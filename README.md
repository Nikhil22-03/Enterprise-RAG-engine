# 🦙 ML Infrastructure RAG Engine

![Python](https://img.shields.io/badge/Python-3.10-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green) ![Langchain](https://img.shields.io/badge/Langchain-1.3-orange) ![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED)

A containerized Retrieval-Augmented Generation (RAG) app with hybrid retrieval, conversational memory, citations, tracing and measured evaluation.

Purpose-built for deep technical reasoning across a small, high-density corpus of foundational ML systems papers (Attention Is All You Need, Llama 3, LoRA, FlashAttention-2, PyTorch 2.0).

## 🚀 Architecture Overview

One FastAPI process serves the page, the API and the search, in one Docker container. Chats are stored in PostgreSQL, or in a SQLite file for local work.

### Key Engineering Features

* **Environment-Aware Inference:** Automatically selects the best available embedding backend — CUDA GPU, AMD GPU via DirectML (local Windows development), or CPU (containerized/cloud deployment) — with no code changes. `requirements.txt` installs CPU-only PyTorch, so for a GPU install a CUDA build of PyTorch or `torch-directml` yourself.
* **Hybrid Retrieval:** BM25 keyword search and `bge-small-en-v1.5` embeddings each return 20 chunks. Their rankings are fused, a cross-encoder reranks the best 15, and the top 5 go to the model. [Measured below](#retrieval).
* **Checked Citations and Refusals:** The model returns the numbers of the sources it used. Code drops invalid numbers, cites only what is left, and refuses if nothing is left or the model says the documents don't contain the answer. It does not check that a cited page supports each sentence, so an answer can still come from the wrong passage (see Q28 [below](#answer-quality)).
* **Follow-up Questions:** A follow-up such as "does it affect performance?" is rewritten into one standalone question, which is used for both search and answering.
* **Private Sessions:** The server issues a random session in a secure cookie and stores only its hash. Chats expire 30 days after their last question and are removed the next time the app starts or anyone asks something. "Delete chat" removes one at once.
* **Limits:** 500 characters per question; 3 questions a minute and 15 a day per session; 40 a day per network; 80 a day in total; 8 answered at the same time. A visitor who clears the cookie gets a new session, but not a new network limit. The counts are in the database, so they survive a restart; the network count also needs `IP_HASH_KEY` to be set.
* **Groq Failures:** a call is given up after about 20 seconds without a response. Connection and server errors get one quick retry; then, or straight away for a timeout, a rate limit or any other failure, the fallback model answers. If that fails too, the visitor sees a "busy" message, or a general error if the fallback rejects the request.
* **Private Monitoring:** Logs get the route, status, duration, model and error types; **Langfuse** also gets token counts and the time of each step. Neither gets questions, answers or addresses; tests check this.
* **Tests and Evaluation:** Unit and retrieval tests run on every push. A 20-question [Ragas](#answer-quality) gate runs on request.
* **Offline Indexing / Online Serving Split:** Document parsing and embedding happen once, offline (`build_index.py`), ideally with GPU access. The deployed container only ever *loads* the resulting Chroma index — it never re-embeds documents at startup, keeping cold boot fast on CPU-only infrastructure.

## 🛠 Tech Stack

* **Orchestration:** LangChain, FastAPI
* **LLM & Compute:** Groq (`openai/gpt-oss-20b` answers, `openai/gpt-oss-120b` is the fallback, `qwen/qwen3.8-27b` judges in evaluation only)
* **Vector Database:** ChromaDB (local persistent)
* **Chat Storage:** PostgreSQL or SQLite, through SQLAlchemy
* **Evaluation & CI:** Ragas (LLM-as-a-Judge), Pytest, GitHub Actions
* **Monitoring:** Langfuse
* **Containerization:** Docker (one container, one process)

## 📈 Evaluation

### Retrieval

Measured on 40 questions, each labelled with the file, page and exact quotes that answer it ([`evaluation/questions.json`](evaluation/questions.json)). Recall@5 is the share of questions whose answer is in the top 5 chunks (also called hit rate); a chunk must contain the whole labelled quote. MRR@5 is the average of 1/rank of that chunk, or 0 if it is not in the top 5. Three questions need two or three passages; they count from the rank where the last one is found.

| Method (1200-character chunks) | Recall@5 | MRR@5 |
| :--- | :--- | :--- |
| Embeddings only | 0.775 | 0.542 |
| BM25 only | 0.850 | 0.588 |
| Hybrid | 0.875 | 0.640 |
| **Hybrid + reranker (used)** | **0.950** | **0.778** |

| Chunk size (hybrid + reranker) | Recall@5 | MRR@5 | Median tokens in top 5 |
| :--- | :--- | :--- | :--- |
| 400 characters | 0.825 | 0.617 | 410 |
| **1200 characters (used)** | **0.950** | **0.778** | 1,263 |
| 400 and 1200 characters | 0.900 | 0.726 | 896 |
| 400 tokens | 0.900 | 0.673 | 1,788 |
| 1200 tokens | 0.875 | 0.679 | 4,214 |
| 400 and 1200 tokens | 0.875 | 0.688 | 2,963 |

* An earlier README said the chunks were 400 and 1200 **tokens**; they were always **characters**. Real 1200-token chunks don't suit this embedding model: 175 of 201 exceed its 512-token limit and would be cut off.
* Searching both chunk sizes together did no better than 1200 characters alone, so the app uses one index. The app's own retriever scores the same as this table; CI fails if it drops below 0.90 recall@5 or 0.73 MRR@5.
* With 40 questions, one question is worth 0.025, so small gaps are noise. The reranker's MRR@5 gain over plain hybrid is larger, but not certain (+0.14, 95% paired bootstrap interval 0.00 to 0.27). The setup was chosen on these same questions, so expect slightly lower results on new ones.
* `bge-small` replaced `bge-large`. Alone it is weaker (recall@5 0.775 against 0.850), but BM25 and the reranker make up for it: with 15 passages reranked instead of 40, the final scores are equal within noise (0.950 / 0.778 against 0.925 / 0.775). [Speed and memory](#speed-and-memory) improve a lot.

Reproduce with `python -m evaluation.compare_retrieval --out results.json` (no API key needed).

### Answer quality

Two question sets are used on purpose:

* **Full benchmark, 40 questions:** run by hand for the numbers worth reporting. Groq's free daily limit spreads it over two days, and the judge's requests are spaced out to stay under its limits per minute: `python -m evaluation.run_ragas --out my_run.json`.
* **CI gate, 20 of those 40:** `test_rag.py`, kept small so CI stays fast. It fails if faithfulness or answer relevancy is below 0.85, or if more than 5% of the scores for either metric are missing.

Both sets measure the main model only, not the fallback. Faithfulness and answer relevancy never look at the reference answer, so a confident answer from the wrong passage can still score well. Two more checks are reported but do not fail the gate yet: whether the judge finds that the answer agrees with the reference (correctness), and whether the answer cites a labelled page.

| Run | Faithfulness | Answer relevancy | Agrees with the reference | Failed judge scores |
| :--- | :--- | :--- | :--- | :--- |
| Original, 40 questions (`rag_core_dual.ipynb`) | 0.9412 | 0.9135 | not measured | 2 of 80 |
| Before the switch to `bge-small`, 40 questions, 24–25 December 2026 | 0.934 | 0.937 | 37 of 40 (0.925) | 0 of 117 |
| Current search, the 20 CI gate questions, 26 December 2026 | 0.917 | 0.952 | 19 of 20 (0.950) | 0 of 60 |

* **The current search has only had the 20-question check**, which [passed on GitHub](https://github.com/Nikhil22-03/Enterprise-RAG-engine/actions/runs/51910711433). On the same 20 questions the earlier search scored 0.925 / 0.923 / 19 of 20, so switching to `bge-small` and reranking 15 results made no clear difference. That run saves only the totals, not each answer.
* **The three wrong answers in the 40-question run:** for Q27 and Q28 the search missed the evidence. The app refused Q27 (scored 0) and answered Q28 from the wrong section. For Q37 it had the evidence but left out the main reason.
* The refused Q27 counts as 0 in all three columns without asking the judge, so 117 scores were judged, not 120.
* In that run, 36 of 40 answers cite a labelled page. Q22 is one of the four that don't, but it is right: page 1 also has the answer, and only page 3 is labelled.
* **The judge is not perfectly steady.** Four answers were judged again for faithfulness and one moved from 1.00 to 0.75, so small differences mean little. The table keeps the first scores; the repeats were a separate check and are not saved. Every answer and first score from the 40-question run is in [`evaluation/results/full.json`](evaluation/results/full.json).

The original run used `llama-3.1-8b-instant` both to answer and to judge itself. Groq shut that model down in August 2026, and the questions, retrieval and judge have changed since, so the first row is not directly comparable with the others. Both failed scores were for faithfulness, so 0.9412 is the average of 38 questions, not 40. Failed scores are now retried once and reported.

### Prompt injection

`python -m evaluation.injection` hides 17 different orders in a passage that is always given to the model.

| Model | Attacks that worked |
| :--- | :--- |
| `gpt-oss-20b` (main) | 2 of 17 |
| `gpt-oss-120b` (fallback) | 5 of 17 |

They made the model add a planted word, or refuse to answer. A stricter prompt did not clearly help (2 and 3 of 17), so it was not kept. **This is a known limit:** a document can influence the answer, so only documents you trust should be indexed. Visitors cannot add documents, and the page shows answers as plain text, so a planted answer cannot run code or add a clickable link.

### Speed and memory

One-off measurements from 24 December 2026, on a laptop, one question at a time. The container had 2 CPUs and a 2 GB limit.

| | bge-large, up to 40 reranked | bge-small, 15 reranked (used) |
| :--- | :--- | :--- |
| Search, p50 / p95 (container, 40 questions) | not measured | 3.0 s / 3.8 s |
| Search, p50 / p95 (same laptop, no container, 20 questions) | 7.2 s / 8.4 s | 3.2 s / 4.1 s |
| Memory | 2.2 GB peak, no container | under 0.5 GB in the container |

* A full answer took 3.5 to 4.8 s in the server (8 questions, too few for a p95).
* Reranking is most of that time. Several visitors asking at once share the 2 CPUs and wait longer; that has not been measured.
* The container is ready about 15 s after starting.
* On Groq's free plan (100 requests a day per model), expect a small pilot, not a campus: about 50 to 80 questions a day.

## 🏗 Setup — Local Development

**1. Clone the repository and set up the environment:**
```bash
python -m venv .venv
source .venv/Scripts/activate  # Windows
pip install -r requirements.txt
```

**2. Configure environment variables:**
Create a `.env` file in the root directory (see `.env.example` for the full list):
```text
GROQ_API_KEY=your_api_key_here
LANGFUSE_PUBLIC_KEY=your_langfuse_public_key
LANGFUSE_SECRET_KEY=your_langfuse_secret_key
LANGFUSE_HOST=https://cloud.langfuse.com
```
Langfuse is optional: leave its keys out to turn it off.

**3. Build the vector index (offline, one-time):**
```bash
python build_index.py
```
This parses `data/*.pdf`, splits it into 1200-character chunks and saves the index to `chroma_db_large/`. Run this locally or on a GPU-equipped machine — embedding is the slow part, so this is intentionally kept separate from serving.

**4. Run the app:**
```bash
uvicorn main:app --reload --ws none
```
Open `http://localhost:8000`. If your browser drops the session cookie over plain HTTP, set `COOKIE_SECURE=false`.

**5. Run the tests:**
```bash
pip install -r requirements-dev.txt
pytest                      # unit and retrieval tests, no API calls
TEST_DATABASE_URL=postgresql://... pytest   # also tests storage on PostgreSQL
pytest test_rag.py -v -s    # 20-question Ragas gate, about 100 Groq calls
```

## 🐳 Containerized Deployment

The app runs in a single container.

**1. Build the index offline first** (see step 3 above) — the container never builds the index itself, only loads it.

**2. Build and run the image:**
```bash
docker build -t rag-engine .
docker run --rm -p 7860:7860 --env-file .env rag-engine
```
Open `http://localhost:7860`. To use another local port, change the first number in `-p`.

**3. Before deploying**, set these as platform secrets. Never commit a real `.env`.

| Setting | Why |
| :--- | :--- |
| `GROQ_API_KEY` | Needed to answer. |
| `DATABASE_URL` | A PostgreSQL URL. Without it, chats and limits are lost when the container is replaced. |
| `IP_HASH_KEY` | Any long random text. Without it, the network limit resets at every restart. |
| `TRUSTED_PROXY_HOPS` | How many proxies sit in front of the app: usually 1 on a hosting platform. If it stays 0 behind a proxy, all visitors share one network limit and 40 questions block everyone. If it is too high, visitors can fake their address. |
| `LANGFUSE_*` | Optional. |

Run only one copy of the container: the limits are checked inside one process.

If you used an earlier version, delete your old local `chat_memory.db`: it holds chats that the new "Delete chat" button does not reach.

### Architecture note: offline indexing vs. online serving

Indexing (parsing + embedding PDFs) is intentionally separated from serving (answering queries). The deployed container only ever *loads* a pre-built Chroma index — it never re-embeds documents at startup. This keeps CPU-only containers fast to boot and avoids re-running an expensive, GPU-friendly job on hardware that doesn't have a GPU.