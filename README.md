# 🦙 ML Infrastructure RAG Engine

![Python](https://img.shields.io/badge/Python-3.10-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green) ![Langchain](https://img.shields.io/badge/Langchain-1.3-orange) ![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED)

A containerized Retrieval-Augmented Generation (RAG) app with hybrid retrieval, conversational memory, citations, tracing and measured evaluation.

Purpose-built for deep technical reasoning across a small, high-density corpus of foundational ML systems papers (Attention Is All You Need, Llama 3, LoRA, FlashAttention-2, PyTorch 2.0).

## 🚀 Architecture Overview

This system uses a decoupled split-brain architecture: a FastAPI backend manages vector operations and state, while a Streamlit frontend provides a seamless chat experience. The two are packaged into a single Docker container for deployment, with FastAPI running internally and Streamlit exposed on the container's public port.

### Key Engineering Features

* **Environment-Aware Inference:** Automatically selects the best available embedding backend — CUDA GPU, AMD GPU via DirectML (local Windows development), or CPU (containerized/cloud deployment) — with no code changes. `requirements.txt` installs CPU-only PyTorch, so for a GPU install a CUDA build of PyTorch or `torch-directml` yourself.
* **Hybrid Retrieval:** BM25 keyword search and `bge-large-en-v1.5` embeddings each return 20 chunks. Their rankings are fused, a cross-encoder reranks them, and the top 5 go to the model. [Measured below](#retrieval).
* **Checked Citations and Refusals:** The model returns the numbers of the sources it used. Code drops invalid numbers, cites only what is left, and refuses if nothing is left. The model is told to refuse when the sources don't contain the answer, but it can still use the wrong passage (see Q28 [below](#answer-quality)).
* **Follow-up Questions:** Chat history is stored with `SQLChatMessageHistory` (SQLite). A follow-up such as "does it affect performance?" is rewritten into one standalone question, which is used for both search and answering.
* **Observability:** Full telemetry integration with **Langfuse**, tracking P95 latency, token usage, and trace paths for every user query.
* **Tests and Evaluation:** Unit and retrieval tests run on every push. A 20-question [Ragas](#answer-quality) gate runs on request.
* **Offline Indexing / Online Serving Split:** Document parsing and embedding happen once, offline (`build_index.py`), ideally with GPU access. The deployed container only ever *loads* the resulting Chroma index — it never re-embeds documents at startup, keeping cold boot fast on CPU-only infrastructure.

## 🛠 Tech Stack

* **Orchestration:** LangChain, FastAPI
* **LLM & Compute:** Groq (`openai/gpt-oss-20b` answers, `qwen/qwen3.8-27b` judges in evaluation only)
* **Vector Database:** ChromaDB (local persistent)
* **Evaluation & CI:** Ragas (LLM-as-a-Judge), Pytest, GitHub Actions
* **Monitoring:** Langfuse
* **Containerization:** Docker (single-container split-brain deployment)

## 📈 Evaluation

### Retrieval

Measured on 40 questions, each labelled with the file, page and exact quotes that answer it ([`evaluation/questions.json`](evaluation/questions.json)). Recall@5 is the share of questions whose answer is in the top 5 chunks (also called hit rate); a chunk must contain the whole labelled quote. MRR@5 is the average of 1/rank of that chunk, or 0 if it is not in the top 5. Three questions need two or three passages; they count from the rank where the last one is found.

| Method (1200-character chunks) | Recall@5 | MRR@5 |
| :--- | :--- | :--- |
| Embeddings only | 0.850 | 0.590 |
| BM25 only | 0.850 | 0.588 |
| Hybrid | 0.875 | 0.630 |
| **Hybrid + reranker (used)** | **0.925** | **0.775** |

| Chunk size (hybrid + reranker) | Recall@5 | MRR@5 | Median tokens in top 5 |
| :--- | :--- | :--- | :--- |
| 400 characters | 0.875 | 0.659 | 408 |
| **1200 characters (used)** | **0.925** | **0.775** | 1,314 |
| 400 and 1200 characters | 0.900 | 0.722 | 881 |
| 400 tokens | 0.900 | 0.668 | 1,788 |
| 1200 tokens | 0.875 | 0.677 | 4,241 |
| 400 and 1200 tokens | 0.900 | 0.700 | 3,004 |

* An earlier README said the chunks were 400 and 1200 **tokens**; they were always **characters**. Real 1200-token chunks don't suit this embedding model: 175 of 201 exceed its 512-token limit and would be cut off.
* Searching both chunk sizes together did no better than 1200 characters alone, so the app now uses one index instead of two. The app's own retriever is tested in CI and scores the same as this table.
* With 40 questions, one question is worth 0.025, so small gaps are noise. The reranker's MRR@5 gain over plain hybrid is clearer (+0.14, 95% interval 0.03 to 0.27). The setup was chosen on these same questions, so expect slightly lower results on new ones.

Reproduce with `python -m evaluation.compare_retrieval --out results.json` (no API key needed).

### Answer quality

Two question sets are used on purpose:

* **Full benchmark, 40 questions:** run by hand for the numbers worth reporting. Groq's free daily limit spreads it over two days, and the judge's requests are spaced out to stay under its limits per minute: `python -m evaluation.run_ragas --out my_run.json`.
* **CI gate, 20 of those 40:** `test_rag.py`, kept small so CI stays fast. It fails if faithfulness or answer relevancy is below 0.85, or if more than 5% of the scores for either metric are missing.

Faithfulness and answer relevancy never look at the reference answer, so a confident answer from the wrong passage can still score well. Two more checks are reported but do not fail the gate yet: whether the judge finds that the answer agrees with the reference (correctness), and whether the answer cites a labelled page.

| Run | Faithfulness | Answer relevancy | Agrees with the reference | Failed judge scores |
| :--- | :--- | :--- | :--- | :--- |
| Original, 40 questions (`rag_core_dual.ipynb`) | 0.9412 | 0.9135 | not measured | 2 of 80 |
| Current system, 40 questions, 24–25 December 2026 | 0.934 | 0.937 | 37 of 40 (0.925) | 0 of 117 |

* **The three wrong answers:** for Q27 and Q28 the search missed the evidence. The app refused Q27 (scored 0) and answered Q28 from the wrong section. For Q37 it had the evidence but left out the main reason.
* The refused Q27 counts as 0 in all three columns without asking the judge, so 117 scores were judged, not 120.
* 36 of 40 answers cite a labelled page. Q22 is one of the four that don't, but it is right: page 1 also has the answer, and only page 3 is labelled.
* **The judge is not perfectly steady.** Four answers were judged again for faithfulness and one moved from 1.00 to 0.75, so small differences mean little. The table keeps the first scores; the repeats were a separate check and are not saved. Every answer and first score is in [`evaluation/results/full.json`](evaluation/results/full.json).

The original run used `llama-3.1-8b-instant` both to answer and to judge itself. Groq shut that model down in August 2026, and the questions, retrieval and judge have changed since, so the two rows are not directly comparable. Both failed scores were for faithfulness, so 0.9412 is the average of 38 questions, not 40. Failed scores are now retried once and reported.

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

**3. Build the vector index (offline, one-time):**
```bash
python build_index.py
```
This parses `data/*.pdf`, splits it into 1200-character chunks and saves the index to `chroma_db_large/`. Run this locally or on a GPU-equipped machine — embedding is the slow part, so this is intentionally kept separate from serving.

**4. Run the backend API:**
```bash
uvicorn main:app --reload
```

**5. Run the Streamlit frontend:**
```bash
streamlit run frontend.py
```

**6. Run the tests:**
```bash
pip install -r requirements-dev.txt
pytest                      # unit and retrieval tests, no API calls
pytest test_rag.py -v -s    # 20-question Ragas gate, about 100 Groq calls
```

## 🐳 Containerized Deployment

The app runs in a single container.

**1. Build the index offline first** (see step 3 above) — the container never builds the index itself, only loads it.

**2. Build and run the image:**
```bash
docker build -t rag-engine .
docker run --rm -p 7860:7860 -e PORT=7860 --env-file .env rag-engine
```
This runs FastAPI internally on port 8000 and exposes the Streamlit UI on port 7860 (`http://localhost:7860`), orchestrated by `start.sh`, which waits for the backend's `/health` check before starting the frontend.

**3. Deploying to a cloud platform:**
Ship `chroma_db_large/` alongside the code (already committed in this repo for the current 5-paper corpus — for a larger corpus, prefer Git LFS or a mounted volume instead of committing binary DB files directly). Set `GROQ_API_KEY`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and `LANGFUSE_HOST` as platform secrets — never commit a real `.env`.

### Architecture note: offline indexing vs. online serving

Indexing (parsing + embedding PDFs) is intentionally separated from serving (answering queries). The deployed container only ever *loads* a pre-built Chroma index — it never re-embeds documents at startup. This keeps CPU-only containers fast to boot and avoids re-running an expensive, GPU-friendly job on hardware that doesn't have a GPU.