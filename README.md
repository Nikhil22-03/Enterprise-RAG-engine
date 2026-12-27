# ML Infrastructure RAG Engine

[![Tests](https://github.com/Nikhil22-03/Enterprise-RAG-engine/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Nikhil22-03/Enterprise-RAG-engine/actions/workflows/tests.yml) ![Python 3.10](https://img.shields.io/badge/Python-3.10-blue) ![Docker](https://img.shields.io/badge/Docker-one_container-2496ED)

Ask questions about five deep learning papers and get answers with links to the pages they came from. If it can't find the answer in them, it is built to say so instead of guessing.

![A question, a follow-up and a question the papers can't answer](docs/demo.gif)

*The real app at normal speed, in its Docker container with 2 CPUs. Each source opens the paper at that page. The papers are Attention Is All You Need, Llama 3, LoRA, FlashAttention-2 and PyTorch 2.*

## Results

| | Result |
| :--- | :--- |
| Labelled passage in the top 5 | **38 of 40** questions (embeddings alone: 31 of 40) |
| Answers that agree with the reference | **38 of 40** questions |
| Faithfulness / answer relevancy (Ragas, judged by a different model) | **0.934 / 0.935** |
| Search time on 2 CPUs | **3.0 s** typical, 3.8 s at the 95th percentile |
| Memory | **under 0.5 GB** in the container |
| Automatic tests | **215** pass on every push, with chat storage tested on both SQLite and PostgreSQL |

The search settings were chosen on these same questions, so expect slightly lower scores on new ones. How each number was measured, and what went wrong: [docs/evaluation.md](docs/evaluation.md).

## How it works

```mermaid
flowchart TD
    Q["Question"] --> R["Rewrite follow-ups as full questions"]
    R --> B["BM25 keywords"]
    R --> E["bge-small embeddings"]
    B --> F["Merge rankings"]
    E --> F
    F --> C["Cross-encoder reranks the best 15"]
    C --> M["Groq model answers from the top 5"]
    M --> V["Answer found, with valid source numbers?"]
    V -->|yes| A["Answer with page links"]
    V -->|no| N["Says it cannot answer"]
```

One FastAPI process serves the page, the API and the search, in one Docker container. Chats are stored in PostgreSQL, or in a SQLite file on a laptop.

## Decisions worth explaining

* **Keywords and embeddings, then a reranker.** Embeddings alone found the labelled passage for 31 of 40 questions, both together for 35, and with the reranker for 38.
* **The code checks the citations.** The model returns the numbers of the sources it used. Code drops invalid numbers and refuses to answer if none are left. Page names come from the search results, not from the model, so every citation is a real page. It does not prove that the page supports the answer.
* **A smaller embedding model.** `bge-small` with 15 passages reranked scores about the same as `bge-large` with up to 40 (0.950 against 0.925 recall@5), and searches in less than half the time on the same laptop.
* **A different model does the judging.** The first version of this project let the answering model grade itself. Now `gpt-oss-20b` answers and `qwen3.8-27b` judges.
* **It is built to fail politely.** Timeouts, one quick retry, a fallback model, question limits and a "busy" message. Visitors never see internal errors.
* **Private sessions and logs.** Each browser gets a random session, and only its hash is stored. Logs never contain questions, answers or addresses, and tests check that. Questions do go to Groq to be answered, and chats are kept for 30 days.

## Run it

You need Python 3.10, the version it is tested on, and a free [Groq API key](https://console.groq.com/keys). The papers and the search index are already in the repo.

**Windows (PowerShell):**
```powershell
git clone https://github.com/Nikhil22-03/Enterprise-RAG-engine.git
cd Enterprise-RAG-engine
py -3.10 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env             # then put your key in .env
.venv\Scripts\python -m uvicorn main:app --ws none
```

**Linux or macOS:**
```bash
git clone https://github.com/Nikhil22-03/Enterprise-RAG-engine.git
cd Enterprise-RAG-engine
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env               # then put your key in .env
uvicorn main:app --ws none
```

Open `http://localhost:8000`. The first start downloads two small models. It is tested on Windows and on Linux with Intel or AMD processors. It should install on Apple Silicon, but I haven't run it there; Intel Macs need Docker. If your browser drops the session cookie over plain HTTP, set `COOKIE_SECURE=false` in `.env`.

For Docker, other documents and deployment settings, see [docs/deployment.md](docs/deployment.md).

**Tests** (on Windows, put `.venv\Scripts\python -m` before each command):
```bash
pip install -r requirements-dev.txt
pytest                             # no API key needed
pytest test_rag.py -v -s           # the 20-question Ragas check, about 100 Groq calls
```
Set `TEST_DATABASE_URL` to a PostgreSQL URL to test the storage on PostgreSQL too. One test needs Node.js and is skipped without it.

## Known limits

* **It is not online and has no real users.** It was measured on a laptop, one question at a time, not with many visitors at once.
* **It checks that a cited page was found, not that the page supports every sentence.** An answer can still come from the wrong passage, and in the 40-question test one answer cited two related pages instead of the page its main sentence came from.
* **Hidden text in a document can influence an answer:** 2 of 17 test attacks worked on the main model and 5 of 17 on the fallback. Visitors cannot add documents, so only index ones you trust.
* **Groq's free plan allows about 50 to 80 questions a day.**

## Where things are

| | |
| :--- | :--- |
| `main.py`, `request_safety.py` | The API, limits, private logs and errors |
| `retrieval.py`, `answering.py` | Search, and answers with checked citations |
| `storage.py` | Sessions, chats and question counts |
| `page.html`, `static/` | The page |
| `data/`, `chroma_db_large/` | The five papers and the search index built from them |
| `build_index.py` | Turns the PDFs into the search index |
| `evaluation/`, `test_rag.py` | The 40 labelled questions, the measuring code and saved results |
| `tests/` | Unit and search tests |
| `rag_core_dual.ipynb` | The first version of the project |

## Licence

My work in this repo is under the [MIT licence](LICENSE). It does not cover the five papers in `data/`, or text copied from them, such as in the search index, the evaluation files and the notebook's saved output. Those stay under their owners' terms. The libraries and the two downloaded models also keep their own licences; PyMuPDF, which reads the PDFs, is AGPL 3.0 or commercial.
