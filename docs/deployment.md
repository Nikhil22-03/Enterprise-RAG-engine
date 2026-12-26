# Running it in Docker, and what a real deployment needs

The app runs in one container. It is not online at the moment. [Back to the README](../README.md).

**1. Build and run the image.** First copy `.env.example` to `.env` and put your Groq key in it. The search index is already in the repo; the container only loads it.
```bash
docker build -t rag-engine .
docker run --rm -p 7860:7860 --env-file .env rag-engine
```
Open `http://localhost:7860`. To use another local port, change the first number in `-p`.

**2. Before putting it online**, set these as platform secrets. Never commit a real `.env`.

| Setting | Why |
| :--- | :--- |
| `GROQ_API_KEY` | Needed to answer. |
| `DATABASE_URL` | A PostgreSQL URL. Without it, chats and limits are lost when the container is replaced. |
| `IP_HASH_KEY` | Any long random text. Without it, the network limit resets at every restart. |
| `TRUSTED_PROXY_HOPS` | How many proxies sit in front of the app: usually 1 on a hosting platform. If it stays 0 behind a proxy, all visitors share one network limit and 40 questions block everyone. If it is too high, or if visitors can reach the app without going through the proxy, they can fake their address. |
| `LANGFUSE_*` | Optional. |

Run only one copy of the container: the limits are checked inside one process.

If you used an earlier version, delete your old local `chat_memory.db`: it holds chats that the new "Delete chat" button does not reach.

## Changing the documents

Put the PDFs directly in `data/`, not in subfolders, then rebuild the index:
```bash
python build_index.py --force
```
If you use Docker, build the image again and start a new container, because the PDFs and the index are copied into it.

This splits each PDF into 1200-character chunks and saves the index to `chroma_db_large/`. It is a separate step because embedding is the slow part. A GPU helps: CUDA and AMD (through DirectML on Windows) are found automatically, but `requirements.txt` installs CPU-only PyTorch, so install a CUDA build or `torch-directml` yourself.

Only index documents you trust: hidden text in a document can influence an answer ([measured here](evaluation.md#prompt-injection)). The benchmark questions are about the five papers, so new documents need new questions. Visitors can open every PDF in `data/`, because each source links to its page.

## Limits and failures

* **Question limits:** 500 characters per question; 3 a minute and 15 a day per session; 40 a day per network; 80 a day in total; 8 answered at the same time. A visitor who clears the cookie gets a new session, but not a new network limit. The counts are in the database, so they survive a restart; the network count also needs `IP_HASH_KEY`.
* **Groq failures:** a model call is given up after about 20 seconds without a response. Connection and server errors get one quick retry; then, or straight away for a timeout, a rate limit or any other failure, the fallback model answers. If that fails too, the visitor sees a "busy" message, or a general error if the fallback rejects the request.
* **Chats:** they expire 30 days after the last accepted question and are removed the next time the app starts or someone asks something. "Delete chat" removes one at once.
* **Monitoring:** logs get the route, status, duration, model and error types. Langfuse, which is optional, also gets token counts and the time of each step. Neither gets questions, answers or addresses; tests check this.
