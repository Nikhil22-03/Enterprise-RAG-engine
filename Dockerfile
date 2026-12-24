# One container, one process: FastAPI serves both the API and the page.
# Build the index first (build_index.py); the container only loads it.

FROM python:3.10-slim

# uid 1000 is what Hugging Face Spaces runs as.
RUN useradd --create-home --uid 1000 app
WORKDIR /app
RUN chown app /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

USER app

# Download the two small models now, so the container starts without a network download.
COPY retrieval.py device_utils.py ./
RUN python -c "from huggingface_hub import snapshot_download as get; import retrieval as r; \
[get(name, allow_patterns=['*.json', '*.txt', 'model.safetensors']) for name in (r.EMBEDDING_MODEL, r.RERANKER_MODEL)]"
ENV HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

COPY . .

EXPOSE 7860
CMD ["sh", "start.sh"]
