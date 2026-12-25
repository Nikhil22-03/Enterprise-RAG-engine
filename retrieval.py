"""Hybrid search (BM25 + embeddings) over one index, then a cross-encoder reranker.

The chunk size, tokeniser and reranker were chosen by measurement; see
evaluation/compare_retrieval.py and the README.
"""

import logging
import re
from pathlib import Path

from langchain_chroma import Chroma
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_classic.retrievers.ensemble import EnsembleRetriever
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from device_utils import get_embedding_batch_size, get_embedding_device

logger = logging.getLogger("rag_engine")

INDEX_PATH = "chroma_db_large"
EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# In characters. The embedding model reads at most 512 tokens, and 1200
# characters of these papers is about 270 tokens.
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 300
CHUNK_SEPARATORS = ["\n\n", "\n", ".", " ", ""]

CANDIDATES = 20  # from each of BM25 and embedding search
TOP_K = 5  # sent to the answering model


def split_words(text: str) -> list[str]:
    """BM25 tokens without case or punctuation, so "Transformers?" matches "transformers"."""
    return re.findall(r"\w+", text.lower())


def load_embedding_function() -> HuggingFaceEmbeddings:
    device = get_embedding_device()
    batch_size = get_embedding_batch_size(device if isinstance(device, str) else "gpu")
    logger.info(f"Embedding device: {device}")
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True, "batch_size": batch_size},
    )


def load_prebuilt_retriever(embedding_function, index_path: str = INDEX_PATH) -> ContextualCompressionRetriever:
    """Load the index that build_index.py made offline. Never embeds documents."""
    if not (Path(index_path) / "chroma.sqlite3").exists():
        raise RuntimeError(f"Missing index at '{index_path}'. Run `python build_index.py` first.")

    store = Chroma(persist_directory=str(index_path), embedding_function=embedding_function)
    stored = store.get()
    documents = [Document(page_content=t, metadata=m) for t, m in zip(stored["documents"], stored["metadatas"])]

    bm25 = BM25Retriever.from_documents(documents, preprocess_func=split_words, k=CANDIDATES)
    dense = store.as_retriever(search_kwargs={"k": CANDIDATES})
    reranker = CrossEncoderReranker(model=HuggingFaceCrossEncoder(model_name=RERANKER_MODEL), top_n=TOP_K)
    return ContextualCompressionRetriever(
        base_compressor=reranker, base_retriever=EnsembleRetriever(retrievers=[bm25, dense])
    )
