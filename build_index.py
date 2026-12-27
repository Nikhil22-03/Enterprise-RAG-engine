"""Build the search index offline. The app only loads it, and never embeds documents.

    python build_index.py            # build if missing
    python build_index.py --force    # rebuild and replace

Reads data/*.pdf, splits them into 1200-character chunks and saves the embedded
chunks to chroma_db_large/. Embedding is the slow part, so use a GPU if you can.
"""

import argparse
import logging
import os
import shutil
import time

import chromadb
from langchain_chroma import Chroma
from langchain_community.document_loaders import DirectoryLoader, PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from retrieval import (
    CHUNK_OVERLAP, CHUNK_SEPARATORS, CHUNK_SIZE, EMBEDDING_MODEL, INDEX_PATH, load_embedding_function,
)

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("build_index")

DATA_DIR = "data/"


def load_and_split_docs():
    if not os.path.exists(DATA_DIR) or not os.listdir(DATA_DIR):
        raise FileNotFoundError(
            f"'{DATA_DIR}' is missing or empty. Add your source PDFs there before indexing."
        )

    logger.info("Loading PDFs with PyMuPDF...")
    loader = DirectoryLoader(DATA_DIR, glob="*.pdf", loader_cls=PyMuPDFLoader)  # no subfolders: sources are cited by file name
    docs = loader.load()
    if not docs:
        raise ValueError(f"No PDF pages parsed from '{DATA_DIR}'. Check the files there.")
    logger.info(f"Parsed {len(docs)} pages from {DATA_DIR}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, add_start_index=True, separators=CHUNK_SEPARATORS
    )
    chunks = splitter.split_documents(docs)
    logger.info(f"Split into {len(chunks)} chunks of up to {CHUNK_SIZE} characters")
    return chunks


def build_store(chunks, persist_dir, embedding_function, force: bool):
    if not force and os.path.exists(persist_dir) and os.listdir(persist_dir):
        logger.info(f"Store already exists at {persist_dir}, skipping (use --force to rebuild).")
        return

    logger.info(f"Embedding {len(chunks)} chunks into {persist_dir}...")
    t0 = time.time()
    # Built next to the old index and swapped in at the end, so a failed build loses nothing.
    new_dir = f"{persist_dir}.new"
    shutil.rmtree(new_dir, ignore_errors=True)
    client = chromadb.PersistentClient(path=new_dir)
    Chroma.from_documents(
        documents=chunks, embedding=embedding_function, client=client,
        collection_metadata={"embedding_model": EMBEDDING_MODEL},
    )
    client.close()  # Windows cannot move files that are still open
    old_dir = f"{persist_dir}.old"
    if os.path.exists(persist_dir):  # if not, a swap was interrupted and .old is the only good index
        shutil.rmtree(old_dir, ignore_errors=True)
        os.replace(persist_dir, old_dir)
    try:
        os.replace(new_dir, persist_dir)
    except OSError:
        if os.path.exists(old_dir):
            os.replace(old_dir, persist_dir)
        raise
    shutil.rmtree(old_dir, ignore_errors=True)
    logger.info(f"Done in {time.time() - t0:.1f}s -> {persist_dir}")


def main():
    parser = argparse.ArgumentParser(description="Build the search index.")
    parser.add_argument("--force", action="store_true", help="Rebuild the index and replace the existing one.")
    args = parser.parse_args()

    build_store(load_and_split_docs(), INDEX_PATH, load_embedding_function(), args.force)


if __name__ == "__main__":
    main()