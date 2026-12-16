"""The document library behind the chatbot's RAG (retrieval-augmented generation).

Adding a document:
    PDF or text file -> text per page -> chunks (text splitter)
    -> Gemini embeddings -> SQLite (text + vectors) -> FAISS index on disk

Answering a question (the search_documents tool in mcp_server.py):
    question -> Gemini embedding -> FAISS finds the most similar chunks
    -> the chunks go back to the model, which answers from them

Every vector is normalised to length 1, so the inner product FAISS computes
is exactly the cosine similarity between the question and a chunk.

Files, in the rag_store folder next to this one:
    library.db    Documents and chunks, with each chunk's embedding. This is
                  the real data: the index can always be rebuilt from it.
    index.faiss   The FAISS index used for search, rebuilt after every change.

The library is shared: every chat searches the same documents.
"""

from __future__ import annotations

import hashlib
import io
import os
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import faiss
import numpy as np
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_google_genai._common import GoogleGenerativeAIError
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

HERE = Path(__file__).parent
ROOT = HERE.parent  # The project folder, where .env lives
load_dotenv(ROOT / ".env")
# Set RAG_STORE_DIR to keep the library somewhere else (tests use this)
STORE_DIR = Path(os.getenv("RAG_STORE_DIR") or ROOT / "rag_store")
DB_PATH = STORE_DIR / "library.db"
INDEX_PATH = STORE_DIR / "index.faiss"

# ---------- Settings ----------

EMBEDDING_MODEL = "gemini-embedding-001"
DIMENSIONS = 768  # Gemini can return 3072, 1536 or 768; 768 is plenty and 4x smaller
CHUNK_SIZE = 1000  # Characters per chunk (about 250 tokens)
CHUNK_OVERLAP = 150  # Characters shared by neighbouring chunks, so no sentence is lost
EMBED_BATCH = 50  # Chunks per embedding request

# The FAISS index type, as a faiss.index_factory string. "Flat" compares the
# question with every chunk: exact, and fast enough for tens of thousands of
# chunks. rag_benchmark.py compares it with IVF, HNSW, PQ and their mixtures;
# put the winner here, for example "HNSW32" or "IVF256,Flat".
INDEX_TYPE = "Flat"
# Search settings for that index type, for example "efSearch=64" (HNSW) or
# "nprobe=16" (IVF). Leave empty for Flat.
SEARCH_PARAMS = ""

SUPPORTED_TYPES = ("pdf", "txt", "md")


@dataclass
class Document:
    id: int
    name: str
    pages: int
    chunks: int
    added_at: str


@dataclass
class Hit:
    score: float  # Cosine similarity, from -1 to 1 (higher is more similar)
    document: str
    page: int | None
    text: str


@dataclass
class SearchResult:
    hits: list[Hit]
    total_chunks: int
    embed_ms: float  # Time to embed the question with Gemini (a network call)
    search_ms: float  # Time FAISS took to search (on this computer's CPU)


class DuplicateDocumentError(ValueError):
    """The same file (same bytes) is already in the library."""


# ---------- Database ----------


@contextmanager
def _db() -> Iterator[sqlite3.Connection]:
    STORE_DIR.mkdir(exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    try:
        with conn:  # Commits on success, rolls back on error
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    sha256 TEXT NOT NULL UNIQUE,
                    pages INTEGER NOT NULL,
                    chunks INTEGER NOT NULL,
                    added_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY,
                    document_id INTEGER NOT NULL REFERENCES documents(id),
                    page INTEGER,
                    text TEXT NOT NULL,
                    embedding BLOB NOT NULL
                );
                CREATE INDEX IF NOT EXISTS chunks_by_document ON chunks(document_id);
                """
            )
            yield conn
    finally:
        conn.close()


def list_documents() -> list[Document]:
    with _db() as conn:
        rows = conn.execute(
            "SELECT id, name, pages, chunks, added_at FROM documents ORDER BY id DESC"
        ).fetchall()
    return [Document(*row) for row in rows]


def count_chunks() -> int:
    with _db() as conn:
        return conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]


def load_vectors() -> tuple[np.ndarray, np.ndarray]:
    """Every chunk's ID and embedding, for building indexes and benchmarks."""
    with _db() as conn:
        rows = conn.execute("SELECT id, embedding FROM chunks ORDER BY id").fetchall()
    ids = np.array([row[0] for row in rows], dtype="int64")
    vectors = np.frombuffer(b"".join(row[1] for row in rows), dtype="float32")
    return ids, vectors.reshape(len(rows), DIMENSIONS)


def delete_document(document_id: int) -> None:
    with _db() as conn:
        conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
        conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
    rebuild_index()


# ---------- Reading and splitting files ----------


def read_pages(name: str, data: bytes) -> list[tuple[int | None, str]]:
    """The text of a file, as (page number, text) pairs."""
    kind = Path(name).suffix.lower().lstrip(".")
    if kind == "pdf":
        reader = PdfReader(io.BytesIO(data))
        return [(i, page.extract_text() or "") for i, page in enumerate(reader.pages, 1)]
    if kind in ("txt", "md"):
        return [(None, data.decode("utf-8", errors="replace"))]
    raise ValueError(f"{name}: unsupported file type. Use {', '.join(SUPPORTED_TYPES)}.")


_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
)


def split_pages(pages: list[tuple[int | None, str]]) -> list[tuple[int | None, str]]:
    """Split each page into chunks, keeping each chunk's page number."""
    return [
        (page, chunk)
        for page, text in pages
        for chunk in _splitter.split_text(text)
        if chunk.strip()
    ]


# ---------- Embeddings ----------

_embedder: GoogleGenerativeAIEmbeddings | None = None
if os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"):
    _embedder = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL, output_dimensionality=DIMENSIONS
    )


def _normalise(vectors: list[list[float]]) -> np.ndarray:
    array = np.ascontiguousarray(vectors, dtype="float32")
    faiss.normalize_L2(array)  # Length 1, so inner product = cosine similarity
    return array


class DailyQuotaError(RuntimeError):
    """Gemini's free tier allows 1,000 embeddings a day; each chunk counts as one."""


def _with_retries(call: Callable[[], list]) -> list:
    """Retry when Gemini says the per-minute rate limit was hit or it is busy.

    The free tier's daily limit is not retried: it only resets the next day.
    """
    for attempt in range(6):
        try:
            return call()
        except GoogleGenerativeAIError as exc:
            if "PerDay" in str(exc):
                raise DailyQuotaError(
                    "Gemini's free tier embeds at most 1,000 chunks a day (one per "
                    "chunk, however they are batched), and today's are used up. "
                    "Try again tomorrow, or enable billing for the API key."
                ) from exc
            busy = any(code in str(exc) for code in ("429", "RESOURCE_EXHAUSTED", "503", "500"))
            if not busy or attempt == 5:
                raise
            time.sleep(min(60, 5 * 2**attempt))  # 5, 10, 20, 40, 60 seconds
    raise AssertionError("unreachable")


def _require_embedder() -> GoogleGenerativeAIEmbeddings:
    if _embedder is None:
        raise RuntimeError("GOOGLE_API_KEY is not set, so documents can't be embedded.")
    return _embedder


def embed_chunks(
    texts: list[str], progress: Callable[[int, int], None] | None = None
) -> np.ndarray:
    embedder = _require_embedder()
    vectors: list[list[float]] = []
    for start in range(0, len(texts), EMBED_BATCH):
        batch = texts[start : start + EMBED_BATCH]
        vectors += _with_retries(lambda: embedder.embed_documents(batch))
        if progress:
            progress(len(vectors), len(texts))
    return _normalise(vectors)


def embed_question(question: str) -> np.ndarray:
    embedder = _require_embedder()
    return _normalise([_with_retries(lambda: embedder.embed_query(question))])


# ---------- Adding documents ----------


def add_document(
    name: str, data: bytes, progress: Callable[[int, int], None] | None = None
) -> Document:
    """Read, split, embed and store a file, then rebuild the index.

    ``progress(done, total)`` is called after each batch of chunks is embedded.
    """
    sha256 = hashlib.sha256(data).hexdigest()
    with _db() as conn:
        if row := conn.execute(
            "SELECT name FROM documents WHERE sha256 = ?", (sha256,)
        ).fetchone():
            raise DuplicateDocumentError(f"{name} is already in the library as {row[0]}.")

    pages = read_pages(name, data)
    chunks = split_pages(pages)
    if not chunks:
        raise ValueError(
            f"No text found in {name}. Scanned PDFs (photos of pages) aren't "
            "supported: they need OCR first."
        )
    vectors = embed_chunks([text for _, text in chunks], progress)

    added_at = datetime.now().isoformat(timespec="seconds")
    page_count = len(pages) if Path(name).suffix.lower() == ".pdf" else 0
    with _db() as conn:
        cursor = conn.execute(
            "INSERT INTO documents (name, sha256, pages, chunks, added_at) VALUES (?, ?, ?, ?, ?)",
            (name, sha256, page_count, len(chunks), added_at),
        )
        document_id = cursor.lastrowid
        conn.executemany(
            "INSERT INTO chunks (document_id, page, text, embedding) VALUES (?, ?, ?, ?)",
            [
                (document_id, page, text, vector.tobytes())
                for (page, text), vector in zip(chunks, vectors)
            ],
        )
    rebuild_index()
    return Document(document_id, name, page_count, len(chunks), added_at)


# ---------- The FAISS index ----------


def build_index(
    ids: np.ndarray,
    vectors: np.ndarray,
    index_type: str | None = None,
    search_params: str | None = None,
) -> faiss.Index:
    """A FAISS index of the vectors, searchable by inner product.

    Uses INDEX_TYPE and SEARCH_PARAMS unless others are given. Index types
    such as IVF and PQ learn from the data first ("training") and need enough
    vectors for it, roughly 40 per IVF cluster and 256+ for PQ. With too few,
    this falls back to Flat, which needs no training.
    """
    if index_type is None:
        index_type, search_params = INDEX_TYPE, SEARCH_PARAMS
    dimensions = vectors.shape[1] if len(vectors) else DIMENSIONS
    index = faiss.index_factory(dimensions, index_type, faiss.METRIC_INNER_PRODUCT)
    if not index.is_trained:
        try:
            index.train(vectors)
        except RuntimeError:  # Not enough vectors to train on
            index = faiss.index_factory(dimensions, "Flat", faiss.METRIC_INNER_PRODUCT)
            search_params = None
    if search_params:
        faiss.ParameterSpace().set_index_parameters(index, search_params)
    index = faiss.IndexIDMap2(index)  # Search returns chunk IDs from the database
    if len(vectors):
        index.add_with_ids(vectors, ids)
    return index


def rebuild_index() -> None:
    """Rebuild index.faiss from the database.

    Written to a temporary file first and then swapped in, so the MCP server
    never reads a half-written index.
    """
    ids, vectors = load_vectors()
    index = build_index(ids, vectors)
    STORE_DIR.mkdir(exist_ok=True)
    temporary = INDEX_PATH.with_suffix(".tmp")
    faiss.write_index(index, str(temporary))
    for attempt in range(10):
        try:
            os.replace(temporary, INDEX_PATH)
            return
        except PermissionError:  # Windows: the server is reading it right now
            time.sleep(0.1 * (attempt + 1))
    os.replace(temporary, INDEX_PATH)


_loaded: dict[str, object] = {"stamp": None, "index": None}
_load_lock = threading.Lock()


def _current_index() -> faiss.Index | None:
    """The index on disk, reloaded only when another process changed it."""
    with _load_lock:
        if not INDEX_PATH.exists():
            if count_chunks() == 0:
                return None
            rebuild_index()
        stat = INDEX_PATH.stat()
        stamp = (stat.st_mtime_ns, stat.st_size)
        if _loaded["stamp"] != stamp:
            _loaded["index"] = faiss.read_index(str(INDEX_PATH))
            _loaded["stamp"] = stamp
        return _loaded["index"]  # type: ignore[return-value]


def search(question: str, k: int = 5) -> SearchResult:
    """The k chunks most similar to the question, most similar first."""
    index = _current_index()
    if index is None or index.ntotal == 0:
        return SearchResult([], 0, 0.0, 0.0)

    started = time.perf_counter()
    query = embed_question(question)
    embedded = time.perf_counter()
    scores, ids = index.search(query, min(k, index.ntotal))
    searched = time.perf_counter()

    found = [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]
    with _db() as conn:
        rows = {
            row[0]: row[1:]
            for row in conn.execute(
                "SELECT chunks.id, documents.name, chunks.page, chunks.text "
                "FROM chunks JOIN documents ON documents.id = chunks.document_id "
                f"WHERE chunks.id IN ({','.join('?' * len(found))})",
                [i for i, _ in found],
            )
        } if found else {}
    hits = [Hit(score, *rows[i]) for i, score in found if i in rows]
    return SearchResult(
        hits,
        total_chunks=index.ntotal,
        embed_ms=(embedded - started) * 1000,
        search_ms=(searched - embedded) * 1000,
    )
