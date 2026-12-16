"""The chatbot's memory, kept in Postgres.

Short-term memory (one chat) is LangGraph's *checkpointer*: every message of a
conversation, saved under its thread ID. It is what lets a chat continue.

Long-term memory (all chats) is LangGraph's *store*: small pieces of text saved
under the user's ID, so every chat can read them. There are three kinds:

    semantic     facts about the user         "Lives in Pune, is learning RAG"
    procedural   how the assistant should act "Give short answers with code"
    episodic     what happened in past chats  "Compared FAISS indexes, chose Flat"

Each memory is also embedded with Gemini into a pgvector column, so once there
are too many to show the model at once, the ones closest to the question are
picked by meaning.

Past chats can also be searched by meaning, question by question (the "chat
log"): when the user leaves a chat, each of its question-and-answer pairs is
embedded and saved. Together with the memories, that is what search() looks
through, and what the model's search_memory tool uses.

Start the database with:  docker compose up -d postgres
"""

from __future__ import annotations

import atexit
import logging
import os
import re
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal, get_args

from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.store.base import Item, PutOp, SearchOp
from langgraph.store.postgres import PostgresStore
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool, PoolTimeout

import rag_store

load_dotenv()
log = logging.getLogger(__name__)

# The default matches docker-compose.yml, for running the app outside Docker.
# Port 5442, so it can't clash with another Postgres on 5432 or 5433.
DATABASE_URL = os.getenv("DATABASE_URL") or "postgresql://chatbot:chatbot@127.0.0.1:5442/chatbot"

# The app has no login, so everyone who opens it is the same user. With a
# login, pass each user's own ID to the graph instead (see user_id below).
DEFAULT_USER = os.getenv("CHATBOT_USER") or "me"

Kind = Literal["semantic", "procedural", "episodic"]
KINDS: tuple[Kind, ...] = get_args(Kind)

# How many memories the model sees per question. Up to the limit, all of them
# are shown and nothing is embedded; above it, the closest in meaning win.
# Procedural rules always apply, so they are never picked by meaning.
RECALL_LIMITS: dict[Kind, int] = {"semantic": 20, "episodic": 4}
MAX_RULES = 50


class DatabaseUnavailableError(RuntimeError):
    """Postgres isn't running or can't be reached."""


@dataclass
class Memory:
    id: str
    kind: Kind
    text: str
    updated_at: datetime


# ---------- Connection ----------


def _connect() -> ConnectionPool:
    pool = ConnectionPool(
        DATABASE_URL,
        min_size=1,
        max_size=10,
        open=False,
        # Replaces connections that died, such as after a database restart
        check=ConnectionPool.check_connection,
        # Required by LangGraph's Postgres checkpointer and store
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
    )
    try:
        pool.open(wait=True, timeout=10)
    except PoolTimeout as exc:
        pool.close()
        raise DatabaseUnavailableError(
            "Can't reach the Postgres database. Start it with "
            "`docker compose up -d postgres`, then reload this page."
        ) from exc
    atexit.register(pool.close)
    return pool


class _MemoryEmbeddings(Embeddings):
    """The same Gemini embeddings as the document library, without its retries.

    A chat reply shouldn't wait a minute for a rate limit; recall() and
    remember() carry on without embeddings instead.
    """

    def __init__(self) -> None:
        # Saving a memory looks for duplicates first, then saves: the same text twice.
        # Recent texts are kept so it is embedded once. Gemini's free quota counts every text.
        self._recent: dict[str, list[float]] = {}

    def clear(self) -> None:
        self._recent.clear()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        # The store also embeds the question once for every namespace it searches
        new = [t for t in dict.fromkeys(texts) if t not in self._recent]
        if new:
            self._recent.update(zip(new, rag_store._require_embedder().embed_documents(new)))
            while len(self._recent) > 128:
                del self._recent[next(iter(self._recent))]
        return [self._recent[text] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return rag_store._require_embedder().embed_query(text)


pool = _connect()
_embeddings = _MemoryEmbeddings()

checkpointer = PostgresSaver(pool)
checkpointer.setup()  # Creates the tables on first use

store = PostgresStore(
    pool,
    index={
        "dims": rag_store.DIMENSIONS,
        "embed": _embeddings,
        "fields": ["text"],
        "distance_type": "cosine",
        # Exact search: one user has far too few memories to need HNSW
        "ann_index_config": {"kind": "flat"},
    },
)
store.setup()


# ---------- Short-term memory: conversations ----------


def list_threads() -> list[str]:
    """IDs of every saved conversation, most recently active first."""
    with pool.connection() as conn:
        # Checkpoint IDs are time-ordered, so the largest is the latest activity
        rows = conn.execute(
            "SELECT thread_id FROM checkpoints "
            "GROUP BY thread_id ORDER BY MAX(checkpoint_id) DESC"
        ).fetchall()
    return [row["thread_id"] for row in rows]


# ---------- Long-term memory ----------


def _namespace(user_id: str, kind: Kind) -> tuple[str, str, str]:
    return ("memories", user_id, kind)


def _memory(item: Item) -> Memory:
    kind: Any = item.namespace[-1]
    return Memory(item.key, kind, item.value["text"], item.updated_at)


def list_memories(user_id: str, kind: Kind, limit: int = 200) -> list[Memory]:
    """One kind of memory, most recently updated first."""
    return [_memory(i) for i in store.search(_namespace(user_id, kind), limit=limit)]


def remember(user_id: str, kind: Kind, text: str, memory_id: str | None = None) -> str:
    """Save a memory, or overwrite the one with this ID. Returns its ID."""
    memory_id = memory_id or uuid.uuid4().hex[:8]
    namespace, value = _namespace(user_id, kind), {"text": text}
    try:
        store.put(namespace, memory_id, value)
    except Exception:
        # No embedding (quota, network): still save the text. It is shown to
        # the model while there are few memories, but not found by meaning.
        log.warning("Saving a memory without its embedding", exc_info=True)
        store.put(namespace, memory_id, value, index=False)
    return memory_id


def forget(user_id: str, memory_id: str) -> bool:
    """Delete a memory of any kind. False if there is none with this ID."""
    for kind in KINDS:
        if store.get(_namespace(user_id, kind), memory_id):
            store.delete(_namespace(user_id, kind), memory_id)
            if kind == "episodic":
                _delete_turns(user_id, memory_id)  # Forgetting a chat means it can't be searched either
            return True
    return False


# ---------- Spotting duplicates ----------
# Candidates are found by meaning, but meaning alone can't decide: "likes tea" and
# "likes coffee" read alike and are different facts. So the caller (the model, in
# langgraph_backend.resolve_duplicate) makes the final call on what is found here.

# Gemini embeddings: paraphrases scored well above this, unrelated text below it
DUPLICATE_CANDIDATE = 0.78
NEAR_IDENTICAL = 0.98  # Treated as the same when no model is available to ask


@dataclass
class Match:
    memory: Memory
    score: float  # Cosine similarity; 1.0 for an identical memory
    exact: bool = False  # The same words, ignoring case and punctuation


def _words(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def similar(user_id: str, kind: Kind, text: str, limit: int = 3) -> list[Match]:
    """Saved memories of one kind that read like ``text``, closest first.

    An identical memory is found without searching. Others are found by
    meaning, which needs an embedding: if that fails, only identical ones are found.
    """
    saved = list_memories(user_id, kind)
    for memory in saved:
        if _words(memory.text) == _words(text):
            return [Match(memory, 1.0, exact=True)]
    if not saved:
        return []
    try:
        found = store.search(_namespace(user_id, kind), query=text, limit=limit)
    except Exception:
        log.warning("Can't search for similar memories", exc_info=True)
        return []
    return [Match(_memory(i), i.score, False) for i in found if i.score and i.score >= DUPLICATE_CANDIDATE]


def remove_duplicates(user_id: str) -> int:
    """Delete memories that repeat another of their kind word for word, keeping the newest."""
    removed = 0
    for kind in ("semantic", "procedural"):
        seen: set[str] = set()
        for memory in list_memories(user_id, kind, 1000):  # Newest first
            if (key := _words(memory.text)) in seen:
                store.delete(_namespace(user_id, kind), memory.id)
                removed += 1
            seen.add(key)
    return removed


def recall(user_id: str, question: str, exclude_episode: str | None = None) -> list[Memory]:
    """The memories the model should see before answering this question."""
    found = list_memories(user_id, "procedural", MAX_RULES)
    crowded: list[Kind] = []
    for kind, limit in RECALL_LIMITS.items():
        memories = list_memories(user_id, kind, limit + 1)
        if len(memories) <= limit:
            found += memories
        else:
            crowded.append(kind)
    if crowded:
        try:
            # One batch, so the question is embedded once for all kinds
            results = store.batch(
                [
                    SearchOp(_namespace(user_id, kind), query=question or None,
                             limit=RECALL_LIMITS[kind])
                    for kind in crowded
                ]
            )
            found += [_memory(item) for items in results for item in items]
        except Exception:
            log.warning("Can't search memories by meaning; using the latest", exc_info=True)
            for kind in crowded:
                found += list_memories(user_id, kind, RECALL_LIMITS[kind])
    # A chat's own summary adds nothing while that chat is open
    return [m for m in found if not (m.kind == "episodic" and m.id == exclude_episode)]


# ---------- Episodes: one summary per past chat, saved under its thread ID ----------


def _progress(user_id: str) -> tuple[str, str]:
    # Kept apart from the episode itself, so an episode the user deletes isn't
    # written again from the same messages.
    return ("summarised", user_id)


def summarised_messages(user_id: str, thread_id: str) -> int:
    """How many messages the chat had when it was last summarised (0 = never)."""
    item = store.get(_progress(user_id), thread_id)
    return item.value["messages"] if item else 0


def save_episode(user_id: str, thread_id: str, summary: str, messages: int) -> None:
    remember(user_id, "episodic", summary, thread_id)
    store.put(_progress(user_id), thread_id, {"messages": messages}, index=False)


def delete_episode(user_id: str, thread_id: str) -> None:
    """Forget everything saved about a chat: its summary and what was said in it."""
    store.delete(_namespace(user_id, "episodic"), thread_id)
    store.delete(_progress(user_id), thread_id)
    store.delete(_indexed(user_id), thread_id)
    _delete_turns(user_id, thread_id)


# ---------- Chat log: what was said in past chats, searchable by meaning ----------

TURNS_PER_BATCH = 50  # Question-and-answer pairs embedded per request
# Weaker matches are left out of search(). Cosine similarity with Gemini embeddings:
# real matches scored 0.73-0.86 and unrelated text 0.62-0.71 when measured.
MIN_SIMILARITY = 0.72
SEARCH_LIMIT = 5


def _chatlog(user_id: str) -> tuple[str, str]:
    return ("chatlog", user_id)


def _indexed(user_id: str) -> tuple[str, str]:
    return ("indexed", user_id)


def indexed_messages(user_id: str, thread_id: str) -> int:
    """Where in the chat the saved question-and-answer pairs end (0 = none yet)."""
    item = store.get(_indexed(user_id), thread_id)
    return item.value["messages"] if item else 0


def index_turns(
    user_id: str, thread_id: str, turns: list[tuple[int, str]], when: str, upto: int
) -> None:
    """Embed and save a chat's question-and-answer pairs.

    ``turns`` are (position in the chat, text). ``upto`` is where the next run
    should continue. Saved under fixed keys, so saving the same turn twice
    overwrites it. If embedding fails, nothing is saved and nothing advances.
    """
    for start in range(0, len(turns), TURNS_PER_BATCH):
        store.batch(
            [
                PutOp(
                    _chatlog(user_id),
                    f"{thread_id}:{position}",
                    {"text": text, "thread_id": thread_id, "when": when},
                )
                for position, text in turns[start : start + TURNS_PER_BATCH]
            ]
        )
    store.put(_indexed(user_id), thread_id, {"messages": upto}, index=False)


def _delete_turns(user_id: str, thread_id: str) -> None:
    """Remove a chat's saved question-and-answer pairs (not the progress record)."""
    while items := store.search(_chatlog(user_id), filter={"thread_id": thread_id}, limit=100):
        for item in items:
            store.delete(_chatlog(user_id), item.key)


@dataclass
class Found:
    kind: Literal["semantic", "episodic", "chat"]
    text: str
    score: float  # Cosine similarity, higher is closer
    when: datetime


def search(
    user_id: str,
    query: str,
    limit: int = SEARCH_LIMIT,
    exclude_thread: str | None = None,
) -> list[Found]:
    """What the assistant knows about ``query``, closest in meaning first.

    Looks through the semantic and episodic memories and what was said in past
    chats, but not in ``exclude_thread`` (the open chat, which the model sees
    anyway). Matches below MIN_SIMILARITY are dropped, so it can return nothing.
    """
    ops = [
        SearchOp(_namespace(user_id, kind), query=query, limit=limit + 1)
        for kind in ("semantic", "episodic")
    ]
    ops.append(
        SearchOp(
            _chatlog(user_id),
            query=query,
            limit=limit,
            filter={"thread_id": {"$ne": exclude_thread}} if exclude_thread else None,
        )
    )
    found: list[Found] = []
    for op, items in zip(ops, store.batch(ops)):
        for item in items:
            if item.score is None or item.score < MIN_SIMILARITY:
                continue
            if op.namespace_prefix == _chatlog(user_id):
                when = datetime.fromisoformat(item.value.get("when") or item.updated_at.isoformat())
                found.append(Found("chat", item.value["text"], item.score, when))
            elif item.key != exclude_thread:  # An episode's key is its chat's ID
                memory = _memory(item)
                found.append(Found(memory.kind, memory.text, item.score, memory.updated_at))  # type: ignore[arg-type]
    return sorted(found, key=lambda f: -f.score)[:limit]
