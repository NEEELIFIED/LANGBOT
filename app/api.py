"""HTTP API for the React interface in web/, which it also serves.

Run with:  uvicorn api:app --app-dir app --port 8000     (from the project folder,
after building the page: cd web && npm install && npm run build)

It only calls the backend (langgraph_backend.py, memory_store.py, rag_store.py);
the chatbot itself works the same as under the Streamlit page. A reply is sent
as server-sent events: tool steps as they start and finish, then the answer
token by token.

Settings (environment variables):
  APP_PASSWORD    if set, the browser asks for it (any user name). There are no
                  accounts, so set this before putting the app on a network.
  MAX_UPLOAD_MB   largest document that can be added (default 50)
"""

from __future__ import annotations

import asyncio
import base64
import importlib
import json
import logging
import os
import re
import secrets
import threading
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from types import ModuleType
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

import rag_store  # noqa: E402  (reads its settings from the environment when imported)

log = logging.getLogger(__name__)
WEB_DIR = Path(os.getenv("WEB_DIR") or ROOT / "web" / "dist")
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB") or 50) * 1024 * 1024
MAX_MESSAGE_CHARS = 8000
THREAD_ID = r"^[A-Za-z0-9_-]{1,64}$"

app = FastAPI(title="LANGBOT", docs_url=None, redoc_url=None, openapi_url=None)


# ---------- The backend ----------

_backend_lock = threading.Lock()


def backend() -> ModuleType:
    """The chatbot, loaded on first use: the page still opens if Postgres is down."""
    with _backend_lock:
        try:
            return importlib.import_module("langgraph_backend")
        except Exception as exc:
            # Matched by name: the failed import leaves no class to compare with
            if type(exc).__name__ != "DatabaseUnavailableError":
                raise
            raise HTTPException(503, str(exc)) from exc


def current_user() -> str:
    return backend().memory_store.DEFAULT_USER


def graph_config(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id, "user_id": current_user()}}


def check_thread_id(thread_id: str) -> None:
    if not re.match(THREAD_ID, thread_id):
        raise HTTPException(422, "Not a chat ID.")


# ---------- Access ----------


def password_ok(header: str, password: str) -> bool:
    scheme, _, value = header.partition(" ")
    if scheme.lower() != "basic":
        return False
    try:
        _, _, given = base64.b64decode(value).decode().partition(":")
    except (ValueError, UnicodeDecodeError):
        return False
    return secrets.compare_digest(given.encode(), password.encode())


@app.middleware("http")
async def guard(request: Request, call_next: Callable) -> Response:
    password = os.getenv("APP_PASSWORD")
    if password and request.url.path != "/api/health":
        if not password_ok(request.headers.get("authorization", ""), password):
            return Response("Password required.", 401, {"WWW-Authenticate": 'Basic realm="LANGBOT"'})
    # Stops other websites from posting to the app through the visitor's browser
    if request.method not in ("GET", "HEAD") and request.headers.get("sec-fetch-site") in (
        "cross-site",
        "same-site",
    ):
        return JSONResponse({"detail": "Cross-site requests aren't allowed."}, 403)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
        "font-src 'self' data:; frame-ancestors 'none'; base-uri 'none'"
    )
    return response


# ---------- Server-sent events ----------

Emit = Callable[[dict[str, Any]], None]


def event_stream(work: Callable[[Emit], None], release: Callable[[], None] = lambda: None) -> StreamingResponse:
    """Run ``work`` on its own thread and send what it emits to the browser.

    The work carries on if the browser goes away (a refresh, a lost
    connection), so the reply is still saved; only the Stop button ends it.
    ``release`` runs when the work has really finished.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    gone = threading.Event()

    def put(item: dict[str, Any] | None) -> None:
        if gone.is_set():
            return
        try:
            loop.call_soon_threadsafe(queue.put_nowait, item)
        except RuntimeError:  # The server is shutting down
            gone.set()

    def run() -> None:
        try:
            work(put)
            put({"type": "done"})
        except Exception as exc:  # Bad API key, quota, network, ...
            log.warning("A request failed", exc_info=True)
            put({"type": "error", "message": str(exc) or type(exc).__name__})
        finally:
            release()
            put(None)

    threading.Thread(target=run, name="stream", daemon=True).start()

    async def events() -> AsyncIterator[str]:
        try:
            while (event := await queue.get()) is not None:
                yield f"data: {json.dumps(event)}\n\n"
        finally:
            gone.set()

    return StreamingResponse(
        events(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------- About the app ----------


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/info")
def info() -> dict[str, Any]:
    bot = backend()
    return {
        "model": str(bot.llm.model).removeprefix("models/"),
        "tools": [tool.name for tool in bot.TOOLS],
        "tools_error": bot.TOOLS_ERROR,
        "index": rag_store.INDEX_TYPE,
        "embedding_model": rag_store.EMBEDDING_MODEL,
        "file_types": list(rag_store.SUPPORTED_TYPES),
        "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
    }


# ---------- Chats ----------


class Run:
    """A reply being written, so that it can be stopped."""

    def __init__(self) -> None:
        self.stop = threading.Event()  # Set by the Stop button
        self.saved = threading.Event()  # Set once what was written is in the database

_titles: dict[str, str] = {}
_busy: dict[str, threading.Lock] = {}  # One reply at a time in each chat
_runs: dict[str, Run] = {}  # The replies being written now
REPLY_WAIT_SECONDS = 60  # How long to wait for a stopped reply's model call to end


def load_messages(thread_id: str) -> list[dict[str, Any]]:
    """A chat's messages: each reply's tool calls, results and answer as one."""
    state = backend().chatbot.get_state(graph_config(thread_id))
    history: list[dict[str, Any]] = []
    summary, summarised = state.values.get("summary"), state.values.get("summarised", 0)
    for i, msg in enumerate(state.values.get("messages", [])):
        if isinstance(msg, HumanMessage):
            history.append({
                "role": "user",
                "id": msg.id or f"{thread_id}_{i}",
                "content": str(msg.text),
                "attachments": msg.additional_kwargs.get("attachments", []),
                "summary": summary if i == summarised else None,
            })
            continue
        if not isinstance(msg, (AIMessage, ToolMessage)):
            continue
        if not history or history[-1]["role"] != "assistant":
            history.append({
                "role": "assistant", "id": msg.id or f"{thread_id}_{i}",
                "content": "", "steps": [], "grounding": None,
            })
        reply = history[-1]
        if isinstance(msg, AIMessage):
            if text := str(msg.text).strip():
                reply["content"] = f"{reply['content']}\n\n{text}".strip()
            # Set by the backend's check of an answer from the user's documents
            reply["grounding"] = msg.additional_kwargs.get("grounding") or reply["grounding"]
            for call in msg.tool_calls:
                reply["steps"].append({
                    "id": call["id"], "name": call["name"], "args": call["args"],
                    "result": None, "error": False,
                })
        else:
            for step in reply["steps"]:
                if step["id"] == msg.tool_call_id:
                    step["result"] = str(msg.text)
                    step["error"] = msg.status == "error"
    return history


def title_of(thread_id: str) -> str:
    """The first question of a chat, shortened."""
    if thread_id not in _titles:
        first = next((m["content"] for m in load_messages(thread_id) if m["role"] == "user"), "")
        lines = first.strip().splitlines()
        if not lines:
            return "New chat"
        _titles[thread_id] = lines[0] if len(lines[0]) <= 60 else lines[0][:60].rstrip() + "…"
    return _titles[thread_id]


@app.get("/api/threads")
def threads() -> list[dict[str, str]]:
    return [{"id": t, "title": title_of(t)} for t in backend().retrieve_all_threads()]


@app.get("/api/threads/{thread_id}")
def thread(thread_id: str) -> dict[str, Any]:
    check_thread_id(thread_id)
    return {"id": thread_id, "messages": load_messages(thread_id)}


def stop_run(thread_id: str) -> None:
    if run := _runs.get(thread_id):
        run.stop.set()
        run.saved.wait(REPLY_WAIT_SECONDS)


@app.post("/api/threads/{thread_id}/stop", status_code=204)
def stop_reply(thread_id: str) -> None:
    check_thread_id(thread_id)
    stop_run(thread_id)


@app.delete("/api/threads/{thread_id}", status_code=204)
def remove_thread(thread_id: str) -> None:
    check_thread_id(thread_id)
    stop_run(thread_id)
    lock = _busy.setdefault(thread_id, threading.Lock())
    # Or a reply still being written would bring the chat back
    if not lock.acquire(timeout=REPLY_WAIT_SECONDS):
        raise HTTPException(409, "This chat is still answering. Try again in a moment.")
    try:
        backend().delete_thread(thread_id, current_user())
        _titles.pop(thread_id, None)
    finally:
        lock.release()


@app.post("/api/threads/{thread_id}/open", status_code=204)
def open_thread(thread_id: str) -> None:
    """The user moved to this chat: summarise and index the ones they left."""
    check_thread_id(thread_id)
    backend().learn_in_background(thread_id, current_user())


class ChatRequest(BaseModel):
    message: str | None = Field(default=None, max_length=MAX_MESSAGE_CHARS)
    attachments: list[str] = Field(default_factory=list, max_length=20)
    retry: bool = False  # Finish a reply that was stopped or failed


def run_reply(thread_id: str, payload: dict[str, Any] | None, emit: Emit, run: Run) -> None:
    """Run the graph once, emitting its tool steps and answer tokens."""
    bot, config = backend(), graph_config(thread_id)
    running: set[str] = set()
    searched_documents = written = False
    stream = bot.chatbot.stream(payload, config=config, stream_mode=["messages", "updates"])
    gap = ""  # Separates text written before and after a tool call
    answer: AIMessage | None = None  # The reply so far, in case it is stopped
    try:
        for mode, data in stream:
            if run.stop.is_set():
                # Save what the user has seen as the reply. Without this, the model
                # call that is still running would leave a half-saved step behind,
                # and the next question would drop it.
                bot.chatbot.update_state(
                    config, {"messages": [answer] if answer else []}, as_node="verify"
                )
                run.saved.set()
                return  # Closing the stream waits for the model call to end
            if mode == "messages":
                chunk, metadata = data
                if (
                    metadata.get("langgraph_node") == "chat_node"
                    and isinstance(chunk, AIMessageChunk)
                    and (text := str(chunk.text))
                ):
                    so_far = str(answer.text) if answer and answer.id == chunk.id else ""
                    answer = AIMessage(so_far + text, id=chunk.id)
                    emit({"type": "token", "text": gap + text})
                    gap, written = "", True
                continue

            for node, update in data.items():
                for msg in (update or {}).get("messages", []):
                    if node == "chat_node" and isinstance(msg, AIMessage):
                        answer = None if msg.tool_calls else msg
                        if searched_documents and not msg.tool_calls:
                            emit({"type": "checking"})  # The backend now checks the answer
                        for call in msg.tool_calls:
                            running.add(call["id"])
                            gap = "\n\n" if written else ""
                            emit({"type": "tool_start", "id": call["id"],
                                  "name": call["name"], "args": call["args"]})
                    elif node == "tools" and isinstance(msg, ToolMessage) and msg.tool_call_id in running:
                        running.discard(msg.tool_call_id)
                        searched_documents |= msg.name == "search_documents"
                        emit({"type": "tool_end", "id": msg.tool_call_id,
                              "result": str(msg.text), "error": msg.status == "error"})
    finally:
        run.saved.set()
        stream.close()


@app.post("/api/threads/{thread_id}/chat")
async def chat(thread_id: str, request: ChatRequest) -> StreamingResponse:
    check_thread_id(thread_id)
    bot = await asyncio.to_thread(backend)
    text = (request.message or "").strip()
    if not text and not request.retry:
        raise HTTPException(422, "Type a message first.")

    lock = _busy.setdefault(thread_id, threading.Lock())
    # A stopped reply may need a moment to finish its current step
    if not await asyncio.to_thread(lock.acquire, True, REPLY_WAIT_SECONDS):
        raise HTTPException(409, "This chat is still answering. Try again in a moment.")

    run = _runs[thread_id] = Run()

    def work(emit: Emit) -> None:
        if request.retry:
            state = bot.chatbot.get_state(graph_config(thread_id))
            messages = state.values.get("messages", [])
            last = messages[-1] if messages else None
            # Stopped between steps (say, before a tool), or a step's result was
            # never committed: resume with None to finish from there
            unfinished_step = bool(state.next) or any(t.result is not None for t in state.tasks)
            answered = isinstance(last, AIMessage) and not last.tool_calls and str(last.text).strip()
            if last is None or (answered and not unfinished_step):
                return  # Nothing left to do: the reply was saved after all
            # Otherwise the question is already saved: run the model again without resending it
            payload = None if unfinished_step else {"messages": []}
        else:
            extra = {"attachments": request.attachments} if request.attachments else {}
            payload = {"messages": [HumanMessage(content=text, additional_kwargs=extra)]}
        run_reply(thread_id, payload, emit, run)

    def release() -> None:
        _runs.pop(thread_id, None)
        lock.release()

    return event_stream(work, release=release)


# ---------- Document library ----------


@app.get("/api/documents")
def documents() -> list[dict[str, Any]]:
    return [
        {"id": d.id, "name": d.name, "pages": d.pages, "chunks": d.chunks}
        for d in rag_store.list_documents()
    ]


@app.post("/api/documents")
async def add_document(file: UploadFile) -> StreamingResponse:
    name = Path(file.filename or "").name
    if Path(name).suffix.lower().lstrip(".") not in rag_store.SUPPORTED_TYPES:
        raise HTTPException(415, f"Add a {', '.join(rag_store.SUPPORTED_TYPES)} file.")
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"The file is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")

    def work(emit: Emit) -> None:
        def progress(done: int, total: int) -> None:
            emit({"type": "progress", "done": done, "total": total})

        try:
            doc = rag_store.add_document(name, data, progress)
        except rag_store.DuplicateDocumentError:
            emit({"type": "added", "name": name, "duplicate": True})
        else:
            emit({"type": "added", "name": doc.name, "duplicate": False})

    return event_stream(work)


@app.delete("/api/documents/{document_id}", status_code=204)
def remove_document(document_id: int) -> None:
    rag_store.delete_document(document_id)


# ---------- Long-term memory ----------


@app.get("/api/memories")
def memories() -> dict[str, list[dict[str, Any]]]:
    store = backend().memory_store
    return {
        kind: [
            {"id": m.id, "text": m.text, "updated_at": m.updated_at.isoformat()}
            for m in store.list_memories(current_user(), kind)
        ]
        for kind in store.KINDS
    }


@app.delete("/api/memories/{memory_id}", status_code=204)
def remove_memory(memory_id: str) -> None:
    if not backend().memory_store.forget(current_user(), memory_id):
        raise HTTPException(404, "That memory is already gone.")


# ---------- The page ----------

if WEB_DIR.is_dir():
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
