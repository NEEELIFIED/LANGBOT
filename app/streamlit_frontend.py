"""Chat frontend for the LangGraph + Gemini backend in langgraph_backend.py.

Run with:  streamlit run app/streamlit_frontend.py   (from the project folder)

Each conversation is its own LangGraph thread, saved by the backend's
checkpointer in Postgres (start it with: docker compose up -d postgres). The
database is the only copy of the messages: every rerun reads them back from
it, so chats survive page refreshes and server restarts. The open chat's ID is
kept in the URL (?chat=...), so a refresh reopens the same conversation.

When a chat gets long, the backend gives the model a summary of the older
messages. All of them stay on screen, with a "summarized" note where the
summary ends.

What the assistant learns about the user is saved as long-term memory
(memory_store.py), which every chat shares. "Memory" in the sidebar shows it
and can delete it.

The model can call tools that the backend loads from MCP servers (web search,
a calculator, stock prices and document search from mcp_server.py). Each
call is shown as a step under a compact "Used N tools" toggle above the answer.

Attach PDFs or text files with the paperclip in the message box. They are
split, embedded with Gemini and added to a shared document library
(rag_store.py) that the model searches in any chat.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from typing import Any

import streamlit as st
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from streamlit.typing import UploadedFile

import rag_store

st.set_page_config(
    page_title="Gemini chat",
    page_icon=":material/auto_awesome:",
    layout="centered",
)

try:
    import memory_store
    from langgraph_backend import (
        MCP_SERVERS,
        TOOLS,
        TOOLS_ERROR,
        chatbot,
        delete_thread,
        llm,
        retrieve_all_threads,
        learn_in_background,
    )
except Exception as exc:
    # Matched by name: the failed import leaves no class to compare with
    if type(exc).__name__ != "DatabaseUnavailableError":
        raise
    st.error(str(exc), title="The database isn't running", icon=":material/database_off:")
    st.stop()

MODEL_NAME = str(llm.model).removeprefix("models/")
USER_AVATAR = ":material/person:"
BOT_AVATAR = ":material/auto_awesome:"
CURSOR = ":primary[▍]"

SUGGESTIONS = {
    ":blue[:material/travel_explore:] Latest AI news": (
        "Search the web for the latest news about AI this week and summarize "
        "the top 3 stories."
    ),
    ":green[:material/show_chart:] Stock prices": (
        "What are the current stock prices of Apple, Microsoft and Reliance "
        "Industries?"
    ),
    ":orange[:material/calculate:] Do some math": (
        "If I invest 50,000 at 8% interest compounded yearly, how much will I "
        "have after 10 years?"
    ),
    ":violet[:material/lightbulb:] Explain a concept": (
        "Explain how LangGraph works, in simple terms, with a short example."
    ),
}

# Sidebar badge (icon, color) for each known tool; other MCP tools get a default
TOOL_BADGES = {
    "web_search": (":material/travel_explore:", "blue"),
    "calculator": (":material/calculate:", "orange"),
    "get_stock_price": (":material/show_chart:", "green"),
    "search_documents": (":material/description:", "violet"),
    "list_documents": (":material/folder_open:", "violet"),
}

# Each kind of long-term memory: tab title, what it holds, shown when empty
MEMORY_KINDS: dict[memory_store.Kind, tuple[str, str, str]] = {
    "semantic": (
        ":material/person: About you",
        "Semantic memory: facts you've mentioned about yourself.",
        "Nothing yet. Tell me about yourself in any chat, such as your job or a project.",
    ),
    "procedural": (
        ":material/tune: Preferences",
        "Procedural memory: how you want the assistant to behave.",
        "Nothing yet. Tell me how you like your answers, such as “keep them short”.",
    ),
    "episodic": (
        ":material/history: Past chats",
        "Episodic memory: a summary of each chat, written when you move on to another one. "
        "Deleting one also makes that chat impossible to search.",
        "Nothing yet. A chat is summarized after you start or open another one.",
    ),
}

Message = dict[str, Any]
Step = dict[str, Any]


# ---------- Conversations (stored in Postgres by the backend) ----------


def new_id() -> str:
    return uuid.uuid4().hex[:10]


def chat_id() -> str:
    """The open conversation's ID, also its LangGraph thread ID.

    Read from the URL on the first run of a session, so a refresh reopens it.
    """
    if "chat_id" not in st.session_state:
        st.session_state.chat_id = st.query_params.get("chat") or new_id()
    return st.session_state.chat_id


def graph_config(thread_id: str | None = None) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id or chat_id()}}


def load_messages(thread_id: str) -> list[Message]:
    """A conversation's messages, read from the database.

    The model's tool calls, the tool results and its final answer are grouped
    into one assistant message with a list of steps. The first message the model
    still reads word for word carries the summary of those before it.
    """
    state = chatbot.get_state(graph_config(thread_id))
    history: list[Message] = []
    summary, summarised = state.values.get("summary"), state.values.get("summarised", 0)
    for i, msg in enumerate(state.values.get("messages", [])):
        if isinstance(msg, HumanMessage):
            history.append(
                {
                    "role": "user",
                    "id": msg.id or f"{thread_id}_{i}",
                    "content": str(msg.text),
                    "attachments": msg.additional_kwargs.get("attachments", []),
                    "summary": summary if i == summarised else None,
                }
            )
            continue
        if not isinstance(msg, (AIMessage, ToolMessage)):
            continue
        if not history or history[-1]["role"] != "assistant":
            history.append(
                {
                    "role": "assistant",
                    "id": msg.id or f"{thread_id}_{i}",
                    "content": "",
                    "steps": [],
                    "grounding": None,
                }
            )
        reply = history[-1]
        if isinstance(msg, AIMessage):
            if text := str(msg.text).strip():
                reply["content"] = f"{reply['content']}\n\n{text}".strip()
            # Set by the backend's check of an answer from the user's documents
            reply["grounding"] = msg.additional_kwargs.get("grounding") or reply["grounding"]
            for call in msg.tool_calls:
                reply["steps"].append(
                    {"id": call["id"], "name": call["name"], "args": call["args"],
                     "result": None, "error": False}
                )
        else:
            for step in reply["steps"]:
                if step["id"] == msg.tool_call_id:
                    step["result"] = str(msg.text)
                    step["error"] = msg.status == "error"
    return history


def chat_title(thread_id: str, history: list[Message] | None = None) -> str:
    """The first question of a chat, shortened. Cached for the session."""
    titles: dict[str, str] = st.session_state.setdefault("titles", {})
    if thread_id not in titles:
        history = history if history is not None else load_messages(thread_id)
        first = next((m["content"] for m in history if m["role"] == "user"), "")
        lines = first.strip().splitlines()
        title = lines[0] if lines else "New chat"
        titles[thread_id] = title if len(title) <= 40 else title[:40].rstrip() + "…"
    return titles[thread_id]


def new_chat() -> None:
    st.session_state.pop("last_error", None)
    st.session_state.chat_id = new_id()
    learn_in_background(chat_id())  # The chat just left is summarized and made searchable


def open_chat(target: str) -> None:
    st.session_state.pop("last_error", None)
    st.session_state.chat_id = target
    learn_in_background(target)


def delete_chat() -> None:
    delete_thread(chat_id())
    st.session_state.get("titles", {}).pop(chat_id(), None)
    st.session_state.pop("last_error", None)
    st.session_state.chat_id = new_id()
    st.toast("Conversation deleted.", icon=":material/delete:")


def retry() -> None:
    st.session_state.retry = True


def thank_for_feedback(message_id: str) -> None:
    if st.session_state.get(f"feedback_{message_id}") is not None:
        st.toast("Thanks for the feedback.", icon=":material/favorite:")


def transcript(history: list[Message]) -> str:
    def attached(m: Message) -> str:
        files = m.get("attachments")
        return f" _(attached: {', '.join(files)})_" if files else ""

    return "\n\n".join(
        f"**{'You' if m['role'] == 'user' else 'Assistant'}:** {m['content']}{attached(m)}"
        for m in history
    )


def show_queued_toasts() -> None:
    """Toasts saved before a rerun, so they aren't lost when the page redraws."""
    for body, icon in st.session_state.pop("toasts", []):
        st.toast(body, icon=icon, duration="long")


def queue_toast(body: str, icon: str) -> None:
    st.session_state.setdefault("toasts", []).append((body, icon))


# ---------- Document library (RAG) ----------


def remove_document(document_id: int, name: str) -> None:
    rag_store.delete_document(document_id)
    st.toast(f"Removed {name} from your library.", icon=":material/delete:")


def add_to_library(files: list[UploadedFile]) -> list[str]:
    """Split, embed and store each file, showing progress.

    Returns the names of the files that are now in the library.
    """
    added: list[str] = []
    for file in files:
        with st.status(f":shimmer[Adding {file.name} to your library]") as box:
            bar = box.progress(0.0, text="Reading and splitting the text…")

            def progress(done: int, total: int) -> None:
                bar.progress(done / total, text=f"Embedding with Gemini: {done:,} of {total:,} chunks")

            try:
                doc = rag_store.add_document(file.name, file.getvalue(), progress)
            except rag_store.DuplicateDocumentError:
                box.update(label=f"{file.name} is already in your library", state="complete")
                added.append(file.name)
            except Exception as exc:  # Unreadable file, no text, API error, ...
                box.update(label=f"Couldn't add {file.name}", state="error")
                queue_toast(f"Couldn't add {file.name}: {exc}", ":material/error:")
            else:
                pages = f"{doc.pages} pages, " if doc.pages else ""
                box.update(
                    label=f"Added {file.name} ({pages}{doc.chunks} chunks)", state="complete"
                )
                queue_toast(f"Added {file.name} to your library.", ":material/library_add:")
                added.append(file.name)
            bar.empty()
    return added


# ---------- Long-term memory ----------


def forget_memory(memory_id: str) -> None:
    memory_store.forget(memory_store.DEFAULT_USER, memory_id)


@st.dialog("Memory", width="medium", icon=":material/psychology:")
def memory_dialog() -> None:
    st.caption("What the assistant remembers in every chat. Delete anything you don't want it to use.")
    for tab, (kind, (_, about, empty)) in zip(
        st.tabs([title for title, _, _ in MEMORY_KINDS.values()]), MEMORY_KINDS.items()
    ):
        with tab:
            st.caption(about)
            memories = memory_store.list_memories(memory_store.DEFAULT_USER, kind)
            if not memories:
                st.markdown(f":gray[{empty}]")
            for memory in memories:
                with st.container(horizontal=True, vertical_alignment="center", gap="small"):
                    st.markdown(
                        f"{memory.text}  \n:gray[:small[{memory.updated_at.astimezone():%d %b %Y}]]",
                        width="stretch",
                    )
                    st.button(
                        "",
                        icon=":material/delete:",
                        type="tertiary",
                        key=f"memory_{kind}_{memory.id}",
                        on_click=forget_memory,
                        args=(memory.id,),
                        help="Forget this",
                    )


# ---------- Tool steps ----------


def step_label(name: str, args: dict[str, Any], done: bool) -> str:
    """A short description of a tool call, such as "Searched the web for ..."."""
    if name == "web_search":
        verb = "Searched" if done else "Searching"
        return f":material/travel_explore: {verb} the web for “{args.get('query', '')}”"
    if name == "calculator":
        verb = "Calculated" if done else "Calculating"
        return f":material/calculate: {verb} `{args.get('expression', '')}`"
    if name == "get_stock_price":
        verb = "Got" if done else "Getting"
        symbol = str(args.get("symbol", "")).upper()
        return f":material/show_chart: {verb} the {symbol} stock price"
    if name == "search_documents":
        verb = "Searched" if done else "Searching"
        return f":material/description: {verb} your documents for “{args.get('query', '')}”"
    if name == "list_documents":
        verb = "Checked" if done else "Checking"
        return f":material/folder_open: {verb} your document library"
    if name == "save_memory":
        return f":material/psychology: {'Saved' if done else 'Saving'} to memory: “{args.get('text', '')}”"
    if name == "delete_memory":
        return f":material/psychology: {'Deleted' if done else 'Deleting'} a memory"
    if name == "search_memory":
        verb = "Searched" if done else "Searching"
        return f":material/manage_search: {verb} your memory for “{args.get('query', '')}”"
    return f":material/build: {'Used' if done else 'Using'} {name}"


def used_tools(count: int) -> str:
    return f"Used {count} tool{'s' if count != 1 else ''}"


def render_step_detail(container: Any, step: Step) -> None:
    if step["result"] is None:
        container.caption("No result: the response was stopped.")
    elif step["name"] == "calculator" and not step["error"]:
        container.code(step["result"], language=None)
    else:
        container.markdown(step["result"])


def render_steps(steps: list[Step]) -> None:
    """A finished reply's tool calls as a collapsed "Used N tools" toggle."""
    if not steps:
        return
    with st.status(used_tools(len(steps)), type="compact", state="complete"):
        for step in steps:
            failed = step["error"] or step["result"] is None
            with st.status(
                step_label(step["name"], step["args"], done=True),
                type="step",
                state="error" if failed else "complete",
            ) as box:
                render_step_detail(box, step)


# ---------- Backend ----------


def stream_reply(payload: dict[str, Any] | None, steps_box: Any) -> Iterator[str]:
    """Run the graph, yielding answer tokens and drawing tool steps as they run.

    Tool steps are drawn into ``steps_box``, a container placed above the
    streamed answer. The graph saves every message to the database itself.
    """
    thinking = None
    running: dict[str, tuple[Any, dict[str, Any]]] = {}  # Tool call ID -> step
    count = 0
    searched_documents = False
    for mode, data in chatbot.stream(
        payload, config=graph_config(), stream_mode=["messages", "updates"]
    ):
        if mode == "messages":
            chunk, metadata = data
            if (
                metadata.get("langgraph_node") == "chat_node"
                and isinstance(chunk, AIMessageChunk)
                and (text := str(chunk.text))
            ):
                yield text
            continue

        for node, update in data.items():
            for msg in (update or {}).get("messages", []):
                if node == "chat_node" and isinstance(msg, AIMessage):
                    if searched_documents and not msg.tool_calls:
                        # The answer is complete; the backend now checks it
                        steps_box.caption(
                            ":gray[:material/fact_check: Checking the answer against your documents…]"
                        )
                    for call in msg.tool_calls:
                        if thinking is None:
                            thinking = steps_box.status(
                                ":shimmer[Using tools]", type="compact", expanded=True
                            )
                        # Write to the statuses directly to keep them running;
                        # leaving a `with` block would mark them complete.
                        box = thinking.status(
                            f":shimmer[{step_label(call['name'], call['args'], done=False)}]",
                            type="step",
                        )
                        running[call["id"]] = (box, call)
                elif node == "tools" and isinstance(msg, ToolMessage):
                    if msg.tool_call_id not in running:
                        continue
                    box, call = running.pop(msg.tool_call_id)
                    searched_documents |= call["name"] == "search_documents"
                    step = {"name": call["name"], "result": str(msg.text),
                            "error": msg.status == "error"}
                    render_step_detail(box, step)
                    box.update(
                        label=step_label(call["name"], call["args"], done=True),
                        state="error" if step["error"] else "complete",
                    )
                    count += 1

    if thinking is not None:
        thinking.update(label=used_tools(count), state="complete", expanded=False)


def retry_payload() -> dict[str, Any] | None:
    """What to send the graph to finish an interrupted reply.

    If the graph stopped between steps (for example, before running a tool),
    resume it with None. Otherwise the unanswered question is already saved,
    so run the model again without resending it.
    """
    if chatbot.get_state(graph_config()).next:
        return None
    return {"messages": []}


# ---------- Rendering ----------


def render_feedback(message_id: str) -> None:
    st.feedback(
        "thumbs",
        key=f"feedback_{message_id}",
        persist_state="session",
        on_change=thank_for_feedback,
        args=(message_id,),
    )


def render_attachments(names: list[str]) -> None:
    if names:
        st.markdown(" ".join(f":violet-badge[:material/description: {name}]" for name in names))


def render_summary(summary: str) -> None:
    with st.expander("Older messages summarized", icon=":material/compress:", type="compact"):
        st.caption(
            "This chat got long, so the assistant now reads this summary instead of "
            "the messages above. They are all still saved."
        )
        st.markdown(summary)


def render_grounding(grounding: dict[str, Any] | None) -> None:
    """Whether an answer from the user's documents stuck to them."""
    if not grounding:
        return
    if grounding["verdict"] == "supported":
        st.caption(":green[:material/verified:] Checked against your documents")
        return
    some = "Some of this" if grounding["verdict"] == "partly" else "This"
    st.caption(f":orange[:material/warning:] {some} isn't backed by your documents")
    for issue in grounding.get("issues", []):
        st.caption(f"- {issue}")


def render_message(message: Message) -> None:
    if message["role"] == "user":
        if summary := message.get("summary"):
            render_summary(summary)
        with st.chat_message("user", avatar=USER_AVATAR):
            render_attachments(message.get("attachments", []))
            st.markdown(message["content"])
    else:
        with st.chat_message("assistant", avatar=BOT_AVATAR):
            render_steps(message.get("steps", []))
            if message["content"]:
                st.markdown(message["content"])
                render_grounding(message.get("grounding"))
                render_feedback(message["id"])


def render_welcome() -> None:
    st.space("large")
    with st.container(horizontal_alignment="center", gap="small"):
        st.markdown(
            ":violet-badge[:material/auto_awesome: Powered by LangGraph + Gemini]",
            text_alignment="center",
        )
        st.title("How can I help you today?", anchor=False, text_alignment="center")
        st.markdown(
            ":gray[I can search the web, do math, look up stock prices and answer "
            "questions about your PDFs: attach them with the paperclip below. "
            "Your chats are saved, and I remember what you tell me about yourself.]",
            text_alignment="center",
        )
        st.space("small")
        st.pills(
            "Try asking",
            list(SUGGESTIONS),
            label_visibility="collapsed",
            key=f"suggestion_{chat_id()}",
        )


# ---------- Load the open chat ----------

if "episodes_checked" not in st.session_state:
    # Chats left by closing the browser are summarized on the next visit
    st.session_state.episodes_checked = True
    learn_in_background(chat_id())

history = load_messages(chat_id())
latest = history[-1] if history else None
# The last reply never finished: the run was stopped or the model failed.
unfinished = latest is not None and (
    latest["role"] == "user" or not latest["content"]
)

# Keep the open chat in the URL so a refresh reopens it
if history:
    st.query_params["chat"] = chat_id()
elif "chat" in st.query_params:
    del st.query_params["chat"]


# ---------- Sidebar ----------

with st.sidebar:
    st.subheader("Gemini chat", anchor=False)
    st.caption("Your AI assistant, built with LangGraph.")
    st.button(
        "New chat",
        icon=":material/edit_square:",
        type="primary",
        width="stretch",
        on_click=new_chat,
        disabled=not history,  # The open chat is already empty
    )

    saved = retrieve_all_threads()
    if saved:
        st.space("small")
        st.caption("Recent")
        with st.container(gap=None):
            for tid in saved:
                is_open = tid == chat_id()
                title = chat_title(tid, history if is_open else None)
                st.button(
                    f"**{title}**" if is_open else title,
                    icon=":material/chat_bubble:",
                    type="tertiary",
                    wrap=False,
                    key=f"chat_{tid}",
                    on_click=open_chat,
                    args=(tid,),
                )

    st.space("medium")
    if st.button("Memory", icon=":material/psychology:", width="stretch"):
        memory_dialog()

    documents = rag_store.list_documents()
    with st.container(border=True, gap="small"):
        st.caption("Document library")
        if documents:
            with st.container(gap=None):
                for doc in documents:
                    pages = f"{doc.pages} pages · " if doc.pages else ""
                    with st.container(horizontal=True, vertical_alignment="center", gap="xsmall"):
                        st.markdown(
                            f":material/description: {doc.name}  \n"
                            f":gray[{pages}{doc.chunks} chunks]",
                            width="stretch",
                        )
                        st.button(
                            "",
                            icon=":material/close:",
                            type="tertiary",
                            key=f"document_{doc.id}",
                            on_click=remove_document,
                            args=(doc.id, doc.name),
                            help=f"Remove {doc.name} from the library",
                        )
            st.caption(
                f"{sum(d.chunks for d in documents):,} chunks · FAISS "
                f"{rag_store.INDEX_TYPE} · {rag_store.EMBEDDING_MODEL}"
            )
        else:
            st.caption(
                "Attach PDFs or text files with the paperclip in the message box, "
                "then ask about them in any chat."
            )

    st.space("small")
    with st.container(border=True, gap="small"):
        st.caption("Model")
        st.badge(MODEL_NAME, icon=":material/memory:", color="violet")
        st.caption(f"Tools from MCP · {len(MCP_SERVERS)} server{'s' if len(MCP_SERVERS) != 1 else ''}")
        if TOOLS:
            with st.container(horizontal=True, gap="xsmall"):
                for tool in TOOLS:
                    icon, color = TOOL_BADGES.get(tool.name, (":material/build:", "gray"))
                    st.badge(tool.name.replace("_", " ").capitalize(), icon=icon, color=color)
        else:
            st.warning(
                TOOLS_ERROR or "The MCP servers provided no tools.",
                title="Tools unavailable",
                icon=":material/build:",
            )
        st.caption(":material/database: Chats and memories are saved in Postgres.")


# ---------- Main area ----------

show_queued_toasts()
submission = st.chat_input(
    "Message Gemini…",
    submit_mode="stop",
    max_chars=8000,
    accept_file="multiple",
    file_type=list(rag_store.SUPPORTED_TYPES),
)
retrying = bool(st.session_state.pop("retry", False)) and unfinished
prompt: str | None = (submission.text.strip() or None) if submission else None
files: list[UploadedFile] = submission.files if submission else []

# A picked suggestion counts as a prompt. Read it before the pills render so
# they disappear while the reply streams.
if prompt is None and not history:
    if picked := st.session_state.get(f"suggestion_{chat_id()}"):
        prompt = SUGGESTIONS[picked]

if not history and prompt is None:
    render_welcome()
elif history:
    with st.container(
        horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"
    ):
        st.markdown(f"**{chat_title(chat_id(), history)}**", width="content")
        with st.container(horizontal=True, width="content", gap="small"):
            st.download_button(
                "",
                transcript(history),
                file_name="chat.md",
                mime="text/markdown",
                icon=":material/download:",
                type="tertiary",
                on_click="ignore",
                help="Download this conversation",
            )
            st.button(
                "",
                icon=":material/delete:",
                type="tertiary",
                on_click=delete_chat,
                help="Delete this conversation",
            )

    # While retrying, the unfinished reply is redrawn by the new run instead
    shown = history[:-1] if retrying and latest and latest["role"] == "assistant" else history
    for message in shown:
        render_message(message)

    if unfinished and not (prompt or retrying):
        with st.chat_message("assistant", avatar=BOT_AVATAR):
            if error := st.session_state.get("last_error"):
                st.error(error, title="Gemini couldn't answer", icon=":material/error:")
            else:
                st.caption("This response was interrupted.")
            st.button(
                "Try again", icon=":material/refresh:", type="tertiary", on_click=retry
            )

attached: list[str] = []
if files:
    # Add the files to the library first, so the model can search them
    with st.chat_message("user", avatar=USER_AVATAR):
        render_attachments([file.name for file in files])
        if prompt is not None:
            st.markdown(prompt)
        attached = add_to_library(files)
    if prompt is None:  # Only files, no question: nothing to answer
        st.rerun()

if prompt is not None or retrying:
    st.session_state.pop("last_error", None)
    if prompt is not None:
        if not files:
            render_message({"role": "user", "id": new_id(), "content": prompt})
        extra = {"attachments": attached} if attached else {}
        payload: dict[str, Any] | None = {
            "messages": [HumanMessage(content=prompt, additional_kwargs=extra)]
        }
    else:
        payload = retry_payload()

    with st.chat_message("assistant", avatar=BOT_AVATAR):
        steps_box = st.container()  # Tool steps appear here, above the answer
        try:
            stream = stream_reply(payload, steps_box)
            with st.spinner("Thinking…"):
                first = next(stream, "")  # The spinner shows until the first token

            def full_stream() -> Iterator[str]:
                yield first
                yield from stream

            st.write_stream(full_stream(), cursor=CURSOR)
        except Exception as exc:  # Bad API key, quota, network, ...
            st.session_state.last_error = str(exc)

    st.rerun()  # Redraw everything from the database
