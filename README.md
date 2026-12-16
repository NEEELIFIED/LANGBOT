# LANGBOT

A chatbot built with **LangGraph** and **Gemini**, with a Streamlit interface. It remembers you across chats, answers questions about your own documents, and checks those answers against the documents.

## What it does

- **Short-term memory:** every chat is saved in Postgres (LangGraph checkpointer), so chats survive refreshes and restarts. Long chats are summarised for the model once they pass about 8,000 tokens; every message stays saved and on screen.
- **Long-term memory:** three kinds, shared by all chats and kept in Postgres with pgvector.
  - *Semantic*: facts about you ("lives in Pune")
  - *Procedural*: how you want answers ("keep them short")
  - *Episodic*: a summary of each past chat, plus a searchable log of what was said
  
  The model saves facts with a `save_memory` tool and looks things up with `search_memory`. The **Memory** button in the sidebar lists everything and deletes it. Before saving, a new fact or preference is compared with the closest ones already stored: a repeat is skipped, and a newer version replaces the old one.
- **Tools through MCP:** web search, calculator, stock prices and document search come from an MCP server (`app/mcp_server.py`).
- **Documents (RAG):** attach PDFs or text files in the chat box. They are split, embedded with Gemini and searched with FAISS.
- **Checked document answers:** when a turn searches your documents, a *passage check* keeps only relevant passages (and retries once with a reworded query), and an *answer check* marks the answer "checked against your documents" or lists the claims the sources don't support. This borrows ideas from Corrective RAG and Self-RAG; it is not a full implementation of either.

## How a message flows

```
recall -> summarise -> chat_node <-> tools -> grade -> chat_node ... -> verify -> end
```

`recall` loads memories, `summarise` shortens a long chat, `grade` checks document passages, and `verify` checks the final answer. Turns that don't search documents skip both checks.

## Run it

You need Docker and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
cp .env.example .env          # then put your key in .env
docker compose up --build -d  # app + Postgres
```

Open http://localhost:8501. Stop with `docker compose down`; add `-v` to also delete chats, memories and documents.

To run the app outside Docker (built and tested with Python 3.14):

```bash
python -m venv .venv && .venv/Scripts/activate     # Windows; use source .venv/bin/activate elsewhere
pip install -r requirements-dev.txt
docker compose up -d postgres                       # the database only
streamlit run app/streamlit_frontend.py
```

The database listens on `127.0.0.1:5442` with the default password `chatbot`. That is fine on your own computer; change it before deploying anywhere.

### Settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `GOOGLE_API_KEY` | | Your Gemini key (required) |
| `DATABASE_URL` | local Postgres on port 5442 | Where chats and memories are stored |
| `CONTEXT_TOKEN_LIMIT` | `8000` | When a long chat starts being summarised |
| `CHECKER_MODEL` | same as the chat model | Model for the passage and answer checks |
| `CHECK_DOCUMENT_ANSWERS` | `1` | `0` turns both checks off |

## Project layout

```
app/          the chatbot: graph and tools, memory store, document store, MCP server, Streamlit page
tests/        pytest suite (fast; Gemini is faked). `pytest --live` adds a few real Gemini calls
evals/        evaluation set and runner for document questions and the answer check
benchmark/    FAISS index and embedding benchmarks, with their results
Dockerfile, docker-compose.yml, requirements*.txt, .streamlit/ (theme)
```

## Tests and evaluations

```bash
pytest                                                  # about 30 seconds, needs the Postgres container
python evals/run_eval.py                                # 32 questions, checks off vs on (uses Gemini quota)
python evals/run_eval.py --checker                      # 30 hand-written good and bad answers
```

Tests and evals use their own databases (`chatbot_test`, `chatbot_eval`), never your chats. Results are in `evals/results/`.

What the evaluation showed, on a small fictional handbook:

- The answer check raised no false alarms on 16 correct chatbot answers, and on 30 hand-written answers it passed all 15 good ones and flagged all 15 bad ones (my own cases, written to be fairly hard, but few).
- With 32 questions, turning the checks on made no measurable difference to answer quality. The sample is too small to tell either way.
- About one in four questions about the documents never searched them and were answered from general knowledge. The checks can't help there, because they only run on turns that searched.

## Known limits

- There is no login: everyone who opens the app shares one memory and one document library.
- The free Gemini tier limits requests and 1,000 embeddings a day; the bigger models have little or no free quota.
- Documents live in SQLite and a FAISS file, not Postgres.
- Scanned PDFs (images of pages) need OCR first and aren't supported.

## License

[MIT](LICENSE): free to use, copy, modify and share, including commercially. Keep the copyright notice.
