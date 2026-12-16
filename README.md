# LANGBOT

A chatbot built with **LangGraph** and **Gemini**, with a React interface. It remembers you across chats, answers questions about your own documents, and checks those answers against the documents.

## What it does

- **Short-term memory:** every chat is saved in Postgres (LangGraph checkpointer), so chats survive refreshes and restarts. Long chats are summarised for the model once they pass about 8,000 tokens; every message stays saved and on screen.
- **Long-term memory:** three kinds, shared by all chats and kept in Postgres with pgvector.
  - *Semantic*: facts about you ("lives in Pune")
  - *Procedural*: how you want answers ("keep them short")
  - *Episodic*: a summary of each past chat, plus a searchable log of what was said
  
  The model saves facts with a `save_memory` tool and looks things up with `search_memory`. The **Memory** button in the sidebar lists everything and deletes it. Before saving, a new fact or preference is compared with the closest ones already stored: a repeat is skipped, and a newer version replaces the old one.
- **Tools through MCP:** web search, calculator, stock prices and document search come from an MCP server (`app/mcp_server.py`).
- **Documents (RAG):** attach or drop PDFs and text files in the chat box. They are split, embedded with Gemini and searched with FAISS.
- **Checked document answers:** when a turn searches your documents, a *passage check* keeps only relevant passages (and retries once with a reworded query), and an *answer check* marks the answer "checked against your documents" or lists the claims the sources don't support. This borrows ideas from Corrective RAG and Self-RAG; it is not a full implementation of either.

## The interface

React, TypeScript, CSS and [Motion](https://motion.dev), in `web/`. It streams answers and tool steps, keeps a stopped answer, shows the document check under each answer, and has panels for memory and documents. It follows the device's light or dark setting and works on a phone.

`app/api.py` is a small FastAPI layer between the page and the chatbot. The earlier Streamlit page still works: `streamlit run app/streamlit_frontend.py`.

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

Open http://localhost:8000. Stop with `docker compose down`; add `-v` to also delete chats, memories and documents.

To run the app outside Docker (built and tested with Python 3.14 and Node 24):

```bash
python -m venv .venv && .venv/Scripts/activate     # Windows; use source .venv/bin/activate elsewhere
pip install -r requirements-dev.txt
docker compose up -d postgres                       # the database only
cd web && npm install && npm run build && cd ..     # the page
uvicorn api:app --app-dir app --port 8000
```

While changing the page, run `npm run dev` in `web/` as well and open http://localhost:5173 for instant reload.

### Putting it on a server

The image serves the page and the API on one port (`PORT`, default 8000). Before anyone else can reach it:

1. Set `APP_PASSWORD`. There are no accounts, so everyone who gets in shares one memory and library.
2. Change the database password in `docker-compose.yml`.
3. Put HTTPS in front (your host's, or a reverse proxy such as Caddy). The password is not protected over plain HTTP.
4. Set `BIND_ADDRESS=0.0.0.0` only if the proxy runs on another machine.

Run a single app process: it keeps track of the replies being written.

### Free hosting on Render

[Deploy to Render](https://render.com/deploy?repo=https://github.com/NEEELIFIED/LANGBOT) creates the app and its database from `render.yaml`. It asks for `GOOGLE_API_KEY`; Render makes up `APP_PASSWORD`, shown under the service's Environment tab (any user name works).

The free plan sleeps after 15 quiet minutes and is slow to wake, loses uploaded documents on every restart, and deletes the database some weeks after its 30-day expiry unless it is upgraded.

The database listens on `127.0.0.1:5442` with the default password `chatbot`. That is fine on your own computer; change it before deploying anywhere.

### Settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `GOOGLE_API_KEY` | | Your Gemini key (required) |
| `DATABASE_URL` | local Postgres on port 5442 | Where chats and memories are stored |
| `CONTEXT_TOKEN_LIMIT` | `8000` | When a long chat starts being summarised |
| `CHECKER_MODEL` | same as the chat model | Model for the passage and answer checks |
| `CHECK_DOCUMENT_ANSWERS` | `1` | `0` turns both checks off |
| `APP_PASSWORD` | none | If set, the browser asks for it (any user name) |
| `BIND_ADDRESS` | `127.0.0.1` | Which network Docker Compose listens on |
| `MAX_UPLOAD_MB` | `50` | Largest document that can be added |
| `MCP_START_TIMEOUT` | `60` | Seconds to wait for the tool server; raise it on very slow hosts |

## Project layout

```
app/          the chatbot: graph and tools, memory store, document store, MCP server, web API, Streamlit page
web/          the React page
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

- There are no user accounts: everyone who opens the app shares one memory and one document library. `APP_PASSWORD` only decides who gets in.
- The free Gemini tier limits requests and 1,000 embeddings a day; the bigger models have little or no free quota.
- Documents live in SQLite and a FAISS file, not Postgres.
- Scanned PDFs (images of pages) need OCR first and aren't supported.

## License

[MIT](LICENSE): free to use, copy, modify and share, including commercially. Keep the copyright notice.
