# LangGraph chatbot: Streamlit app + MCP tool server + document library (RAG).
# The MCP server is a child process of the app, so one container runs everything.
#
#   docker compose up --build -d     then open http://localhost:8501

FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # The document library lives on the /app/data volume; chats and memories
    # are in the postgres service (see docker-compose.yml)
    RAG_STORE_DIR=/app/data/rag_store

WORKDIR /app

# Dependencies first, so code changes don't reinstall them. torch,
# sentence-transformers (Harrier benchmarks) and ipykernel (notebook) aren't
# needed to run the app and would add about 1 GB.
COPY requirements.txt .
RUN grep -vE '^(torch|sentence-transformers|ipykernel)==' requirements.txt > requirements-app.txt \
    && pip install -r requirements-app.txt

COPY .streamlit/ .streamlit/
COPY app/ app/

RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app/data \
    && chown -R app:app /app/data
USER app

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

CMD ["streamlit", "run", "app/streamlit_frontend.py", \
     "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", \
     "--browser.gatherUsageStats=false"]
