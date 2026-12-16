"""A local run (no Docker) takes its key and document library from the project root."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[1] / "app"


def test_rag_store_uses_the_project_root(tmp_path):
    # A copy of the layout with a made-up key, so the real .env is never involved
    (tmp_path / "app").mkdir()
    shutil.copy(APP / "rag_store.py", tmp_path / "app")
    (tmp_path / ".env").write_text("GOOGLE_API_KEY=not-a-real-key\n")
    skip = ("GOOGLE_API_KEY", "GEMINI_API_KEY", "RAG_STORE_DIR")
    env = {k: v for k, v in os.environ.items() if k not in skip}

    code = "import rag_store as r; print(r._embedder is not None); print(r.STORE_DIR)"
    out = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path / "app", env=env, capture_output=True, text=True, check=True,
    ).stdout.split("\n")

    assert out[0] == "True"
    assert Path(out[1]) == tmp_path / "rag_store"
