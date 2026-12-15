"""Compare embedding models for RAG: Gemini (API) against Microsoft Harrier (local).

Each model embeds the same documents and questions, then exact (Flat) search
finds the closest documents for every question. Because every question comes
with the documents that really answer it, we can score how often each model
puts the right document at the top.

    python benchmark/embedding_benchmark.py                # everything
    python embedding_benchmark.py --models harrier-270m    # one model
    python embedding_benchmark.py --datasets squad

    # Gemini's free tier embeds only 1,000 texts a day, so for Gemini use a
    # smaller set that fits (600 + 300 + 31 timing calls = 931):
    python embedding_benchmark.py --datasets squad --squad-docs 600 --squad-questions 300

Datasets (downloaded once into benchmark/data):
    squad    2,067 Wikipedia paragraphs and 500 sampled questions about them,
             each answered by exactly one paragraph. The closest match to
             asking questions about your own PDFs.
    scifact  300 scientific claims (BEIR benchmark), each supported or refuted
             by one or a few abstracts. Harder: the claim and the abstract rarely
             share wording. To keep CPU time down, the collection is 2,000 of the
             5,183 abstracts: every one that answers a claim, plus random others
             (--scifact-docs 0 uses all). Scores are therefore higher than on
             the full SciFact leaderboard, but the same for every model.

Models:
    gemini        gemini-embedding-001 through the API, 768 dimensions (what
                  the chatbot uses). Needs GOOGLE_API_KEY and makes API calls.
    harrier-270m  microsoft/harrier-oss-v1-270m on this computer's CPU, 640 dims.
    harrier-0.6b  microsoft/harrier-oss-v1-0.6b on this computer's CPU, 1,024 dims.

Quality (higher is better, 1.0 is perfect):
    hit@1    The best match is a right answer.
    recall@5 Share of the right documents found in the top 5, which the
             chatbot sends to Gemini.
    MRR@10   1 / rank of the first right document (0 if not in the top 10).
    nDCG@10  Like recall, but rewards right documents near the top more.

Speed:
    docs/s     Documents embedded per second (all of them, in batches).
    query ms   Time to embed one question, as the chatbot does for each
               message: median and slowest 5% (p95) of 30 questions.

Embeddings are cached in benchmark/cache, so a rerun reuses them (and their
original timings) instead of calling the API or the CPU again. Delete that
folder to measure from scratch. Results go to benchmark/embedding_results.json
and benchmark/embedding_results.md.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import random
import time
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

HERE = Path(__file__).parent
OUT_DIR = HERE  # This folder: scripts, results, and the data/ and cache/ they download
DATA_DIR = OUT_DIR / "data"
CACHE_DIR = OUT_DIR / "cache"

SCIFACT_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
SQUAD_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"
LATENCY_QUERIES = 30
TOP_K = 10


# ---------- Datasets ----------


@dataclass
class Dataset:
    name: str
    doc_ids: list[str]
    docs: list[str]
    query_ids: list[str]
    queries: list[str]
    relevant: dict[str, set[str]]  # Question ID -> IDs of the documents that answer it
    # Harrier needs a one-sentence task description in front of each question
    harrier_task: str


def load_scifact(max_docs: int, seed: int = 0) -> Dataset:
    folder = DATA_DIR / "scifact_dl" / "scifact"
    if not (folder / "corpus.jsonl").exists():
        print("Downloading SciFact (3 MB)…")
        with urllib.request.urlopen(SCIFACT_URL) as response:
            zipfile.ZipFile(io.BytesIO(response.read())).extractall(DATA_DIR / "scifact_dl")
    corpus = [json.loads(line) for line in (folder / "corpus.jsonl").open(encoding="utf-8")]
    queries = {
        q["_id"]: q["text"]
        for q in map(json.loads, (folder / "queries.jsonl").open(encoding="utf-8"))
    }
    relevant: dict[str, set[str]] = {}
    for line in (folder / "qrels" / "test.tsv").read_text(encoding="utf-8").splitlines()[1:]:
        query_id, doc_id, score = line.split("\t")
        if int(score) > 0:
            relevant.setdefault(query_id, set()).add(doc_id)
    query_ids = sorted(relevant, key=int)
    if max_docs:
        # Keep every abstract that answers a claim, then fill up with random others
        needed = set().union(*relevant.values())
        others = [d for d in corpus if d["_id"] not in needed]
        keep = needed | {d["_id"] for d in random.Random(seed).sample(others, max_docs - len(needed))}
        corpus = [d for d in corpus if d["_id"] in keep]
    return Dataset(
        name="scifact",
        doc_ids=[d["_id"] for d in corpus],
        docs=[f"{d['title']}. {d['text']}".strip() for d in corpus],
        query_ids=query_ids,
        queries=[queries[q] for q in query_ids],
        relevant=relevant,
        harrier_task="Given a scientific claim, retrieve documents that support or refute the claim",
    )


def load_squad(questions: int, max_docs: int = 0, seed: int = 0) -> Dataset:
    path = DATA_DIR / "squad" / "dev-v1.1.json"
    if not path.exists():
        print("Downloading SQuAD dev set (5 MB)…")
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(SQUAD_URL, path)
    data = json.loads(path.read_text(encoding="utf-8"))["data"]
    doc_ids, docs, pairs = [], [], []
    for article in data:
        for paragraph in article["paragraphs"]:
            doc_id = f"p{len(docs)}"
            doc_ids.append(doc_id)
            docs.append(paragraph["context"])
            pairs += [(qa["id"], qa["question"], doc_id) for qa in paragraph["qas"]]
    sample = random.Random(seed).sample(pairs, questions)
    name = "squad"
    if max_docs:
        # Keep every paragraph that answers a sampled question, then random others.
        # Small enough for Gemini's free tier (1,000 embeddings a day) with
        # --squad-docs 600 --squad-questions 300.
        needed = {doc for _, _, doc in sample}
        others = [d for d in doc_ids if d not in needed]
        keep = needed | set(random.Random(seed).sample(others, max_docs - len(needed)))
        docs = [text for d, text in zip(doc_ids, docs) if d in keep]
        doc_ids = [d for d in doc_ids if d in keep]
        name = f"squad-{len(docs)}"
    return Dataset(
        name=name,
        doc_ids=doc_ids,
        docs=docs,
        query_ids=[q for q, _, _ in sample],
        queries=[text for _, text, _ in sample],
        relevant={q: {doc} for q, _, doc in sample},
        harrier_task="Given a question, retrieve Wikipedia passages that answer the question",
    )


# ---------- Models ----------


@dataclass
class Model:
    name: str
    where: str  # "API" or "CPU"
    embed_docs: Callable[[list[str]], np.ndarray]
    embed_queries: Callable[[list[str], Dataset], np.ndarray]
    embed_one_query: Callable[[str, Dataset], np.ndarray]


def gemini_model() -> Model:
    import rag_store

    embedder = rag_store._require_embedder()

    def queries(texts: list[str], _: Dataset) -> np.ndarray:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), rag_store.EMBED_BATCH):
            batch = texts[start : start + rag_store.EMBED_BATCH]
            vectors += rag_store._with_retries(
                lambda: embedder.embed_documents(batch, task_type="RETRIEVAL_QUERY")
            )
        return rag_store._normalise(vectors)

    return Model(
        name="gemini",
        where="API",
        embed_docs=lambda texts: rag_store.embed_chunks(
            texts, lambda done, total: print(f"    {done:,}/{total:,}", end="\r")
        ),
        embed_queries=queries,
        embed_one_query=lambda text, _: rag_store.embed_question(text),
    )


def harrier_model(size: str) -> Model:
    import torch
    from sentence_transformers import SentenceTransformer

    # float32: this CPU has no fast bfloat16 maths, so "auto" (bfloat16) is slower
    st = SentenceTransformer(
        f"microsoft/harrier-oss-v1-{size}", model_kwargs={"dtype": torch.float32}, device="cpu"
    )
    st.max_seq_length = 512  # Longer than any chunk the chatbot makes (1,000 characters)

    def prompt(dataset: Dataset) -> str:
        return f"Instruct: {dataset.harrier_task}\nQuery: "

    def encode(texts: list[str], **kwargs) -> np.ndarray:
        return np.ascontiguousarray(
            st.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False, **kwargs),
            dtype="float32",
        )

    return Model(
        name=f"harrier-{size}",
        where="CPU",
        embed_docs=lambda texts: encode(texts),
        embed_queries=lambda texts, ds: encode(texts, prompt=prompt(ds)),
        embed_one_query=lambda text, ds: encode([text], prompt=prompt(ds)),
    )


MODELS: dict[str, Callable[[], Model]] = {
    "harrier-270m": lambda: harrier_model("270m"),
    "harrier-0.6b": lambda: harrier_model("0.6b"),
    "gemini": gemini_model,
}


# ---------- Running ----------


def cached(path: Path, make: Callable[[], np.ndarray]) -> tuple[np.ndarray, float, bool]:
    """Load embeddings from the cache, or make them and save them with their time."""
    timing = path.with_suffix(".json")
    if path.exists() and timing.exists():
        return np.load(path), json.loads(timing.read_text())["seconds"], True
    started = time.perf_counter()
    vectors = make()
    seconds = time.perf_counter() - started
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    timing.write_text(json.dumps({"seconds": seconds}))
    return vectors, seconds, False


def score(dataset: Dataset, docs: np.ndarray, queries: np.ndarray) -> dict[str, float]:
    index = faiss.IndexFlatIP(docs.shape[1])  # Exact search: only the embeddings differ
    index.add(docs)
    _, found = index.search(queries, TOP_K)
    return score_found(dataset, found)


def score_found(dataset: Dataset, found: np.ndarray) -> dict[str, float]:
    """Score the top-10 document positions that some index returned for each question."""
    hit1 = recall5 = mrr = ndcg = 0.0
    for query_id, row in zip(dataset.query_ids, found):
        right = dataset.relevant[query_id]
        ranked = [dataset.doc_ids[i] for i in row if i >= 0]  # -1 = index found fewer than 10
        hit1 += bool(ranked) and ranked[0] in right
        recall5 += len(right & set(ranked[:5])) / len(right)
        first = next((rank for rank, d in enumerate(ranked, 1) if d in right), None)
        mrr += 1 / first if first else 0.0
        dcg = sum(1 / math.log2(rank + 1) for rank, d in enumerate(ranked, 1) if d in right)
        ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(right), TOP_K) + 1))
        ndcg += dcg / ideal
    n = len(dataset.query_ids)
    return {"hit_at_1": hit1 / n, "recall_at_5": recall5 / n, "mrr_at_10": mrr / n, "ndcg_at_10": ndcg / n}


def query_latency(model: Model, dataset: Dataset, cache: Path) -> tuple[float, float]:
    """Median and p95 milliseconds to embed one question, like one chat message."""
    if cache.exists():
        saved = json.loads(cache.read_text())
        return saved["median_ms"], saved["p95_ms"]
    model.embed_one_query(dataset.queries[0], dataset)  # Warm up
    times = []
    for text in dataset.queries[1 : LATENCY_QUERIES + 1]:
        started = time.perf_counter()
        model.embed_one_query(text, dataset)
        times.append((time.perf_counter() - started) * 1000)
    result = {"median_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95))}
    cache.write_text(json.dumps(result))
    return result["median_ms"], result["p95_ms"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--datasets", default="squad,scifact")
    parser.add_argument("--squad-questions", type=int, default=500)
    parser.add_argument("--squad-docs", type=int, default=0, help="0 = all 2,067 paragraphs")
    parser.add_argument("--scifact-docs", type=int, default=2000, help="0 = all 5,183")
    args = parser.parse_args()

    loaders = {
        "squad": lambda: load_squad(args.squad_questions, args.squad_docs),
        "scifact": lambda: load_scifact(args.scifact_docs),
    }
    datasets = [loaders[name]() for name in args.datasets.split(",")]
    for ds in datasets:
        print(f"{ds.name}: {len(ds.docs):,} documents, {len(ds.queries):,} questions")

    results_path = OUT_DIR / "embedding_results.json"
    rows = json.loads(results_path.read_text())["rows"] if results_path.exists() else []
    for model_name in args.models.split(","):
        print(f"\n=== {model_name} ===")
        started = time.perf_counter()
        model = MODELS[model_name]()
        load_s = time.perf_counter() - started
        for ds in datasets:
            stem = CACHE_DIR / f"{ds.name}-{len(ds.docs)}__{model_name}"
            docs, doc_s, was_cached = cached(stem.with_name(stem.name + "__docs.npy"),
                                             lambda: model.embed_docs(ds.docs))
            queries, _, _ = cached(stem.with_name(stem.name + "__queries.npy"),
                                   lambda: model.embed_queries(ds.queries, ds))
            median_ms, p95_ms = query_latency(model, ds, stem.with_name(stem.name + "__latency.json"))
            row = {
                "dataset": ds.name,
                "model": model_name,
                "where": model.where,
                "dimensions": int(docs.shape[1]),
                "documents": len(ds.docs),
                "questions": len(ds.queries),
                **score(ds, docs, queries),
                "doc_seconds": doc_s,
                "docs_per_second": len(ds.docs) / doc_s,
                "query_median_ms": median_ms,
                "query_p95_ms": p95_ms,
                "load_seconds": load_s,
            }
            rows = [r for r in rows if not (r["dataset"] == ds.name and r["model"] == model_name)]
            rows.append(row)
            print(
                f"  {ds.name:8} hit@1 {row['hit_at_1']:.3f}  recall@5 {row['recall_at_5']:.3f}  "
                f"nDCG@10 {row['ndcg_at_10']:.3f}  MRR@10 {row['mrr_at_10']:.3f}  |  "
                f"{row['docs_per_second']:.1f} docs/s ({doc_s / 60:.1f} min"
                f"{', cached' if was_cached else ''})  query {median_ms:.0f} ms (p95 {p95_ms:.0f})"
            )
        del model
        save(rows, results_path)


def save(rows: list[dict], results_path: Path) -> None:
    OUT_DIR.mkdir(exist_ok=True)
    results_path.write_text(json.dumps({"rows": rows}, indent=2), encoding="utf-8")
    lines = [
        "| Dataset | Model | Runs on | Dims | Hit@1 | Recall@5 | nDCG@10 | MRR@10 | Docs/s | Embed all docs | Query ms (median / p95) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sorted(rows, key=lambda r: (r["dataset"], r["model"])):
        lines.append(
            f"| {r['dataset']} | {r['model']} | {r['where']} | {r['dimensions']} | {r['hit_at_1']:.3f} | "
            f"{r['recall_at_5']:.3f} | {r['ndcg_at_10']:.3f} | {r['mrr_at_10']:.3f} | "
            f"{r['docs_per_second']:.1f} | {r['doc_seconds'] / 60:.1f} min | "
            f"{r['query_median_ms']:.0f} / {r['query_p95_ms']:.0f} |"
        )
    (OUT_DIR / "embedding_results.md").write_text(
        "# Embedding models: Gemini vs Harrier\n\n" + "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"\nSaved {results_path} and embedding_results.md")


if __name__ == "__main__":
    main()
