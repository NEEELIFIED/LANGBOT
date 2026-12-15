"""Compare FAISS vector search methods: accuracy, speed, build time and size.

Every method searches the same vectors with the same queries, and is compared
with Flat (exact search) to see how many of the true nearest chunks it finds.

    python benchmark/rag_benchmark.py           # 10k and 99k arXiv abstracts
    python rag_benchmark.py --sizes 20000       # one size only
    python rag_benchmark.py --source library    # your uploaded documents

Data (--source arxiv, the default): 100,000 real arXiv paper abstracts,
already embedded as 768-dimensional vectors (InstructorXL), from the Qdrant
dataset on Hugging Face. Same size of vector as the chatbot's Gemini
embeddings, and paragraph-length text like a document chunk. The two files
(about 370 MB) are downloaded once into benchmark/data.

Queries: 1,000 more vectors, held out of the collection, are used as questions
(so the full run uses 99,000 + 1,000 = all 100,000).

Measured for every method and setting:
    recall@1/5/10  Share of the exact top 1/5/10 chunks the method also found.
                   1.0 means it always finds the same chunks as Flat. The
                   chatbot sends the top 5 to Gemini, so recall@5 matters most.
    latency        Time for one question, on one CPU core, like one chatbot
                   user asking: mean, median (p50) and slowest 5% (p95), in ms.
    batch QPS      Questions per second when all are sent at once on all cores.
    build          Seconds to train and fill the index.
    size           Index size in MB (Flat stores every vector in full).

Results go to benchmark/results.csv, benchmark/results.json and
benchmark/results.md.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

import faiss
import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).parent
OUT_DIR = HERE  # This folder: scripts, results, and the data/ and cache/ they download
DATA_DIR = OUT_DIR / "data"
DATASET_URL = (
    "https://huggingface.co/datasets/Qdrant/arxiv-abstracts-instructorxl-embeddings"
    "/resolve/main/data/part-{part:02d}-arxiv-abstracts-instructorxl.parquet"
)
ROWS_PER_PART = 50_000
QUERIES = 1_000
K = 10  # Neighbours retrieved per query (recall is reported at 1, 5 and 10)


@dataclass
class Method:
    name: str  # Shown in the results
    family: str  # Flat, IVF, HNSW, PQ or Mixture
    factory: str  # faiss.index_factory string
    settings: list[str]  # Search settings to try, slowest-but-most-accurate last
    about: str


def methods(n: int, dimensions: int) -> list[Method]:
    """The methods to compare, sized for a collection of n vectors."""
    # IVF clusters: about 4 x sqrt(n), rounded down to a power of two
    lists = 2 ** int(math.log2(4 * math.sqrt(n)))
    pq_m = dimensions // 8  # PQ: 8 numbers per sub-vector, 1 byte each -> 96 bytes for 768
    # "np" = no polysemous training: an optional extra step that index_factory
    # turns on for PQ by default. Plain PQ search never uses it, and it makes
    # training about 30 times slower.
    pq_code = f"PQ{pq_m}np"
    return [
        Method("Flat", "Flat", "Flat", [""],
               "Compares the query with every vector. Exact: the baseline."),
        Method("IVF", "IVF", f"IVF{lists},Flat",
               ["nprobe=1", "nprobe=4", "nprobe=16", "nprobe=64"],
               f"Splits the vectors into {lists} clusters and searches only the "
               "nprobe clusters nearest the query."),
        Method("HNSW", "HNSW", "HNSW32",
               ["efSearch=16", "efSearch=32", "efSearch=64", "efSearch=128", "efSearch=256"],
               "A graph linking each vector to 32 neighbours, walked towards the "
               "query. efSearch is how many candidates it keeps while walking."),
        Method("PQ", "PQ", pq_code, [""],
               f"Compresses each vector to {pq_m} bytes (from {dimensions * 4}) and "
               "compares the query with every compressed vector."),
        Method("IVF-PQ", "Mixture", f"IVF{lists},{pq_code}",
               ["nprobe=4", "nprobe=16", "nprobe=64"],
               "IVF clusters holding PQ-compressed vectors: fast and small."),
        Method("IVF-PQ + re-rank", "Mixture", f"IVF{lists},{pq_code},RFlat",
               ["nprobe=16,k_factor_rf=4", "nprobe=64,k_factor_rf=8"],
               "IVF-PQ finds k_factor x more candidates, then re-scores them "
               "with the full vectors. Accurate, but stores the full vectors too."),
        Method("HNSW-SQ8", "Mixture", "HNSW32_SQ8", ["efSearch=64", "efSearch=128"],
               "HNSW over vectors stored as 1 byte per number (4x smaller)."),
        Method("HNSW-PQ", "Mixture", f"HNSW32_{pq_code}", ["efSearch=64", "efSearch=128"],
               "HNSW over PQ-compressed vectors."),
    ]


@dataclass
class Row:
    size: int
    method: str
    family: str
    factory: str
    setting: str
    recall_at_1: float
    recall_at_5: float
    recall_at_10: float
    latency_mean_ms: float
    latency_p50_ms: float
    latency_p95_ms: float
    batch_qps: float
    build_s: float
    size_mb: float


# ---------- Data ----------


def load_arxiv(count: int) -> np.ndarray:
    parts = math.ceil(count / ROWS_PER_PART)
    arrays = []
    for part in range(parts):
        path = DATA_DIR / f"arxiv-part-{part:02d}.parquet"
        if not path.exists():
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            print(f"Downloading part {part} of the arXiv embeddings (about 185 MB)…")
            urllib.request.urlretrieve(DATASET_URL.format(part=part), path)
        column = pq.read_table(path, columns=["vector"]).column("vector").combine_chunks()
        flat = column.values.to_numpy(zero_copy_only=False).astype("float32")
        arrays.append(flat.reshape(len(column), -1))
    return np.concatenate(arrays)[:count]


def load_library() -> np.ndarray:
    sys.path.insert(0, str(HERE.parent / "app"))  # The app's modules
    import rag_store

    _, vectors = rag_store.load_vectors()
    return vectors


def split_queries(vectors: np.ndarray, count: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Hold some vectors out of the collection to use as queries."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(vectors))
    count = min(count, max(1, len(vectors) // 10))
    queries = np.ascontiguousarray(vectors[order[:count]])
    base = np.ascontiguousarray(vectors[order[count:]])
    faiss.normalize_L2(queries)  # Unit length: inner product = cosine similarity
    faiss.normalize_L2(base)
    return base, queries


# ---------- Measuring ----------


def recall(found: np.ndarray, truth: np.ndarray, k: int) -> float:
    hits = sum(len(set(f[:k]) & set(t[:k])) for f, t in zip(found, truth))
    return hits / (k * len(truth))


def time_single_queries(index: faiss.Index, queries: np.ndarray) -> np.ndarray:
    """Milliseconds per query, one query at a time on one core."""
    faiss.omp_set_num_threads(1)
    try:
        for q in queries[:20]:  # Warm up caches
            index.search(q[None], K)
        times = np.empty(len(queries))
        for i, q in enumerate(queries):
            started = time.perf_counter()
            index.search(q[None], K)
            times[i] = (time.perf_counter() - started) * 1000
        return times
    finally:
        faiss.omp_set_num_threads(THREADS)


def run(size_label: int, base: np.ndarray, queries: np.ndarray) -> list[Row]:
    n, dimensions = base.shape
    print(f"\n=== {n:,} vectors, {len(queries):,} queries, {dimensions} dimensions ===")

    exact = faiss.IndexFlatIP(dimensions)
    exact.add(base)
    _, truth = exact.search(queries, K)
    del exact

    rows: list[Row] = []
    for method in methods(n, dimensions):
        started = time.perf_counter()
        try:
            index = faiss.index_factory(dimensions, method.factory, faiss.METRIC_INNER_PRODUCT)
            if not index.is_trained:
                index.train(base)
            index.add(base)
        except RuntimeError as exc:
            print(f"  {method.name:18} skipped: {str(exc).splitlines()[0][:80]}")
            continue
        build_s = time.perf_counter() - started
        size_mb = faiss.serialize_index(index).nbytes / 1e6

        for setting in method.settings:
            if setting:
                faiss.ParameterSpace().set_index_parameters(index, setting)
            started = time.perf_counter()
            _, found = index.search(queries, K)
            batch_qps = len(queries) / (time.perf_counter() - started)
            latency = time_single_queries(index, queries)
            row = Row(
                size=size_label,
                method=method.name,
                family=method.family,
                factory=method.factory,
                setting=setting or "-",
                recall_at_1=recall(found, truth, 1),
                recall_at_5=recall(found, truth, 5),
                recall_at_10=recall(found, truth, 10),
                latency_mean_ms=float(latency.mean()),
                latency_p50_ms=float(np.percentile(latency, 50)),
                latency_p95_ms=float(np.percentile(latency, 95)),
                batch_qps=batch_qps,
                build_s=build_s,
                size_mb=size_mb,
            )
            rows.append(row)
            print(
                f"  {method.name:18} {row.setting:24} recall@5 {row.recall_at_5:.3f}  "
                f"recall@10 {row.recall_at_10:.3f}  {row.latency_mean_ms:7.3f} ms  "
                f"p95 {row.latency_p95_ms:7.3f} ms  build {build_s:6.1f} s  {size_mb:7.1f} MB"
            )
        del index
    return rows


# ---------- Output ----------


def markdown_table(rows: list[Row]) -> str:
    lines = [
        "| Vectors | Method | Setting | Recall@1 | Recall@5 | Recall@10 | Mean ms | p95 ms | Batch QPS | Build s | Size MB |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    lines += [
        f"| {r.size:,} | {r.method} | {r.setting} | {r.recall_at_1:.3f} | {r.recall_at_5:.3f} | "
        f"{r.recall_at_10:.3f} | {r.latency_mean_ms:.3f} | {r.latency_p95_ms:.3f} | "
        f"{r.batch_qps:,.0f} | {r.build_s:.1f} | {r.size_mb:.1f} |"
        for r in rows
    ]
    return "\n".join(lines)


def save(rows: list[Row], info: dict) -> None:
    OUT_DIR.mkdir(exist_ok=True)
    fields = list(asdict(rows[0]))
    csv = [",".join(fields)] + [
        ",".join(f'"{v}"' if isinstance(v, str) else f"{v:.6g}" if isinstance(v, float) else str(v)
                 for v in asdict(r).values())
        for r in rows
    ]
    (OUT_DIR / "results.csv").write_text("\n".join(csv) + "\n", encoding="utf-8")
    (OUT_DIR / "results.json").write_text(
        json.dumps({"info": info, "rows": [asdict(r) for r in rows]}, indent=2), encoding="utf-8"
    )
    (OUT_DIR / "results.md").write_text(
        f"# FAISS benchmark\n\n{info['summary']}\n\n{markdown_table(rows)}\n", encoding="utf-8"
    )
    print(f"\nSaved {OUT_DIR / 'results.csv'}, results.json and results.md")


THREADS = faiss.omp_get_max_threads()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--source", choices=["arxiv", "library"], default="arxiv")
    parser.add_argument("--sizes", default="10000,99000",
                        help="Collection sizes to test, comma separated (arxiv only)")
    parser.add_argument("--queries", type=int, default=QUERIES)
    args = parser.parse_args()

    if args.source == "library":
        vectors = load_library()
        if len(vectors) < 100:
            raise SystemExit(f"The library has {len(vectors)} chunks; upload more documents first.")
        sizes = [len(vectors)]
    else:
        sizes = [int(s) for s in args.sizes.split(",")]
        vectors = load_arxiv(max(sizes) + args.queries)

    started = time.perf_counter()
    rows: list[Row] = []
    for size in sizes:
        # The first `size` vectors are the collection; queries come from it too
        base, queries = split_queries(vectors[: size + args.queries], args.queries)
        rows += run(size, base, queries)

    info = {
        "source": args.source,
        "sizes": sizes,
        "queries": int(min(args.queries, max(1, len(vectors) // 10))),
        "dimensions": int(vectors.shape[1]),
        "k": K,
        "threads": THREADS,
        "faiss": faiss.__version__,
        "minutes": round((time.perf_counter() - started) / 60, 1),
        "summary": (
            f"Source: {args.source}. Collection sizes: {', '.join(f'{s:,}' for s in sizes)}. "
            f"{vectors.shape[1]} dimensions, cosine similarity. Latency is one query at a "
            f"time on one CPU core; batch QPS uses all {THREADS} cores. FAISS {faiss.__version__}."
        ),
    }
    save(rows, info)


if __name__ == "__main__":
    main()
