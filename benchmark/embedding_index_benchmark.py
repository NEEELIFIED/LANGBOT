"""How much answer quality does IVF+PQ cost on real questions?

embedding_benchmark.py scores each embedding model with exact (Flat) search.
This script reuses the vectors it cached, builds IVF+PQ indexes from them, and
scores the same questions again against the same right answers, so the only
thing that changes is the index.

    IVF  splits the vectors into nlist groups and searches only the nprobe
         groups nearest the question (faster, can miss).
    PQ   squeezes each vector into m bytes (smaller, scores become approximate).
    +re-rank  takes 4x as many PQ candidates and re-scores them with the
         original vectors (IVF,PQ,RFlat), which wins back most of PQ's loss.

Run embedding_benchmark.py first so the vectors are cached. Then:

    python embedding_index_benchmark.py

Writes benchmark/embedding_index_results.json and .md.
"""

from __future__ import annotations

import json
import time

import faiss
import numpy as np

from embedding_benchmark import CACHE_DIR, OUT_DIR, TOP_K, Dataset, load_scifact, load_squad, score_found

NPROBES = (1, 4, 8)
RERANK_FACTOR = 4


def datasets() -> list[Dataset]:
    # The same three question sets embedding_benchmark.py used (fixed random seed)
    return [load_squad(500), load_squad(300, max_docs=600), load_scifact(2000)]


def nlist_for(n: int) -> int:
    # About sqrt(n) groups, with at least 39 training vectors per group
    return 16 if n < 1000 else 32


def single_query_ms(index: faiss.Index, queries: np.ndarray) -> float:
    """Mean milliseconds per question, one at a time on one thread, like the chatbot."""
    index.search(queries[:5], TOP_K)  # Warm up
    started = time.perf_counter()
    for row in range(len(queries)):
        index.search(queries[row : row + 1], TOP_K)
    return (time.perf_counter() - started) * 1000 / len(queries)


def run(ds: Dataset, model: str, docs: np.ndarray, queries: np.ndarray) -> list[dict]:
    n, d = docs.shape
    nlist = nlist_for(n)
    flat_top5: np.ndarray | None = None
    rows = []

    def measure(label: str, factory: str, params: dict[str, float]) -> None:
        nonlocal flat_top5
        index = faiss.index_factory(d, factory, faiss.METRIC_INNER_PRODUCT)
        started = time.perf_counter()
        index.train(docs)
        index.add(docs)
        build_s = time.perf_counter() - started
        space = faiss.ParameterSpace()
        for name, value in params.items():
            space.set_index_parameter(index, name, value)
        _, found = index.search(queries, TOP_K)
        if flat_top5 is None:
            flat_top5 = found[:, :5]
        same = np.mean([len(set(a) & set(b)) / 5 for a, b in zip(found[:, :5], flat_top5)])
        rows.append({
            "dataset": ds.name, "model": model, "dimensions": d, "documents": n,
            "questions": len(queries), "method": label, "factory": factory, "params": params,
            **score_found(ds, found),
            "same_top5_as_flat": float(same),
            "search_ms": single_query_ms(index, queries),
            "build_s": build_s,
            "bytes": len(faiss.serialize_index(index)),
        })

    measure("Flat (exact)", "Flat", {})
    for m in (d // 32, d // 16, d // 8):
        for nprobe in NPROBES:
            measure(f"IVF{nlist}-PQ{m} nprobe={nprobe}", f"IVF{nlist},PQ{m}np", {"nprobe": nprobe})
    m = d // 16
    for nprobe in NPROBES[1:]:
        measure(f"IVF{nlist}-PQ{m} +re-rank nprobe={nprobe}", f"IVF{nlist},PQ{m}np,RFlat",
                {"nprobe": nprobe, "k_factor_rf": RERANK_FACTOR})
    return rows


def main() -> None:
    faiss.omp_set_num_threads(1)
    rows = []
    for ds in datasets():
        for model in ("harrier-270m", "harrier-0.6b", "gemini"):
            stem = CACHE_DIR / f"{ds.name}-{len(ds.docs)}__{model}"
            doc_path = stem.with_name(stem.name + "__docs.npy")
            query_path = stem.with_name(stem.name + "__queries.npy")
            if not (doc_path.exists() and query_path.exists()):
                continue
            print(f"\n=== {ds.name} ({len(ds.docs):,} docs, {len(ds.queries)} questions) · {model} ===")
            for row in run(ds, model, np.load(doc_path), np.load(query_path)):
                rows.append(row)
                print(f"  {row['method']:34} hit@1 {row['hit_at_1']:.3f}  recall@5 {row['recall_at_5']:.3f}  "
                      f"nDCG@10 {row['ndcg_at_10']:.3f}  same-as-Flat {row['same_top5_as_flat']:.2f}  "
                      f"{row['search_ms']:.3f} ms  {row['bytes'] / 1024:,.0f} KB")
    save(rows)


def save(rows: list[dict]) -> None:
    (OUT_DIR / "embedding_index_results.json").write_text(json.dumps({"rows": rows}, indent=2), encoding="utf-8")
    lines = [
        "# IVF+PQ vs exact search on real questions",
        "",
        "Same embeddings and right answers as embedding_results.md; only the index changes.",
        "*Same top 5* = share of Flat's top 5 the index also returned. Search time is one question",
        "on one CPU thread, after the question is embedded.",
        "",
    ]
    for key in dict.fromkeys((r["dataset"], r["model"]) for r in rows):
        group = [r for r in rows if (r["dataset"], r["model"]) == key]
        first = group[0]
        lines += [
            f"## {key[0]} · {key[1]} ({first['documents']:,} docs, {first['dimensions']} dims, "
            f"{first['questions']} questions)",
            "",
            "| Method | Hit@1 | Recall@5 | nDCG@10 | Same top 5 | Search ms | Size |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        lines += [
            f"| {r['method']} | {r['hit_at_1']:.3f} | {r['recall_at_5']:.3f} | {r['ndcg_at_10']:.3f} | "
            f"{r['same_top5_as_flat']:.2f} | {r['search_ms']:.3f} | {r['bytes'] / 1024:,.0f} KB |"
            for r in group
        ]
        lines.append("")
    (OUT_DIR / "embedding_index_results.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved {OUT_DIR / 'embedding_index_results.md'}")


if __name__ == "__main__":
    main()
