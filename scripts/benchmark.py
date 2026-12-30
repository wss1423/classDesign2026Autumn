"""Compare a readable scalar baseline with the optimized pairwise implementation."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from title_sim.logging_config import configure_logging  # noqa: E402
from title_sim.preprocess import TextProcessor, tokens_to_document  # noqa: E402
from title_sim.similarities import (  # noqa: E402
    cosine_dense_naive,
    cosine_matrix_sparse,
    edit_similarity_from_distance,
    levenshtein_distance_fast,
    levenshtein_distance_naive,
    pair_indices,
)

LOGGER = logging.getLogger("title_sim.benchmark")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5, help="Repeated timings for the optimized version.")
    parser.add_argument("--sample", type=int, default=0, help="Optional prefix size for a quick diagnostic run.")
    args = parser.parse_args()
    configure_logging(log_file=ROOT / "logs" / "benchmark.log")

    with (ROOT / "data" / "processed" / "titles.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if args.sample:
        rows = rows[: args.sample]
    processor = TextProcessor.from_files(ROOT / "config" / "stopwords_zh_base.txt", ROOT / "config" / "stopwords_domain.txt")
    processed = [processor.process(row["raw_title"]) for row in rows]
    documents = [tokens_to_document(item.tokens) for item in processed]
    texts = [item.normalized_text for item in processed]

    vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", lowercase=False, norm="l2")
    matrix = vectorizer.fit_transform(documents).tocsr()
    dense = matrix.toarray()
    idx_a, idx_b = pair_indices(len(rows))
    pairs = len(idx_a)
    LOGGER.info("benchmark_start titles=%d pairs=%d dimensions=%d repeats=%d sample=%d", len(rows), pairs, matrix.shape[1], args.repeats, args.sample)

    baseline_cosine = np.empty(pairs, dtype=np.float64)
    started = time.perf_counter()
    for position, (i, j) in enumerate(zip(idx_a.tolist(), idx_b.tolist())):
        baseline_cosine[position] = cosine_dense_naive(dense[i], dense[j])
    baseline_cosine_ms = (time.perf_counter() - started) * 1000
    LOGGER.info("baseline_cosine_done elapsed_ms=%.1f", baseline_cosine_ms)

    baseline_distance = np.empty(pairs, dtype=np.int32)
    baseline_edit = np.empty(pairs, dtype=np.float64)
    started = time.perf_counter()
    for position, (i, j) in enumerate(zip(idx_a.tolist(), idx_b.tolist())):
        distance = levenshtein_distance_naive(texts[i], texts[j])
        baseline_distance[position] = distance
        baseline_edit[position] = edit_similarity_from_distance(distance, texts[i], texts[j])
    baseline_edit_ms = (time.perf_counter() - started) * 1000
    baseline_total_ms = baseline_cosine_ms + baseline_edit_ms
    LOGGER.info("baseline_edit_done elapsed_ms=%.1f baseline_total_ms=%.1f", baseline_edit_ms, baseline_total_ms)

    runs = []
    for repeat in range(1, args.repeats + 1):
        started = time.perf_counter()
        fast_matrix = cosine_matrix_sparse(matrix)
        fast_cosine = fast_matrix[idx_a, idx_b]
        cosine_ms = (time.perf_counter() - started) * 1000
        started = time.perf_counter()
        fast_distance = np.empty(pairs, dtype=np.int32)
        fast_edit = np.empty(pairs, dtype=np.float64)
        for position, (i, j) in enumerate(zip(idx_a.tolist(), idx_b.tolist())):
            distance = levenshtein_distance_fast(texts[i], texts[j])
            fast_distance[position] = distance
            fast_edit[position] = edit_similarity_from_distance(distance, texts[i], texts[j])
        edit_ms = (time.perf_counter() - started) * 1000
        run = {"repeat": repeat, "cosine_ms": round(cosine_ms, 3), "edit_ms": round(edit_ms, 3), "total_ms": round(cosine_ms + edit_ms, 3)}
        runs.append(run)
        LOGGER.info("optimized_run repeat=%d cosine_ms=%.3f edit_ms=%.3f total_ms=%.3f", repeat, cosine_ms, edit_ms, cosine_ms + edit_ms)
        max_cosine_diff = float(np.max(np.abs(baseline_cosine - fast_cosine)))
        edit_mismatches = int(np.count_nonzero(baseline_distance != fast_distance))
        max_edit_diff = float(np.max(np.abs(baseline_edit - fast_edit)))

    optimized_cosine_ms = statistics.median(run["cosine_ms"] for run in runs)
    optimized_edit_ms = statistics.median(run["edit_ms"] for run in runs)
    optimized_total_ms = statistics.median(run["total_ms"] for run in runs)
    result = {
        "title_count": len(rows),
        "pair_count": pairs,
        "vector_dimensions": int(matrix.shape[1]),
        "baseline_note": "Readable Python scalar loops; one full timing run.",
        "optimized_note": f"Sparse matrix product and RapidFuzz bit-parallel edit distance; median of {args.repeats} runs.",
        "baseline": {
            "cosine_ms": round(baseline_cosine_ms, 3),
            "edit_ms": round(baseline_edit_ms, 3),
            "total_ms": round(baseline_total_ms, 3),
        },
        "optimized": {
            "cosine_ms": round(optimized_cosine_ms, 3),
            "edit_ms": round(optimized_edit_ms, 3),
            "total_ms": round(optimized_total_ms, 3),
            "runs": runs,
        },
        "speedup": {
            "cosine": round(baseline_cosine_ms / optimized_cosine_ms, 1) if optimized_cosine_ms > 0 else None,
            "edit": round(baseline_edit_ms / optimized_edit_ms, 1) if optimized_edit_ms > 0 else None,
            "total": round(baseline_total_ms / optimized_total_ms, 1) if optimized_total_ms > 0 else None,
        },
        "correctness": {
            "max_abs_cosine_difference": max_cosine_diff,
            "edit_distance_mismatch_count": edit_mismatches,
            "max_abs_edit_similarity_difference": max_edit_diff,
            "passed": max_cosine_diff < 1e-10 and edit_mismatches == 0 and max_edit_diff < 1e-12,
        },
        "scope_note": "Only pairwise scoring stages are timed. Data loading, preprocessing and one shared TF-IDF fit are outside both timings.",
    }
    if not args.sample:
        result_dir = ROOT / "data" / "results"
        result_dir.mkdir(parents=True, exist_ok=True)
        (result_dir / "benchmark.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    LOGGER.info("benchmark_complete correctness_passed=%s speedup_total=%.1fx", result["correctness"]["passed"], result["speedup"]["total"])
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
