"""Sample and score a title-only review, and compare costs at several lengths."""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
import time
from collections import Counter
from itertools import combinations, islice
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from train import read_titles

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from title_sim.preprocess import normalize_for_edit  # noqa: E402
from title_sim.similarities import (  # noqa: E402
    character_bigrams, jaccard_similarity, levenshtein_distance_fast, levenshtein_distance_naive,
)

RESULTS = ROOT / "data/results"
LABELS = ROOT / "data/processed/title_pair_review.csv"
METRICS = ("cosine", "edit", "jaccard")
QUANTILES = (0.95, 0.975, 0.99, 0.999)
REVIEW_LABELS = {"close", "related", "different"}


def load_pairs():
    titles = {row["title_id"]: row["raw_title"] for row in read_titles(ROOT / "data/processed/titles.csv")}
    grams = {key: character_bigrams(normalize_for_edit(title)) for key, title in titles.items()}
    keys, scores = [], []
    for row in read_titles(RESULTS / "pairwise_similarities.csv"):
        a, b = row["title_id_a"], row["title_id_b"]
        keys.append((a, b))
        scores.append((float(row["cosine_similarity"]), float(row["edit_similarity"]), jaccard_similarity(grams[a], grams[b])))
    return titles, keys, np.asarray(scores)


def select_pairs(scores, thresholds):
    rng = np.random.default_rng(42)
    selected = {}
    for level in reversed(range(len(QUANTILES))):
        for metric, name in enumerate(METRICS):
            in_band = scores[:, metric] >= thresholds[level, metric]
            if level + 1 < len(QUANTILES):
                in_band &= scores[:, metric] < thresholds[level + 1, metric]
            pool = [int(index) for index in np.flatnonzero(in_band) if index not in selected]
            for index in rng.choice(pool, 4, replace=False):
                selected[int(index)] = f"{name}@{QUANTILES[level]:g}"
    low = [int(index) for index in np.flatnonzero((scores <= thresholds[0]).all(axis=1)) if index not in selected]
    for index in rng.choice(low, 4, replace=False):
        selected[int(index)] = "all_at_or_below_95"
    for metric, name in enumerate(METRICS):
        candidates = np.argsort(-scores[:, metric], kind="stable")
        anchors = islice((int(index) for index in candidates if index not in selected), 3)
        for index in anchors:
            selected[index] = f"anchor_{name}"
    return dict(sorted(selected.items()))


def length_benchmark(titles):
    rng = random.Random(42)
    alphabet = sorted(set("".join(titles.values())))
    alphabet = [char for char in alphabet if "\u3400" <= char <= "\u9fff"]
    result = []

    def median_microseconds(operation, pairs, repeats):
        runs = []
        for _ in range(5):
            start = time.perf_counter_ns()
            for _ in range(repeats):
                for left, right in pairs:
                    operation(left, right)
            runs.append((time.perf_counter_ns() - start) / (repeats * len(pairs) * 1000))
        return round(statistics.median(runs), 3)

    for length in (24, 128, 512, 2048):
        pairs = []
        for _ in range(16):
            left = rng.choices(alphabet, k=length)
            right = left.copy()
            for index in rng.sample(range(length), max(1, length // 10)):
                right[index] = rng.choice(alphabet)
            pairs.append(("".join(left), "".join(right)))
        cached = [(character_bigrams(a), character_bigrams(b)) for a, b in pairs]
        result.append({
            "length": length,
            "python_dp_us": (median_microseconds(levenshtein_distance_naive, list(islice(pairs, 4)), 1)
                             if length <= 512 else None),
            "rapidfuzz_us": median_microseconds(levenshtein_distance_fast, pairs, 50),
            "jaccard_cold_us": median_microseconds(
                lambda a, b: jaccard_similarity(character_bigrams(a), character_bigrams(b)), pairs, 10,
            ),
            "jaccard_cached_us": median_microseconds(jaccard_similarity, cached, 50),
        })
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-sheet", type=Path, help="Export selected titles without scores for annotation.")
    args = parser.parse_args()
    titles, keys, scores = load_pairs()
    thresholds = np.quantile(scores, QUANTILES, axis=0)
    selected = select_pairs(scores, thresholds)
    if args.review_sheet:
        with args.review_sheet.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("title_id_a", "title_id_b", "title_a", "title_b", "label", "reason"))
            writer.writerows((*keys[index], *(titles[key] for key in keys[index]), "", "") for index in selected)
        return

    annotated = read_titles(LABELS)
    labels = {(row["title_id_a"], row["title_id_b"]): row["label"] for row in annotated}
    if (len(annotated) != len(selected) or set(labels) != {keys[index] for index in selected}
            or any(row["label"] not in REVIEW_LABELS or not row["reason"].strip() for row in annotated)):
        raise ValueError("Annotations must cover each sampled pair exactly once, with a valid label and reason")

    script_order = list(selected)
    reviewed = {
        "label_counts": dict(Counter(labels.values())),
        "stratified_label_counts": dict(Counter(labels[keys[i]] for i in selected if not selected[i].startswith("anchor_"))),
        "sampling_seed": 42,
        "sampled_pairs": [{"pair": keys[index], "stratum": selected[index]} for index in script_order],
    }
    metrics = {}
    for column, metric in enumerate(METRICS):
        values = scores[:, column]
        bands = []
        for level, quantile in enumerate(QUANTILES):
            cutoff = round(float(thresholds[level, column]), 6)
            hits = Counter(labels[keys[index]] for index in script_order
                           if round(float(values[index]), 6) >= cutoff and not selected[index].startswith("anchor_"))
            bands.append({"quantile": quantile, "cutoff": cutoff, "review_labels_at_or_above": dict(hits)})
        metrics[metric] = {
            "mean": float(np.mean(values)), "max": float(np.max(values)), "nonzero": int(np.count_nonzero(values)),
            "threshold_candidates": bands,
        }
    ranked = np.argsort(-scores[:, 2], kind="stable")[:20]
    with (RESULTS / "top20_jaccard_pairs.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("title_id_a", "title_id_b", "title_a", "title_b", "cosine", "edit", "jaccard"))
        writer.writerows((*keys[index], *(titles[key] for key in keys[index]),
                          *(round(float(score), 6) for score in scores[index])) for index in ranked)
    result = {
        "pair_count": len(keys), "manual_review": reviewed, "metrics": metrics,
        "spearman": {f"{METRICS[a]}_vs_{METRICS[b]}": float(spearmanr(scores[:, a], scores[:, b]).statistic)
                     for a, b in combinations(range(len(METRICS)), 2)},
        "length_benchmark": length_benchmark(titles),
        "length_benchmark_definition": "Synthetic Chinese strings with equal lengths and roughly 10% substitutions. "
                                      "Median of five runs in microseconds per pair. Cached excludes set construction.",
    }
    (RESULTS / "similarity_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"labels": reviewed["label_counts"], "metrics": metrics}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
