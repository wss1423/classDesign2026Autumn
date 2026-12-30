"""Compare word and character TF-IDF K-means on the same titles in each corpus."""

from __future__ import annotations

import csv
import json
import math
import sys
import time
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
from opencc import OpenCC
from sklearn import __version__ as sklearn_version
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, silhouette_score
from sklearn.metrics.pairwise import euclidean_distances
from threadpoolctl import threadpool_limits

from train import read_titles

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from title_sim.preprocess import TextProcessor, normalize_for_edit, tokens_to_document  # noqa: E402

RESULTS = ROOT / "data/results"
SEEDS = (42, 7, 19, 73, 109)
KS = range(2, 11)
N_INIT = 20
MAX_SHARE = 0.75


def centroids_and_scores(matrix, labels):
    """Use sparse title rows for CH and DB while keeping only centroids dense."""
    clusters = [matrix[labels == label] for label in np.unique(labels)]
    centers = np.vstack([np.asarray(cluster.mean(axis=0)).ravel() for cluster in clusters])
    distances = [euclidean_distances(cluster, center[None, :]).ravel()
                 for cluster, center in zip(clusters, centers)]
    sizes = np.array([cluster.shape[0] for cluster in clusters])
    within = sum(np.dot(distance, distance) for distance in distances)
    delta = centers - np.average(centers, axis=0, weights=sizes)
    between = np.sum(sizes * np.einsum("ij,ij->i", delta, delta))
    ch = between * (matrix.shape[0] - len(sizes)) / (within * (len(sizes) - 1)) if within else 1.0
    radii = np.array([np.mean(distance) for distance in distances])
    separation = euclidean_distances(centers)
    separation[separation == 0] = np.inf
    db = np.max((radii[:, None] + radii[None, :]) / separation, axis=1).mean()
    return centers, float(ch), float(db)


def evaluate(matrix, k, distances, sources):
    started = time.perf_counter()
    models = [KMeans(n_clusters=k, random_state=seed, n_init=N_INIT).fit(matrix) for seed in SEEDS]
    labels = models[0].labels_
    sizes = np.bincount(labels, minlength=k)
    if np.any(sizes == 0):
        raise ValueError(f"K={k} produced an empty cluster")
    centers, ch, db = centroids_and_scores(matrix, labels)
    stability = [adjusted_rand_score(a.labels_, b.labels_) for a, b in combinations(models, 2)]
    return {
        "k": k, "inertia": float(models[0].inertia_),
        "silhouette": float(silhouette_score(distances, labels, metric="precomputed")),
        "calinski_harabasz": ch, "davies_bouldin": db,
        "min_cluster_size": int(sizes.min()), "max_cluster_share": float(sizes.max() / len(labels)),
        "stability_mean_ari": float(np.mean(stability)), "stability_min_ari": float(min(stability)),
        "provider_ami": float(adjusted_mutual_info_score(sources, labels)),
        "elapsed_seconds_all_seeds": round(time.perf_counter() - started, 3),
    }, labels, centers


def run_representation(rows, documents, vectorizer):
    matrix = vectorizer.fit_transform(documents).tocsr()
    if np.any(np.diff(matrix.indptr) == 0):
        raise ValueError("A title has no features. Review corpus/preprocessing before comparing models.")
    distances = euclidean_distances(matrix)
    sources = [row["provider"] for row in rows]
    minimum = max(8, math.ceil(0.02 * len(rows)))
    runs = [evaluate(matrix, k, distances, sources) for k in KS]
    metrics, labels, centers = zip(*runs)
    for item in metrics:
        item["eligible"] = item["min_cluster_size"] >= minimum and item["max_cluster_share"] <= MAX_SHARE
    for previous, current in zip(metrics, metrics[1:]):
        current["inertia_reduction_from_previous"] = (previous["inertia"] - current["inertia"]) / previous["inertia"]
    metrics[0]["inertia_reduction_from_previous"] = None
    eligible = [index for index, item in enumerate(metrics) if item["eligible"]]
    best = max(eligible or range(len(metrics)), key=lambda index: (
        metrics[index]["silhouette"], metrics[index]["stability_mean_ari"], -metrics[index]["k"],
    ))
    features = vectorizer.get_feature_names_out()
    labels_best = labels[best]
    summaries = []
    for cluster, center in enumerate(centers[best]):
        indices = np.flatnonzero(labels_best == cluster)
        order = np.argsort(euclidean_distances(matrix[indices], center[None, :]).ravel(), kind="stable")
        terms = np.argsort(-center, kind="stable")[:8]
        summaries.append({
            "id": cluster, "size": len(indices),
            "by_provider": dict(Counter(sources[index] for index in indices)),
            "top_features": [str(features[index]) for index in terms if center[index] > 0],
            "representatives": [rows[indices[index]]["id"] for index in order[:3]],
        })
    return {
        "dimensions": matrix.shape[1], "nnz": int(matrix.nnz),
        "selected": metrics[best], "any_eligible": bool(eligible), "minimum_cluster_size": minimum,
        "candidates": metrics, "clusters": summaries,
    }, labels_best


def main() -> None:
    baseline = [dict(row, id=row["title_id"], provider="OpenAlex", discipline="")
                for row in read_titles(ROOT / "data/processed/titles.csv")]
    supplement = [dict(row, id=f"N{index:04d}", provider="NDLTD")
                  for index, row in enumerate(read_titles(ROOT / "data/raw/ndltd_sample.csv"), 1)]
    processor = TextProcessor.from_files(ROOT / "config/stopwords_zh_base.txt", ROOT / "config/stopwords_domain.txt")
    converter = OpenCC("t2s")
    result = {
        "protocol": {
            "scikit_learn_version": sklearn_version, "seeds": SEEDS, "k_values": list(KS), "n_init_per_seed": N_INIT,
            "max_cluster_share": MAX_SHARE,
            "selection": "Eligible if min size >= max(8, ceil(2% of titles)) and max share <= 75%. "
                         "Maximize Euclidean silhouette, then mean seed ARI, then prefer smaller K. "
                         "If no K is eligible, keep the best silhouette as a flagged diagnostic.",
            "comparison": "L2-normalized TF-IDF. OpenCC t2s on both pipelines for expanded corpus only. "
                          "Word unigrams use jieba and stopwords. Character 2–3 grams use normalized alphanumeric text.",
        },
        "corpora": {},
    }
    assignments = []
    with threadpool_limits(limits=1):
        for name, rows in (("original", baseline), ("expanded", baseline + supplement)):
            texts = [converter.convert(row["raw_title"]) if name == "expanded" else row["raw_title"] for row in rows]
            corpus = {"title_count": len(rows), "by_provider": dict(Counter(row["provider"] for row in rows))}
            word_docs = [tokens_to_document(processor.process(text).tokens) for text in texts]
            char_docs = [normalize_for_edit(text) for text in texts]
            corpus["word"], word_labels = run_representation(
                rows, word_docs, TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", lowercase=False),
            )
            corpus["character"], char_labels = run_representation(
                rows, char_docs, TfidfVectorizer(analyzer="char", ngram_range=(2, 3), lowercase=False),
            )
            corpus["cross_representation_ari"] = float(adjusted_rand_score(word_labels, char_labels))
            result["corpora"][name] = corpus
            for row, word, char in zip(rows, word_labels, char_labels):
                assignments.append((name, row["id"], row["provider"], row["discipline"], row["raw_title"], word, char))
            print(name, {key: corpus[key]["selected"] for key in ("word", "character")}, flush=True)

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "clustering_comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (RESULTS / "clustering_assignments.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("corpus", "id", "provider", "discipline", "raw_title", "word_cluster", "char_cluster"))
        writer.writerows(assignments)


if __name__ == "__main__":
    main()
