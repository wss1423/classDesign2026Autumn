"""Fit TF-IDF and K-means, compute all title-pair similarities, and save model v1."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from title_sim.logging_config import configure_logging  # noqa: E402
from title_sim.preprocess import TextProcessor, tokens_to_document  # noqa: E402
from title_sim.similarities import (  # noqa: E402
    cosine_matrix_sparse,
    edit_similarity_from_distance,
    levenshtein_distance_fast,
    pair_indices,
)

LOGGER = logging.getLogger("title_sim.train")


def read_titles(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def choose_k(metrics: list[dict], min_cluster_size: int) -> int:
    """Highest silhouette in 4..10, excluding degenerate solutions with tiny clusters."""
    eligible = [item for item in metrics if 4 <= item["k"] <= 10 and item["min_cluster_size"] >= min_cluster_size]
    if not eligible:
        eligible = [item for item in metrics if 4 <= item["k"] <= 10]
    return int(max(eligible, key=lambda item: item["silhouette"])["k"])


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default="v1")
    parser.add_argument("--k", type=int, default=0, help="Fixed K; 0 selects via elbow/silhouette evidence.")
    args = parser.parse_args()

    configure_logging(log_file=ROOT / "logs" / "train.log")
    model_dir = ROOT / "models" / args.version
    results_dir = ROOT / "data" / "results"
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    rows = read_titles(ROOT / "data" / "processed" / "titles.csv")
    if not rows:
        raise RuntimeError("No processed titles found. Run scripts/prepare_data.py first.")
    processor = TextProcessor.from_files(
        ROOT / "config" / "stopwords_zh_base.txt", ROOT / "config" / "stopwords_domain.txt"
    )
    processed = [processor.process(row["raw_title"]) for row in rows]
    documents = [tokens_to_document(item.tokens) for item in processed]
    empty_docs = sum(not item.tokens for item in processed)
    LOGGER.info("preprocessing_done titles=%d empty_token_docs=%d elapsed_ms=%.1f", len(rows), empty_docs, (time.perf_counter() - started) * 1000)

    vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", lowercase=False, norm="l2")
    matrix = vectorizer.fit_transform(documents).tocsr()
    dense = matrix.toarray()
    vocabulary_size = len(vectorizer.vocabulary_)
    nnz_ratio = matrix.nnz / (matrix.shape[0] * matrix.shape[1])
    LOGGER.info("tfidf_fitted shape=%s vocab=%d nnz=%d density=%.5f", matrix.shape, vocabulary_size, matrix.nnz, nnz_ratio)
    if any(matrix.getrow(i).nnz == 0 for i in range(matrix.shape[0])):
        raise RuntimeError("At least one title became a zero vector after preprocessing")

    candidate_metrics: list[dict] = []
    fitted: dict[int, KMeans] = {}
    for k in range(2, 11):
        k_started = time.perf_counter()
        model = KMeans(n_clusters=k, random_state=42, n_init=20, algorithm="lloyd")
        labels = model.fit_predict(dense)
        sizes = Counter(labels.tolist())
        silhouette = float(silhouette_score(dense, labels, metric="euclidean"))
        item = {
            "k": k,
            "inertia": round(float(model.inertia_), 6),
            "silhouette": round(silhouette, 6),
            "min_cluster_size": min(sizes.values()),
            "fit_ms": round((time.perf_counter() - k_started) * 1000, 1),
        }
        candidate_metrics.append(item)
        fitted[k] = model
        LOGGER.info("kmeans_candidate k=%d inertia=%.1f silhouette=%.4f min_size=%d elapsed_ms=%.1f", k, item["inertia"], silhouette, item["min_cluster_size"], item["fit_ms"])

    min_size = max(8, int(len(rows) * 0.02))
    k = args.k or choose_k(candidate_metrics, min_size)
    kmeans = fitted[k]
    labels = kmeans.labels_.astype(int)
    chosen = next(item for item in candidate_metrics if item["k"] == k)
    feature_names = vectorizer.get_feature_names_out()
    top_terms: dict[str, list[str]] = {}
    for cluster_id in range(k):
        center = kmeans.cluster_centers_[cluster_id]
        indices = np.argsort(center)[::-1][:12]
        top_terms[str(cluster_id)] = [str(feature_names[i]) for i in indices if center[i] > 0]
    cluster_sizes = Counter(labels.tolist())
    LOGGER.info("kmeans_selected k=%d silhouette=%.4f inertia=%.1f cluster_sizes=%s", k, chosen["silhouette"], chosen["inertia"], dict(sorted(cluster_sizes.items())))

    idx_a, idx_b = pair_indices(len(rows))
    sim_started = time.perf_counter()
    cosine_matrix = cosine_matrix_sparse(matrix)
    cosine_scores = cosine_matrix[idx_a, idx_b]
    cosine_ms = (time.perf_counter() - sim_started) * 1000
    LOGGER.info("cosine_optimized pairs=%d elapsed_ms=%.1f", len(idx_a), cosine_ms)

    edit_started = time.perf_counter()
    texts = [item.normalized_text for item in processed]
    edit_distances = np.empty(len(idx_a), dtype=np.int32)
    edit_scores = np.empty(len(idx_a), dtype=np.float64)
    for position, (i, j) in enumerate(zip(idx_a.tolist(), idx_b.tolist())):
        distance = levenshtein_distance_fast(texts[i], texts[j])
        edit_distances[position] = distance
        edit_scores[position] = edit_similarity_from_distance(distance, texts[i], texts[j])
    edit_ms = (time.perf_counter() - edit_started) * 1000
    LOGGER.info("edit_optimized pairs=%d elapsed_ms=%.1f", len(idx_a), edit_ms)

    pair_path = results_dir / "pairwise_similarities.csv"
    with pair_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["title_id_a", "title_id_b", "cosine_similarity", "edit_distance", "edit_similarity"])
        for position in range(len(idx_a)):
            writer.writerow([
                rows[idx_a[position]]["title_id"], rows[idx_b[position]]["title_id"],
                f"{cosine_scores[position]:.6f}", int(edit_distances[position]), f"{edit_scores[position]:.6f}",
            ])

    thresholds = {
        "cosine": {
            "high_min": round(float(np.quantile(cosine_scores, 0.99)), 6),
            "medium_min": round(float(np.quantile(cosine_scores, 0.975)), 6),
        },
        "edit": {
            "high_min": round(float(np.quantile(edit_scores, 0.99)), 6),
            "medium_min": round(float(np.quantile(edit_scores, 0.975)), 6),
        },
    }

    projection_started = time.perf_counter()
    svd = TruncatedSVD(n_components=2, random_state=42)
    coordinates = svd.fit_transform(matrix)
    LOGGER.info("svd_projection elapsed_ms=%.1f explained_variance=%s", (time.perf_counter() - projection_started) * 1000, [round(float(x), 5) for x in svd.explained_variance_ratio_])

    title_fields = ["title_id", "openalex_id", "raw_title", "normalized_title", "publication_year", "source", "cluster_id"]
    with (model_dir / "titles.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=title_fields)
        writer.writeheader()
        for row, label in zip(rows, labels):
            writer.writerow({field: (int(label) if field == "cluster_id" else row[field]) for field in title_fields})
    with (model_dir / "cluster_coordinates.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["title_id", "x", "y", "cluster_id"])
        for row, (x, y), label in zip(rows, coordinates, labels):
            writer.writerow([row["title_id"], f"{x:.8f}", f"{y:.8f}", int(label)])

    joblib.dump(vectorizer, model_dir / "vectorizer.joblib")
    joblib.dump(kmeans, model_dir / "kmeans.joblib")
    sparse.save_npz(model_dir / "title_matrix.npz", matrix)
    (model_dir / "stopwords.json").write_text(json.dumps(sorted(processor.stopwords), ensure_ascii=False), encoding="utf-8")

    total_ms = (time.perf_counter() - started) * 1000
    metadata = {
        "model_version": args.version,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "title_count": len(rows),
        "pair_count": int(len(idx_a)),
        "task": "unsupervised_title_similarity_and_clustering",
        "preprocessing": {
            "tfidf_document": "jieba tokens after NFKC/casefold and stopword removal, joined by spaces",
            "edit_text": "NFKC, casefold, keep alphanumeric characters only",
            "stopword_count": len(processor.stopwords),
            "empty_token_documents": empty_docs,
        },
        "tfidf": {
            "vocabulary_size": vocabulary_size,
            "nnz": int(matrix.nnz),
            "density": round(nnz_ratio, 8),
            "ngram_range": [1, 1],
            "norm": "l2",
        },
        "clustering": {
            "algorithm": "KMeans (unsupervised)",
            "k": k,
            "inertia": chosen["inertia"],
            "silhouette_euclidean": chosen["silhouette"],
            "selection": "K in 4..10, highest silhouette subject to minimum cluster size",
            "minimum_cluster_size": min_size,
            "seed": 42,
            "n_init": 20,
            "candidate_metrics": candidate_metrics,
            "cluster_sizes": {str(key): value for key, value in sorted(cluster_sizes.items())},
            "cluster_top_terms": top_terms,
        },
        "score_thresholds": thresholds,
        "score_bands": {"high": "score >= high_min (top 1% of corpus pairs)", "medium": "medium_min <= score < high_min (top 2.5% threshold)", "low": "score below medium_min"},
        "projection": {
            "method": "TruncatedSVD",
            "components": 2,
            "explained_variance_ratio": [round(float(x), 8) for x in svd.explained_variance_ratio_],
            "note": "For display only; clustering uses the original TF-IDF vectors.",
        },
        "optimized_similarity_ms": {"cosine": round(cosine_ms, 1), "edit": round(edit_ms, 1), "total_training_pipeline": round(total_ms, 1)},
    }
    (model_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    LOGGER.info("model_saved version=%s path=%s total_ms=%.1f", args.version, model_dir.relative_to(ROOT), total_ms)
    print(json.dumps({"model_dir": str(model_dir), "k": k, "title_count": len(rows), "pair_count": len(idx_a), "silhouette": chosen["silhouette"], "top_terms": top_terms}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
