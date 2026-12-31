"""Package the validated expanded word-level model as the served V2 artifact."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
from opencc import OpenCC
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from title_sim.logging_config import configure_logging  # noqa: E402
from title_sim.preprocess import TextProcessor, normalize_for_edit, tokens_to_document  # noqa: E402
from title_sim.similarities import (  # noqa: E402
    cosine_matrix_sparse, edit_similarity_from_distance, levenshtein_distance_fast, pair_indices,
)

LOGGER = logging.getLogger("title_sim.train_v2")
K = 8
SEEDS = (42, 7, 19, 73, 109)
N_INIT = 20


def load_rows() -> tuple[list[dict[str, str]], list[str]]:
    with (ROOT / "data" / "processed" / "titles.csv").open(encoding="utf-8-sig", newline="") as handle:
        baseline = list(csv.DictReader(handle))
    with (ROOT / "data" / "raw" / "ndltd_sample.csv").open(encoding="utf-8-sig", newline="") as handle:
        supplement = list(csv.DictReader(handle))
    converter = OpenCC("t2s")
    rows: list[dict[str, str]] = []
    for row in baseline:
        rows.append({
            "title_id": row["title_id"], "openalex_id": row["openalex_id"], "record_url": row["landing_page_url"],
            "raw_title": row["raw_title"], "normalized_title": row["normalized_title"],
            "publication_year": row["publication_year"], "source": row["source"], "provider": "OpenAlex",
            "discipline": "", "academic_year": "",
        })
    for index, row in enumerate(supplement, 1):
        rows.append({
            "title_id": f"N{index:04d}", "openalex_id": "", "record_url": row["record_url"],
            "raw_title": row["raw_title"], "normalized_title": converter.convert(row["raw_title"]),
            "publication_year": str(int(row["academic_year"]) + 1911), "source": converter.convert(row["school"]),
            "provider": "NDLTD", "discipline": row["discipline"], "academic_year": row["academic_year"],
        })
    texts = [converter.convert(row["raw_title"]) for row in rows]
    return rows, texts


def describe(values: np.ndarray) -> dict:
    return {
        "mean": round(float(values.mean()), 6), "std": round(float(values.std()), 6),
        "min": round(float(values.min()), 6), "median": round(float(np.median(values)), 6),
        "p95": round(float(np.quantile(values, .95)), 6), "p975": round(float(np.quantile(values, .975)), 6),
        "p99": round(float(np.quantile(values, .99)), 6), "max": round(float(values.max()), 6),
        "zero_count": int((values == 0).sum()), "positive_count": int((values > 0).sum()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default="v2")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    configure_logging(log_file=ROOT / "logs" / "train_v2.log")
    started = time.perf_counter()
    model_dir = ROOT / "models" / args.version
    result_dir = ROOT / "data" / "results" / args.version
    model_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    comparison_path = ROOT / "data" / "results" / "clustering_comparison.json"
    expected = json.loads(comparison_path.read_text(encoding="utf-8"))["corpora"]["expanded"]["word"]
    expected_selected = expected["selected"]
    rows, texts = load_rows()
    if len(rows) != 977 or Counter(row["provider"] for row in rows) != {"OpenAlex": 497, "NDLTD": 480}:
        raise RuntimeError("Expanded corpus composition is not 497 + 480")
    processor = TextProcessor.from_files(ROOT / "config" / "stopwords_zh_base.txt", ROOT / "config" / "stopwords_domain.txt")
    processed = [processor.process(text) for text in texts]
    documents = [tokens_to_document(item.tokens) for item in processed]
    if any(not item.tokens for item in processed):
        raise RuntimeError("Empty token document in V2 corpus")
    vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", lowercase=False, norm="l2")
    matrix = vectorizer.fit_transform(documents).tocsr()
    if any(matrix.getrow(i).nnz == 0 for i in range(len(rows))):
        raise RuntimeError("Zero TF-IDF vector in V2 corpus")
    LOGGER.info("v2_corpus titles=%d providers=%s vocab=%d nnz=%d", len(rows), dict(Counter(r["provider"] for r in rows)), matrix.shape[1], matrix.nnz)

    models = {seed: KMeans(n_clusters=K, random_state=seed, n_init=N_INIT, algorithm="lloyd").fit(matrix) for seed in SEEDS}
    kmeans = models[42]
    labels = kmeans.labels_.astype(int)
    # Rows are L2-normalized, so the Euclidean distance is sqrt(2 - 2*cosine).
    distance_matrix = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * np.asarray((matrix @ matrix.T).toarray())))
    np.fill_diagonal(distance_matrix, 0.0)
    silhouette = float(silhouette_score(distance_matrix, labels, metric="precomputed"))
    inertia = float(kmeans.inertia_)
    if abs(silhouette - expected_selected["silhouette"]) > 1e-10 or abs(inertia - expected_selected["inertia"]) > 1e-6:
        raise RuntimeError(f"V2 KMeans differs from validated comparison: {inertia}, {silhouette}")
    sizes = Counter(labels.tolist())
    features = vectorizer.get_feature_names_out()
    top_terms: dict[str, list[str]] = {}
    for cluster_id in range(K):
        center = kmeans.cluster_centers_[cluster_id]
        indices = np.argsort(-center, kind="stable")[:12]
        top_terms[str(cluster_id)] = [str(features[i]) for i in indices if center[i] > 0]
    LOGGER.info("v2_kmeans k=%d inertia=%.6f silhouette=%.8f sizes=%s", K, inertia, silhouette, dict(sorted(sizes.items())))

    idx_a, idx_b = pair_indices(len(rows))
    cosine_started = time.perf_counter()
    cosine_matrix = cosine_matrix_sparse(matrix)
    cosine_scores = cosine_matrix[idx_a, idx_b]
    cosine_ms = (time.perf_counter() - cosine_started) * 1000
    edit_started = time.perf_counter()
    edit_texts = [item.normalized_text for item in processed]
    distances_pairs = np.empty(len(idx_a), dtype=np.int32)
    edit_scores = np.empty(len(idx_a), dtype=np.float64)
    for position, (i, j) in enumerate(zip(idx_a.tolist(), idx_b.tolist())):
        distance = levenshtein_distance_fast(edit_texts[i], edit_texts[j])
        distances_pairs[position] = distance
        edit_scores[position] = edit_similarity_from_distance(distance, edit_texts[i], edit_texts[j])
    edit_ms = (time.perf_counter() - edit_started) * 1000
    pair_count = len(idx_a)
    thresholds = {
        "cosine": {"high_min": round(float(np.quantile(cosine_scores, .99)), 6), "medium_min": round(float(np.quantile(cosine_scores, .975)), 6)},
        "edit": {"high_min": round(float(np.quantile(edit_scores, .99)), 6), "medium_min": round(float(np.quantile(edit_scores, .975)), 6)},
    }

    svd = TruncatedSVD(n_components=2, random_state=42)
    coordinates = svd.fit_transform(matrix)
    fields = ["title_id", "openalex_id", "record_url", "raw_title", "normalized_title", "publication_year", "source", "provider", "discipline", "academic_year", "cluster_id"]
    with (model_dir / "titles.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row, label in zip(rows, labels):
            writer.writerow({field: (int(label) if field == "cluster_id" else row[field]) for field in fields})
    with (model_dir / "cluster_coordinates.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["title_id", "x", "y", "cluster_id"])
        for row, (x, y), label in zip(rows, coordinates, labels):
            writer.writerow([row["title_id"], f"{x:.8f}", f"{y:.8f}", int(label)])
    joblib.dump(vectorizer, model_dir / "vectorizer.joblib")
    joblib.dump(kmeans, model_dir / "kmeans.joblib")
    sparse.save_npz(model_dir / "title_matrix.npz", matrix)
    (model_dir / "stopwords.json").write_text(json.dumps(sorted(processor.stopwords), ensure_ascii=False), encoding="utf-8")

    metadata = {
        "model_version": args.version,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "title_count": len(rows), "pair_count": pair_count,
        "provider_counts": dict(Counter(row["provider"] for row in rows)),
        "task": "unsupervised_title_similarity_and_clustering",
        "preprocessing": {
            "traditional_to_simplified": True, "opencc_package_version": version("opencc"),
            "tfidf_document": "OpenCC t2s, NFKC/casefold, jieba tokens, stopword removal, joined by spaces",
            "edit_text": "OpenCC t2s, NFKC, casefold, keep alphanumeric characters",
            "stopword_count": len(processor.stopwords), "empty_token_documents": 0,
        },
        "tfidf": {
            "analyzer": "word", "vocabulary_size": int(matrix.shape[1]), "nnz": int(matrix.nnz),
            "density": round(matrix.nnz / (matrix.shape[0] * matrix.shape[1]), 8), "ngram_range": [1, 1], "norm": "l2",
        },
        "clustering": {
            "algorithm": "KMeans (unsupervised)", "representation": "word", "k": K, "inertia": round(inertia, 6),
            "silhouette_euclidean": round(silhouette, 6), "seed": 42, "n_init": N_INIT,
            "selection": "Validated expanded word pipeline: eligible K=2..10, maximize silhouette, then seed stability, then smaller K.",
            "minimum_cluster_size": expected["minimum_cluster_size"], "eligible": True,
            "stability_seeds": list(SEEDS), "stability_mean_ari": round(expected_selected["stability_mean_ari"], 6),
            "stability_min_ari": round(expected_selected["stability_min_ari"], 6),
            "calinski_harabasz": round(expected_selected["calinski_harabasz"], 6), "davies_bouldin": round(expected_selected["davies_bouldin"], 6),
            "cluster_sizes": {str(key): value for key, value in sorted(sizes.items())}, "cluster_top_terms": top_terms,
            "candidate_metrics": expected["candidates"],
            "comparison_protocol": json.loads(comparison_path.read_text(encoding="utf-8"))["protocol"],
        },
        "score_thresholds": thresholds,
        "score_bands": {"high": "score >= high_min (top 1% of V2 corpus pairs)", "medium": "medium_min <= score < high_min (top 2.5% threshold)", "low": "score below medium_min"},
        "projection": {"method": "TruncatedSVD", "components": 2, "explained_variance_ratio": [round(float(x), 8) for x in svd.explained_variance_ratio_], "note": "For display only; clustering uses original TF-IDF vectors."},
        "training": {"cosine_ms": round(cosine_ms, 2), "edit_ms": round(edit_ms, 2), "total_ms": round((time.perf_counter() - started) * 1000, 2)},
        "lineage": {"baseline_titles": 497, "baseline_model": "v1", "supplement_titles": 480, "supplement_source": "data/raw/ndltd_sample.csv"},
    }
    (model_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    title_a = np.asarray([rows[i]["title_id"] for i in idx_a])
    title_b = np.asarray([rows[j]["title_id"] for j in idx_b])
    top_tables = {}
    for metric, scores in (("cosine", cosine_scores), ("edit", edit_scores)):
        top_indices = np.argsort(-scores, kind="stable")[:20]
        top_tables[metric] = [
            {"title_id_a": str(title_a[i]), "title_id_b": str(title_b[i]), "score": round(float(scores[i]), 6)}
            for i in top_indices
        ]
        with (result_dir / f"top20_{metric}_pairs.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["rank", "raw_title_a", "title_id_b", "raw_title_b", "score", "edit_distance"])
            for rank, i in enumerate(top_indices, 1):
                writer.writerow([rank, rows[idx_a[i]]["raw_title"], rows[idx_b[i]]["title_id"], rows[idx_b[i]]["raw_title"], f"{scores[i]:.6f}", int(distances_pairs[i])])
    summary = {
        "model_version": args.version, "title_count": len(rows), "pair_count": pair_count,
        "cosine": describe(cosine_scores), "edit_similarity": describe(edit_scores), "edit_distance": describe(distances_pairs.astype(float)),
        "score_thresholds": thresholds, "top_pairs": top_tables, "training_ms": metadata["training"],
    }
    (result_dir / "model_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    LOGGER.info("v2_saved path=%s titles=%d pairs=%d vocab=%d edit_ms=%.2f", model_dir.relative_to(ROOT), len(rows), pair_count, matrix.shape[1], edit_ms)
    print(json.dumps({"version": args.version, "titles": len(rows), "pairs": pair_count, "vocab": int(matrix.shape[1]), "k": K, "inertia": round(inertia, 6), "silhouette": round(silhouette, 8), "sizes": dict(sorted(sizes.items())), "thresholds": thresholds, "cosine": summary["cosine"], "edit": summary["edit_similarity"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
