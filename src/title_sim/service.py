"""Inference service: compare two titles, retrieve neighbors, assign nearest cluster."""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
from opencc import OpenCC

from .artifacts import ModelBundle
from .preprocess import TextProcessor, normalize_for_edit, tokens_to_document
from .similarities import (
    character_bigrams, edit_similarity_from_distance, jaccard_similarity, levenshtein_distance_fast,
)

LOGGER = logging.getLogger("title_sim.service")


class TitleService:
    def __init__(self, bundle: ModelBundle):
        self.bundle = bundle
        self.processor = TextProcessor(set(bundle.stopwords))
        self.vocabulary = frozenset(bundle.vectorizer.vocabulary_.keys())
        preprocessing = bundle.metadata.get("preprocessing", {})
        self.converter = OpenCC("t2s") if preprocessing.get("traditional_to_simplified") else None
        self.edit_texts = [normalize_for_edit(self._canonical(row["raw_title"])) for row in bundle.titles]
        self.title_bigrams = [character_bigrams(text) for text in self.edit_texts]

    def _canonical(self, title: str) -> str:
        return self.converter.convert(title) if self.converter is not None else title

    def _prepare(self, raw_title: str, request_id: str, label: str) -> dict[str, Any]:
        started = time.perf_counter()
        processed = self.processor.process(self._canonical(raw_title))
        known = sum(token in self.vocabulary for token in processed.tokens)
        coverage = known / len(processed.tokens) if processed.tokens else 0.0
        vector = self.bundle.vectorizer.transform([tokens_to_document(processed.tokens)])
        LOGGER.debug(
            "request_id=%s event=preprocess label=%s token_count=%d removed_stopwords=%d vocab_coverage=%.3f nnz=%d elapsed_ms=%.2f",
            request_id, label, len(processed.tokens), len(processed.removed_stopwords), coverage,
            vector.nnz, (time.perf_counter() - started) * 1000,
        )
        return {"processed": processed, "vector": vector, "coverage": coverage}

    def _level(self, score: float | None, metric: str) -> str:
        if score is None:
            return "unavailable"
        thresholds = self.bundle.metadata["score_thresholds"][metric]
        if score >= thresholds["high_min"]:
            return "high"
        if score >= thresholds["medium_min"]:
            return "medium"
        return "low"

    @staticmethod
    def _summary(prepared: dict[str, Any]) -> dict[str, Any]:
        item = prepared["processed"]
        return {
            "normalized_text": item.normalized_text,
            "tokens": list(item.tokens),
            "removed_stopwords": list(item.removed_stopwords),
            "vocabulary_coverage": round(prepared["coverage"], 4),
        }

    def compare(self, title_a: str, title_b: str, request_id: str) -> dict[str, Any]:
        started = time.perf_counter()
        left = self._prepare(title_a, request_id, "a")
        right = self._prepare(title_b, request_id, "b")
        cosine: float | None = None
        if left["vector"].nnz and right["vector"].nnz:
            cosine = float(left["vector"].multiply(right["vector"]).sum())
            cosine = max(0.0, min(1.0, cosine))
        left_text = left["processed"].normalized_text
        right_text = right["processed"].normalized_text
        edit_distance = levenshtein_distance_fast(left_text, right_text)
        edit_similarity = edit_similarity_from_distance(edit_distance, left_text, right_text)
        jaccard = jaccard_similarity(character_bigrams(left_text), character_bigrams(right_text))
        cosine_warning = None
        if cosine is None:
            cosine_warning = "至少一条标题的有效词未覆盖当前词表。仍可查看编辑距离与 Jaccard 分数。"
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        LOGGER.info(
            "request_id=%s event=compare_done cosine=%s edit_distance=%d edit_similarity=%.4f elapsed_ms=%.2f",
            request_id, "unavailable" if cosine is None else f"{cosine:.4f}", edit_distance, edit_similarity, elapsed_ms,
        )
        return {
            "request_id": request_id,
            "model_version": self.bundle.version,
            "title_a": self._summary(left),
            "title_b": self._summary(right),
            "cosine_similarity": None if cosine is None else round(cosine, 6),
            "cosine_available": cosine is not None,
            "cosine_warning": cosine_warning,
            "edit_distance": edit_distance,
            "edit_similarity": round(edit_similarity, 6),
            "jaccard_similarity": round(jaccard, 6),
            "levels": {"cosine": self._level(cosine, "cosine"), "edit": self._level(edit_similarity, "edit")},
            "elapsed_ms": elapsed_ms,
        }

    def similar(self, raw_title: str, top_k: int, request_id: str) -> dict[str, Any]:
        started = time.perf_counter()
        prepared = self._prepare(raw_title, request_id, "query")
        query_text = prepared["processed"].normalized_text
        vector = prepared["vector"]
        cosine_available = bool(vector.nnz)
        if cosine_available:
            cosine_values = np.asarray((self.bundle.title_matrix @ vector.T).toarray()).ravel()
            cosine_values = np.clip(cosine_values, 0.0, 1.0)
        else:
            cosine_values = np.full(len(self.bundle.titles), np.nan)
        edit_values = np.empty(len(self.bundle.titles), dtype=np.float64)
        edit_distances = np.empty(len(self.bundle.titles), dtype=np.int32)
        for index, candidate in enumerate(self.edit_texts):
            distance = levenshtein_distance_fast(query_text, candidate)
            edit_distances[index] = distance
            edit_values[index] = edit_similarity_from_distance(distance, query_text, candidate)
        if cosine_available:
            order = sorted(range(len(self.bundle.titles)), key=lambda i: (-float(cosine_values[i]), -float(edit_values[i]), i))[:top_k]
            ranking_basis = "cosine_similarity"
        else:
            order = sorted(range(len(self.bundle.titles)), key=lambda i: (-float(edit_values[i]), i))[:top_k]
            ranking_basis = "edit_similarity"
        results = []
        query_bigrams = character_bigrams(query_text)
        for index in order:
            row = self.bundle.titles[index]
            cosine = float(cosine_values[index]) if cosine_available else None
            results.append({
                "title_id": row["title_id"], "title": row["raw_title"], "publication_year": int(row["publication_year"]),
                "cluster_id": int(row["cluster_id"]),
                "cosine_similarity": None if cosine is None else round(cosine, 6),
                "edit_distance": int(edit_distances[index]), "edit_similarity": round(float(edit_values[index]), 6),
                "jaccard_similarity": round(jaccard_similarity(query_bigrams, self.title_bigrams[index]), 6),
                "levels": {"cosine": self._level(cosine, "cosine"), "edit": self._level(float(edit_values[index]), "edit")},
            })
        cluster_id = None
        cluster_terms: list[str] = []
        if cosine_available:
            cluster_id = int(self.bundle.kmeans.predict(vector)[0])
            cluster_terms = self.bundle.metadata["clustering"]["cluster_top_terms"].get(str(cluster_id), [])
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        LOGGER.info(
            "request_id=%s event=similar_done candidates=%d top_k=%d basis=%s cluster=%s elapsed_ms=%.2f",
            request_id, len(self.bundle.titles), top_k, ranking_basis, cluster_id, elapsed_ms,
        )
        warning = None if cosine_available else "标题的有效词未覆盖当前词表，余弦分数不可用，结果改按编辑距离相似度排序。"
        return {
            "request_id": request_id, "model_version": self.bundle.version, "query": self._summary(prepared),
            "cosine_available": cosine_available, "warning": warning, "ranking_basis": ranking_basis,
            "cluster": None if cluster_id is None else {"id": cluster_id, "top_terms": cluster_terms},
            "results": results, "elapsed_ms": elapsed_ms,
        }

    def model_info(self) -> dict[str, Any]:
        meta = self.bundle.metadata
        return {
            "model_version": self.bundle.version, "title_count": meta["title_count"], "pair_count": meta["pair_count"],
            "provider_counts": meta.get("provider_counts", {"OpenAlex": meta["title_count"]}),
            "representation": meta["clustering"].get("representation", "word"),
            "traditional_to_simplified": bool(meta.get("preprocessing", {}).get("traditional_to_simplified", False)),
            "vocabulary_size": meta["tfidf"]["vocabulary_size"], "density": meta["tfidf"]["density"],
            "k": meta["clustering"]["k"], "silhouette": meta["clustering"]["silhouette_euclidean"],
            "cluster_sizes": meta["clustering"]["cluster_sizes"], "cluster_top_terms": meta["clustering"]["cluster_top_terms"],
            "score_thresholds": meta["score_thresholds"], "created_at_utc": meta["created_at_utc"],
            "task": meta["task"], "projection_explained_variance": meta["projection"]["explained_variance_ratio"],
        }

    def cluster_overview(self) -> dict[str, Any]:
        meta = self.bundle.metadata
        by_id = {row["title_id"]: row for row in self.bundle.titles}
        points = []
        for coordinate in self.bundle.coordinates:
            row = by_id[coordinate["title_id"]]
            points.append({**coordinate, "title": row["raw_title"], "publication_year": int(row["publication_year"])})
        return {
            "model_version": self.bundle.version, "k": meta["clustering"]["k"],
            "cluster_sizes": meta["clustering"]["cluster_sizes"], "cluster_top_terms": meta["clustering"]["cluster_top_terms"],
            "explained_variance_ratio": meta["projection"]["explained_variance_ratio"],
            "note": "二维坐标由 TruncatedSVD 生成，仅用于展示；聚类使用原始 TF-IDF 向量。", "points": points,
        }
