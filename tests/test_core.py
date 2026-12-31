from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from title_sim.artifacts import ModelBundle
from title_sim.preprocess import TextProcessor, normalize_for_edit, tokens_to_document
from title_sim.similarities import (
    character_bigrams,
    cosine_dense_naive,
    cosine_matrix_sparse,
    edit_similarity_from_distance,
    jaccard_similarity,
    levenshtein_distance_fast,
    levenshtein_distance_naive,
)

ROOT = Path(__file__).resolve().parents[1]


def test_normalize_removes_layout_but_keeps_content() -> None:
    assert normalize_for_edit("  基于 AI 的《图像》研究！ ") == "基于ai的图像研究"
    assert normalize_for_edit("CeO₂ 纳米材料") == "ceo2纳米材料"


def test_processor_removes_domain_stopwords_and_preserves_content() -> None:
    processor = TextProcessor.from_files(
        ROOT / "config" / "stopwords_zh_base.txt", ROOT / "config" / "stopwords_domain.txt"
    )
    result = processor.process("基于青藏高原土壤呼吸变化特征的研究")
    assert "基于" in result.removed_stopwords
    assert "研究" in result.removed_stopwords
    assert "青藏高原" in result.tokens
    assert "土壤" in result.tokens
    assert "呼吸" in result.tokens


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [("", "", 0), ("abc", "", 3), ("kitten", "sitting", 3), ("研究", "研究生", 1), ("abc", "acb", 2)],
)
def test_levenshtein_known_cases(left: str, right: str, expected: int) -> None:
    assert levenshtein_distance_naive(left, right) == expected
    assert levenshtein_distance_fast(left, right) == expected


def test_edit_similarity_formula() -> None:
    assert edit_similarity_from_distance(2, "abcd", "ab") == pytest.approx(0.5)
    assert edit_similarity_from_distance(0, "", "") == 1.0


def test_character_bigram_jaccard_uses_distinct_adjacent_pairs() -> None:
    assert character_bigrams("哈哈哈哈") == {"哈哈"}
    assert jaccard_similarity(character_bigrams("图像分割"), character_bigrams("图像识别")) == pytest.approx(0.2)
    assert jaccard_similarity(character_bigrams("图"), character_bigrams("图")) == 1.0
    assert jaccard_similarity(character_bigrams(""), character_bigrams("图")) == 0.0


def test_sparse_cosine_matches_scalar_reference() -> None:
    from scipy import sparse

    rows = np.array([[1.0, 2.0, 0.0], [2.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    normalized = rows / np.linalg.norm(rows, axis=1)[:, None]
    result = cosine_matrix_sparse(sparse.csr_matrix(normalized))
    for i in range(3):
        for j in range(3):
            assert result[i, j] == pytest.approx(cosine_dense_naive(normalized[i], normalized[j]), abs=1e-12)
    assert cosine_dense_naive([0.0, 0.0], [1.0, 0.0]) == 0.0


def test_saved_artifact_counts_and_metadata() -> None:
    bundle = ModelBundle.load(ROOT / "models" / "v1")
    meta = bundle.metadata
    assert len(bundle.titles) == meta["title_count"] == 497
    assert bundle.title_matrix.shape[0] == 497
    assert meta["pair_count"] == 497 * 496 // 2
    assert bundle.title_matrix.nnz > 0
    assert meta["clustering"]["k"] == 7
    assert len(bundle.coordinates) == 497
    assert all(row["raw_title"] for row in bundle.titles)
    assert len({row["title_id"] for row in bundle.titles}) == 497


def test_v2_artifact_is_expanded_word_model() -> None:
    bundle = ModelBundle.load(ROOT / "models" / "v2")
    meta = bundle.metadata
    assert bundle.version == "v2"
    assert len(bundle.titles) == meta["title_count"] == 977
    assert meta["pair_count"] == 977 * 976 // 2 == 476776
    assert meta["provider_counts"] == {"OpenAlex": 497, "NDLTD": 480}
    assert bundle.title_matrix.shape == (977, 4069)
    assert meta["preprocessing"]["traditional_to_simplified"] is True
    assert meta["clustering"]["k"] == 8
    assert meta["clustering"]["silhouette_euclidean"] == pytest.approx(0.004754, abs=1e-6)
    assert sum(meta["clustering"]["cluster_sizes"].values()) == 977
    assert len(bundle.coordinates) == 977
    assert len({row["title_id"] for row in bundle.titles}) == 977


def test_processed_outputs_are_valid() -> None:
    titles = list(__import__("csv").DictReader((ROOT / "data" / "processed" / "titles.csv").open(encoding="utf-8-sig", newline="")))
    summary = json.loads((ROOT / "data" / "processed" / "data_summary.json").read_text(encoding="utf-8"))
    assert len(titles) == summary["retained_count"] == 497
    assert summary["raw_count"] == 2762
    assert len({row["normalized_key"] for row in titles}) == len(titles)
