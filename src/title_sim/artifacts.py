"""Load the versioned offline model bundle used by the Flask service."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
from scipy import sparse


@dataclass
class ModelBundle:
    directory: Path
    metadata: dict[str, Any]
    vectorizer: Any
    kmeans: Any
    title_matrix: sparse.csr_matrix
    titles: list[dict[str, str]]
    stopwords: frozenset[str]
    coordinates: list[dict[str, Any]]

    @property
    def version(self) -> str:
        return self.metadata["model_version"]

    @classmethod
    def load(cls, directory: Path) -> "ModelBundle":
        directory = Path(directory)
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        vectorizer = joblib.load(directory / "vectorizer.joblib")
        kmeans = joblib.load(directory / "kmeans.joblib")
        matrix = sparse.load_npz(directory / "title_matrix.npz").tocsr()
        stopwords = frozenset(json.loads((directory / "stopwords.json").read_text(encoding="utf-8")))
        with (directory / "titles.csv").open(encoding="utf-8-sig", newline="") as handle:
            titles = list(csv.DictReader(handle))
        coordinates: list[dict[str, Any]] = []
        coordinate_path = directory / "cluster_coordinates.csv"
        if coordinate_path.exists():
            with coordinate_path.open(encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    coordinates.append(
                        {
                            "title_id": row["title_id"],
                            "x": float(row["x"]),
                            "y": float(row["y"]),
                            "cluster_id": int(row["cluster_id"]),
                        }
                    )
        return cls(directory, metadata, vectorizer, kmeans, matrix, titles, stopwords, coordinates)
