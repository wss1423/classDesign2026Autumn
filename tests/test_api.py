from __future__ import annotations

from pathlib import Path

import pytest

from title_sim.web import create_app


@pytest.fixture(scope="module")
def client():
    app = create_app(testing=True)
    return app.test_client()


def test_pages_and_static_assets(client) -> None:
    assert client.get("/").status_code == 200
    assert b"echarts.min.js" in client.get("/").data
    assert client.get("/static/vendor/echarts.min.js").status_code == 200
    assert client.get("/static/js/app.js").status_code == 200
    assert client.get("/static/css/style.css").status_code == 200


def test_health_and_model_info(client) -> None:
    health = client.get("/api/health").get_json()
    assert health == {"status": "ok", "model_loaded": True, "model_version": "v2"}
    info = client.get("/api/model-info").get_json()
    assert info["model_version"] == "v2"
    assert info["title_count"] == 977
    assert info["provider_counts"] == {"OpenAlex": 497, "NDLTD": 480}
    assert info["representation"] == "word"
    assert info["traditional_to_simplified"] is True
    assert info["vocabulary_size"] == 4069
    assert info["k"] == 8
    assert info["silhouette"] == pytest.approx(0.004754, abs=1e-6)
    assert sum(info["cluster_sizes"].values()) == 977


def test_compare_similar_titles(client) -> None:
    response = client.post("/api/compare", json={
        "title_a": "音乐结构对紧张感加工的影响",
        "title_b": "调性结构对音乐紧张感的影响",
    })
    assert response.status_code == 200
    data = response.get_json()
    assert data["cosine_available"] is True
    assert data["model_version"] == "v2"
    assert data["cosine_similarity"] == pytest.approx(0.703664, abs=1e-6)
    assert data["edit_distance"] == 6
    assert data["edit_similarity"] == pytest.approx(0.538462, abs=1e-6)
    assert data["jaccard_similarity"] == pytest.approx(7 / 17, abs=1e-6)
    assert data["levels"] == {"cosine": "high", "edit": "high"}
    assert data["request_id"]


def test_compare_oov_falls_back_to_edit_distance(client) -> None:
    data = client.post("/api/compare", json={"title_a": "zzzzzzzzzzzz", "title_b": "yyyyyyyyyyyy"}).get_json()
    assert data["cosine_available"] is False
    assert data["cosine_similarity"] is None
    assert data["edit_distance"] == 12
    assert data["edit_similarity"] == 0.0
    assert data["jaccard_similarity"] == 0.0
    assert data["levels"]["cosine"] == "unavailable"


def test_similar_returns_ranked_neighbors_and_cluster(client) -> None:
    data = client.post("/api/similar", json={"title": "青藏高原土壤呼吸的变化特征", "top_k": 3}).get_json()
    assert data["cosine_available"] is True
    assert data["ranking_basis"] == "cosine_similarity"
    assert data["cluster"]["id"] == 1
    assert len(data["results"]) == 3
    assert data["results"][0]["title"] == "1982-2013 年青藏高原土壤呼吸的变化特征"
    assert data["results"][0]["cosine_similarity"] == 1.0
    assert 0 < data["results"][0]["jaccard_similarity"] <= 1
    scores = [row["cosine_similarity"] for row in data["results"]]
    assert scores == sorted(scores, reverse=True)


def test_similar_handles_zero_vector(client) -> None:
    data = client.post("/api/similar", json={"title": "abcdefghijklmnopqrstuvwxyz", "top_k": 2}).get_json()
    assert data["cosine_available"] is False
    assert data["cluster"] is None
    assert data["ranking_basis"] == "edit_similarity"
    assert all(row["cosine_similarity"] is None for row in data["results"])


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"title_a": "", "title_b": "有效标题"}, "EMPTY_TITLE"),
        ({"title_a": "😀", "title_b": "有效标题"}, "INVALID_TITLE"),
        ({"title": "有效标题", "top_k": 0}, "INVALID_TOP_K"),
        ({"title": "有效标题", "top_k": True}, "INVALID_TOP_K"),
    ],
)
def test_api_validation(client, payload, expected) -> None:
    route = "/api/similar" if "title" in payload else "/api/compare"
    response = client.post(route, json=payload)
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == expected


def test_cluster_overview(client) -> None:
    data = client.get("/api/clusters").get_json()
    assert data["model_version"] == "v2"
    assert data["k"] == 8
    assert len(data["points"]) == 977
    assert len(data["cluster_top_terms"]) == 8


def test_v2_normalizes_traditional_and_simplified_queries(client) -> None:
    data = client.post("/api/compare", json={
        "title_a": "飼糧中添加蔘果葳® Extra對蛋雞生產性能之影響",
        "title_b": "饲粮中添加参果葳 Extra对蛋鸡生产性能之影响",
    }).get_json()
    assert data["model_version"] == "v2"
    assert data["cosine_similarity"] == 1.0
    assert data["edit_similarity"] == 1.0
    assert data["jaccard_similarity"] == 1.0


def test_v1_remains_available_for_rollback() -> None:
    app = create_app(model_dir=Path("models/v1"), testing=True)
    check = app.test_client()
    assert check.get("/api/health").get_json()["model_version"] == "v1"
    info = check.get("/api/model-info").get_json()
    assert info["title_count"] == 497
    assert info["k"] == 7
