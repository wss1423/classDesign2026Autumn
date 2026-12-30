"""Flask application factory for the JSON API and ECharts frontend."""

from __future__ import annotations

import logging
import os
import time
import uuid
from pathlib import Path

from flask import Flask, g, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

from .artifacts import ModelBundle
from .logging_config import configure_logging
from .paths import LOGS, MODELS
from .preprocess import normalize_for_edit
from .service import TitleService

LOGGER = logging.getLogger("title_sim.api")


class ApiError(Exception):
    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status


def create_app(model_dir: Path | None = None, testing: bool = False) -> Flask:
    configure_logging(
        console_level=os.environ.get("TITLE_SIM_LOG_LEVEL", "INFO"),
        log_file=LOGS / "app.log",
    )
    app = Flask(__name__, static_folder="static", template_folder="templates")
    app.json.ensure_ascii = False
    app.config["TESTING"] = testing
    app.logger.disabled = True
    model_path = Path(model_dir) if model_dir else MODELS / os.environ.get("TITLE_SIM_MODEL", "v1")
    load_started = time.perf_counter()
    bundle = ModelBundle.load(model_path)
    service = TitleService(bundle)
    app.extensions["title_service"] = service
    LOGGER.info(
        "event=model_loaded version=%s titles=%d vocab=%d k=%d elapsed_ms=%.1f",
        bundle.version, len(bundle.titles), bundle.vectorizer.vocabulary_.__len__(),
        bundle.metadata["clustering"]["k"], (time.perf_counter() - load_started) * 1000,
    )

    @app.before_request
    def start_request() -> None:
        g.request_id = uuid.uuid4().hex[:12]
        g.started = time.perf_counter()
        if request.path.startswith("/api/"):
            LOGGER.info("request_id=%s event=request_start method=%s path=%s", g.request_id, request.method, request.path)

    @app.after_request
    def finish_request(response):
        if request.path.startswith("/api/"):
            LOGGER.info(
                "request_id=%s event=request_end status=%d elapsed_ms=%.2f",
                getattr(g, "request_id", "-"), response.status_code, (time.perf_counter() - getattr(g, "started", time.perf_counter())) * 1000,
            )
            response.headers["X-Request-ID"] = getattr(g, "request_id", "")
        return response

    def payload() -> dict:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            raise ApiError("INVALID_JSON", "请求体必须是 JSON 对象。")
        return data

    def validate_title(value, field: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ApiError("EMPTY_TITLE", f"{field} 不能为空。")
        cleaned = value.strip()
        if len(cleaned) > 200:
            raise ApiError("TITLE_TOO_LONG", f"{field} 不能超过 200 个字符。")
        if not normalize_for_edit(cleaned):
            raise ApiError("INVALID_TITLE", f"{field} 至少需要包含一个汉字、字母或数字。")
        return cleaned

    @app.errorhandler(ApiError)
    def handle_api_error(error: ApiError):
        LOGGER.warning("request_id=%s event=request_rejected code=%s status=%d", getattr(g, "request_id", "-"), error.code, error.status)
        return jsonify({"error": {"code": error.code, "message": error.message}, "request_id": getattr(g, "request_id", None)}), error.status

    @app.errorhandler(Exception)
    def handle_unexpected(error: Exception):
        if isinstance(error, HTTPException):
            return error
        if request.path.startswith("/api/"):
            LOGGER.exception("request_id=%s event=unhandled_error", getattr(g, "request_id", "-"))
            return jsonify({"error": {"code": "INTERNAL_ERROR", "message": "服务处理失败，请根据请求编号查看日志。"}, "request_id": getattr(g, "request_id", None)}), 500
        raise error

    @app.get("/")
    def index():
        return render_template("index.html", model_version=bundle.version)

    @app.get("/api/health")
    def health():
        return jsonify({"status": "ok", "model_loaded": True, "model_version": bundle.version})

    @app.get("/api/model-info")
    def model_info():
        return jsonify(service.model_info())

    @app.post("/api/compare")
    def compare():
        data = payload()
        title_a = validate_title(data.get("title_a"), "标题 A")
        title_b = validate_title(data.get("title_b"), "标题 B")
        return jsonify(service.compare(title_a, title_b, g.request_id))

    @app.post("/api/similar")
    def similar():
        data = payload()
        title = validate_title(data.get("title"), "标题")
        top_k = data.get("top_k", 10)
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 50:
            raise ApiError("INVALID_TOP_K", "top_k 必须是 1～50 的整数。")
        return jsonify(service.similar(title, top_k, g.request_id))

    @app.get("/api/clusters")
    def clusters():
        return jsonify(service.cluster_overview())

    return app
