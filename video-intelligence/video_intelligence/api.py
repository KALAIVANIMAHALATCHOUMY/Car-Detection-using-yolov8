"""Local-only Flask API for user-initiated video analysis."""

import os
import tempfile
import uuid
from pathlib import Path

from flask import Flask, jsonify, request
from werkzeug.exceptions import RequestEntityTooLarge

from .detector import InvalidVideoError, analyze_video

ALLOWED_VIDEO_EXTENSIONS = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".webm"}
UPLOAD_DIRECTORY = Path(tempfile.gettempdir()) / "frame-video-intelligence"


def create_app() -> Flask:
    max_upload_mb = int(os.getenv("FRAME_MAX_UPLOAD_MB", "100"))
    allowed_origins = {
        origin.strip()
        for origin in os.getenv(
            "FRAME_APP_ORIGINS",
            "http://localhost:8080,http://127.0.0.1:8080,http://localhost:8501,http://127.0.0.1:8501",
        ).split(",")
        if origin.strip()
    }

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = max_upload_mb * 1024 * 1024

    @app.after_request
    def local_cors(response):
        origin = request.headers.get("Origin")
        if origin and origin in allowed_origins:
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
            response.headers["Access-Control-Allow-Headers"] = "Content-Type"
            response.headers["Vary"] = "Origin"
        return response

    @app.errorhandler(RequestEntityTooLarge)
    def request_too_large(_error):
        return jsonify(error=f"Video exceeds the {max_upload_mb} MB upload limit."), 413

    @app.get("/health")
    def health():
        return jsonify(status="ok", service="frame-video-analysis")

    @app.route("/api/analyze", methods=["POST", "OPTIONS"])
    def analyze():
        origin = request.headers.get("Origin")
        if origin and origin not in allowed_origins:
            return jsonify(error="This local service does not accept requests from that website."), 403
        if request.method == "OPTIONS":
            return "", 204
        upload = request.files.get("video")
        if upload is None or not upload.filename:
            return jsonify(error="Choose a video file to analyze."), 400

        extension = Path(upload.filename).suffix.lower()
        if extension not in ALLOWED_VIDEO_EXTENSIONS:
            return jsonify(error="Use an MP4, MOV, AVI, MKV, M4V, or WebM video."), 415

        UPLOAD_DIRECTORY.mkdir(mode=0o700, parents=True, exist_ok=True)
        upload_path = UPLOAD_DIRECTORY / f"{uuid.uuid4().hex}{extension}"
        try:
            upload.save(upload_path)
            events = analyze_video(upload_path)
            return jsonify(events=events)
        except InvalidVideoError as error:
            return jsonify(error=str(error)), 422
        except Exception:
            app.logger.exception("Video analysis failed")
            return jsonify(error="The video could not be analyzed. Check the local detector setup and try again."), 500
        finally:
            upload_path.unlink(missing_ok=True)

    return app
