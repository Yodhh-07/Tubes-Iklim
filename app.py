"""Aplikasi Web Python (Flask) untuk Dashboard Clustering Iklim & Cuaca Provinsi Lampung.

Mendukung deployment Vercel Serverless (via api/index.py + public/) maupun lokal (python app.py).
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict

from flask import Flask, jsonify, request, send_from_directory

from clustering import (
    DEFAULT_FEATURES,
    HAS_SKLEARN,
    build_full_analysis_payload,
    load_and_validate_csv,
    rows_to_csv_text,
)
from fetch_nasa_power import fetch_lampung_nasa_power

BASE_DIR = Path(__file__).resolve().parent
PUBLIC_DIR = BASE_DIR / "public"
DOCS_DIR = BASE_DIR / "docs"
STATIC_DIR = PUBLIC_DIR if PUBLIC_DIR.exists() else DOCS_DIR
DEFAULT_CSV_PATH = BASE_DIR / "data" / "iklim_lampung.csv"

app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="")


@app.route("/")
def serve_index():
    """Menyajikan halaman utama dashboard web."""
    return send_from_directory(STATIC_DIR, "index.html")


@app.route("/api/health", methods=["GET"])
def api_health():
    """Endpoint cek status backend Python."""
    engine = "python-flask-scikit-learn" if HAS_SKLEARN else "python-flask-numpy"
    return jsonify({"status": "ok", "engine": engine})


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    """Menjalankan pipeline K-Means Clustering Python pada data bawaan atau CSV unggahan."""
    body: Dict[str, Any] = request.get_json(silent=True) or {}

    csv_text = body.get("csv_text")
    source: Any = io.StringIO(csv_text) if csv_text else DEFAULT_CSV_PATH

    rows, messages = load_and_validate_csv(source)
    if rows is None:
        return jsonify({"error": "; ".join(messages)}), 400

    mode = body.get("mode", "agregasi_wilayah")
    selected_years = body.get("selected_years") or None
    selected_period = body.get("selected_period") or None
    season = body.get("season", "semua")
    selected_features = body.get("selected_features") or DEFAULT_FEATURES
    n_clusters = int(body.get("n_clusters", 3))

    try:
        payload = build_full_analysis_payload(
            rows=rows,
            mode=mode,
            selected_years=selected_years,
            selected_period=selected_period,
            season=season,
            selected_features=selected_features,
            n_clusters=n_clusters,
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    payload["warnings"] = messages
    payload["raw_rows"] = rows
    payload["engine"] = "python"
    return jsonify(payload)


@app.route("/api/nasa-power", methods=["POST"])
def api_nasa_power():
    """Mengambil data satelit NASA POWER per Kabupaten/Kota dan langsung menganalisisnya."""
    body: Dict[str, Any] = request.get_json(silent=True) or {}
    start_year = int(body.get("start_year", 2016))
    end_year = int(body.get("end_year", 2025))

    if start_year > end_year or (end_year - start_year) > 20:
        return jsonify({"error": "Rentang tahun tidak valid (maksimal 20 tahun)."}), 400

    try:
        rows = fetch_lampung_nasa_power(start_year=start_year, end_year=end_year)
    except Exception as exc:
        return jsonify({"error": f"Gagal mengambil data NASA POWER: {exc}"}), 502

    if not rows:
        return jsonify({"error": "Data NASA POWER kosong untuk rentang tahun tersebut."}), 404

    n_clusters = int(body.get("n_clusters", 3))
    selected_features = body.get("selected_features") or DEFAULT_FEATURES
    payload = build_full_analysis_payload(
        rows=rows,
        mode="agregasi_wilayah",
        selected_features=selected_features,
        n_clusters=n_clusters,
    )
    payload["csv_text"] = rows_to_csv_text(rows)
    payload["raw_rows"] = rows
    payload["engine"] = "python-nasa-power"
    return jsonify(payload)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
