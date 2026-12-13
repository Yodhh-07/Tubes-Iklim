"""Skrip build Python untuk menyinkronkan aset statis ke public/ (Vercel) dan docs/ (GitHub Pages)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from clustering import build_full_analysis_payload, load_and_validate_csv

ROOT_DIR = Path(__file__).parent
DATA_CSV = ROOT_DIR / "data" / "iklim_lampung.csv"
PUBLIC_DIR = ROOT_DIR / "public"
DOCS_DIR = ROOT_DIR / "docs"


def build() -> None:
    """Menyalin dataset dan menghasilkan ringkasan analisis K-Means Python ke public/data dan docs/data."""
    if not DATA_CSV.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {DATA_CSV}")

    rows, warnings = load_and_validate_csv(DATA_CSV)
    if rows is None:
        raise RuntimeError("Gagal memvalidasi CSV: " + "; ".join(warnings))

    payload = build_full_analysis_payload(rows, mode="agregasi_wilayah", n_clusters=3)
    json_text = json.dumps(payload, indent=2, ensure_ascii=False)

    for target_root in (DOCS_DIR, PUBLIC_DIR):
        data_dir = target_root / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(DATA_CSV, data_dir / "iklim_lampung.csv")
        (data_dir / "precomputed_summary.json").write_text(json_text, encoding="utf-8")

    print(f"Build selesai ({len(rows)} baris): sinkron ke docs/data dan public/data")


if __name__ == "__main__":
    build()
