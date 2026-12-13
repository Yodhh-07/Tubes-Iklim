"""Modul pemrosesan data iklim NASA POWER, K-Means Clustering, dan analisis temporal Lampung.

Dirancang ringan berbasis NumPy + stdlib csv agar berjalan cepat dan hemat ukuran
di Vercel Serverless Python, serta otomatis memanfaatkan scikit-learn jika tersedia.
"""

from __future__ import annotations

import csv
import io
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    from sklearn.cluster import KMeans as SklearnKMeans
    from sklearn.decomposition import PCA as SklearnPCA
    from sklearn.metrics import silhouette_score as sklearn_silhouette_score
    from sklearn.preprocessing import StandardScaler as SklearnStandardScaler

    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

REQUIRED_COLUMNS = [
    "Kabupaten_Kota",
    "Latitude",
    "Longitude",
    "Total_Curah_Hujan_mm",
    "Rata_Rata_Curah_Hujan_Harian_mm",
    "Rata_Rata_Kelembapan_Persen",
    "Rata_Rata_Suhu_Celcius",
]

FEATURE_LABELS: Dict[str, str] = {
    "Total_Curah_Hujan_mm": "Total Curah Hujan (mm/bulan)",
    "Rata_Rata_Curah_Hujan_Harian_mm": "Curah Hujan Harian (mm/hari)",
    "Rata_Rata_Kelembapan_Persen": "Kelembapan Rata-Rata (%)",
    "Rata_Rata_Suhu_Celcius": "Suhu Rata-Rata (°C)",
}

DEFAULT_FEATURES = [
    "Total_Curah_Hujan_mm",
    "Rata_Rata_Curah_Hujan_Harian_mm",
    "Rata_Rata_Kelembapan_Persen",
    "Rata_Rata_Suhu_Celcius",
]

PALETTE_2: List[Tuple[str, str]] = [
    ("Oranye", "#EA580C"),
    ("Biru", "#2563EB"),
]

PALETTE_MULTI: List[Tuple[str, str]] = [
    ("Oranye", "#EA580C"),
    ("Hijau", "#16A34A"),
    ("Biru", "#2563EB"),
    ("Ungu", "#7C3AED"),
    ("Merah", "#DC2626"),
    ("Toska", "#0D9488"),
]

SEASON_MONTHS: Dict[str, List[int]] = {
    "semua": list(range(1, 13)),
    "hujan": [11, 12, 1, 2, 3],
    "kemarau": [6, 7, 8, 9],
    "pancaroba": [4, 5, 10],
}


@dataclass
class ClusterExplanation:
    """Profil kuantitatif dan interpretasi untuk satu cluster."""

    cluster_id: int
    cluster_name: str
    color_name: str
    color_hex: str
    judul_kategori: str
    members: List[str]
    member_count: int
    mean_rain_total: float
    min_rain_total: float
    max_rain_total: float
    mean_rain_daily: float
    mean_humidity: float
    min_humidity: float
    max_humidity: float
    mean_temp: float
    min_temp: float
    max_temp: float
    ringkasan: str
    implikasi: str


def get_cluster_palette(k: int) -> List[Tuple[str, str]]:
    """Mengembalikan daftar (nama_warna, kode_hex) sesuai jumlah cluster k."""
    if k == 2:
        return PALETTE_2
    return PALETTE_MULTI[:k]


def _to_float(val: Any) -> Optional[float]:
    try:
        num = float(val)
        return num if math.isfinite(num) else None
    except (TypeError, ValueError):
        return None


def _to_int(val: Any) -> Optional[int]:
    num = _to_float(val)
    return int(round(num)) if num is not None else None


def load_and_validate_csv(source: Any) -> Tuple[Optional[List[Dict[str, Any]]], List[str]]:
    """Membaca dan memvalidasi CSV iklim menjadi daftar dictionary terstruktur."""
    try:
        if isinstance(source, (str, Path)):
            text = Path(source).read_text(encoding="utf-8-sig")
        elif hasattr(source, "read"):
            raw = source.read()
            text = raw.decode("utf-8-sig") if isinstance(raw, bytes) else str(raw)
        else:
            return None, ["Format sumber CSV tidak dikenali."]
    except Exception as exc:
        return None, [f"Gagal membaca file CSV: {exc}"]

    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        return None, ["File CSV kosong atau tidak memiliki header kolom."]

    headers = [str(h).strip() for h in reader.fieldnames]
    missing = [col for col in REQUIRED_COLUMNS if col not in headers]
    if missing:
        return None, ["Kolom wajib tidak ditemukan di CSV: " + ", ".join(missing)]

    numeric_cols = [
        "Latitude",
        "Longitude",
        "Total_Curah_Hujan_mm",
        "Rata_Rata_Curah_Hujan_Harian_mm",
        "Rata_Rata_Kelembapan_Persen",
        "Rata_Rata_Suhu_Celcius",
    ]

    rows: List[Dict[str, Any]] = []
    skipped = 0
    for raw_row in reader:
        row = {str(k).strip(): (v.strip() if isinstance(v, str) else v) for k, v in raw_row.items() if k}
        region = str(row.get("Kabupaten_Kota", "")).strip()
        if not region:
            skipped += 1
            continue

        valid = True
        parsed: Dict[str, Any] = {"Kabupaten_Kota": region}
        for col in numeric_cols:
            val = _to_float(row.get(col))
            if val is None:
                valid = False
                break
            parsed[col] = val

        if not valid:
            skipped += 1
            continue

        yr = _to_int(row.get("Tahun"))
        mo = _to_int(row.get("Bulan"))
        if yr is not None:
            parsed["Tahun"] = yr
        if mo is not None:
            parsed["Bulan"] = mo

        period = str(row.get("Periode_Bulan", "")).strip()
        if period:
            parsed["Periode_Bulan"] = period
        elif yr is not None and mo is not None:
            parsed["Periode_Bulan"] = f"{yr}-{mo:02d}"
        else:
            parsed["Periode_Bulan"] = "Tidak Diketahui"

        rows.append(parsed)

    if not rows:
        return None, ["Tidak ada baris data valid setelah membersihkan nilai kosong."]

    warnings: List[str] = []
    if skipped > 0:
        warnings.append(f"{skipped} baris dilewati karena nilai kosong atau format angka tidak valid.")
    return rows, warnings


def rows_to_csv_text(rows: List[Dict[str, Any]]) -> str:
    """Mengonversi list dictionary iklim kembali ke teks CSV."""
    if not rows:
        return ""
    fieldnames = [
        "Kabupaten_Kota",
        "Latitude",
        "Longitude",
        "Tahun",
        "Bulan",
        "Periode_Bulan",
        "Total_Curah_Hujan_mm",
        "Rata_Rata_Curah_Hujan_Harian_mm",
        "Rata_Rata_Kelembapan_Persen",
        "Rata_Rata_Suhu_Celcius",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def compute_data_profile(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Menyusun statistik deskriptif dataset untuk bagian Sumber & Bentuk Data."""
    years = sorted({int(r["Tahun"]) for r in rows if "Tahun" in r})
    periods = sorted({str(r["Periode_Bulan"]) for r in rows if r.get("Periode_Bulan")})
    regions = sorted({r["Kabupaten_Kota"] for r in rows})

    stats: Dict[str, Dict[str, float]] = {}
    for col in DEFAULT_FEATURES:
        arr = np.array([r[col] for r in rows], dtype=float)
        stats[col] = {
            "min": round(float(np.min(arr)), 2),
            "max": round(float(np.max(arr)), 2),
            "mean": round(float(np.mean(arr)), 2),
            "std": round(float(np.std(arr, ddof=0)), 2),
        }

    return {
        "total_rows": len(rows),
        "total_regions": len(regions),
        "regions": regions,
        "years": years,
        "periods": periods,
        "period_start": periods[0] if periods else None,
        "period_end": periods[-1] if periods else None,
        "columns": list(rows[0].keys()) if rows else [],
        "stats": stats,
    }


def prepare_clustering_data(
    rows: List[Dict[str, Any]],
    mode: str = "agregasi_wilayah",
    selected_years: Optional[List[int]] = None,
    selected_period: Optional[str] = None,
    season: str = "semua",
) -> List[Dict[str, Any]]:
    """Menyiapkan tabel 1 baris per Kabupaten/Kota sesuai mode analisis dan filter waktu."""
    filtered = rows
    if mode == "periode_spesifik" and selected_period:
        filtered = [r for r in filtered if r.get("Periode_Bulan") == selected_period]
    else:
        if selected_years:
            yr_set = {int(y) for y in selected_years}
            filtered = [r for r in filtered if r.get("Tahun") in yr_set]
        if season in SEASON_MONTHS and season != "semua":
            mo_set = set(SEASON_MONTHS[season])
            filtered = [r for r in filtered if r.get("Bulan") in mo_set]

    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for r in filtered:
        grouped.setdefault(r["Kabupaten_Kota"], []).append(r)

    agg_rows: List[Dict[str, Any]] = []
    for region in sorted(grouped.keys()):
        items = grouped[region]
        agg_rows.append(
            {
                "Kabupaten_Kota": region,
                "Latitude": float(np.mean([x["Latitude"] for x in items])),
                "Longitude": float(np.mean([x["Longitude"] for x in items])),
                "Total_Curah_Hujan_mm": float(np.mean([x["Total_Curah_Hujan_mm"] for x in items])),
                "Rata_Rata_Curah_Hujan_Harian_mm": float(
                    np.mean([x["Rata_Rata_Curah_Hujan_Harian_mm"] for x in items])
                ),
                "Rata_Rata_Kelembapan_Persen": float(
                    np.mean([x["Rata_Rata_Kelembapan_Persen"] for x in items])
                ),
                "Rata_Rata_Suhu_Celcius": float(
                    np.mean([x["Rata_Rata_Suhu_Celcius"] for x in items])
                ),
                "Jumlah_Observasi": len(items),
            }
        )
    return agg_rows


def _standardize_numpy(X: np.ndarray) -> np.ndarray:
    means = np.mean(X, axis=0)
    stds = np.std(X, axis=0, ddof=0)
    stds = np.where(stds > 1e-12, stds, 1.0)
    return (X - means) / stds


def _kmeans_numpy(X: np.ndarray, k: int, n_init: int = 10, seed: int = 42) -> Tuple[np.ndarray, float]:
    """K-Means++ menggunakan NumPy yang setara dengan sklearn.cluster.KMeans."""
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    best_labels = np.zeros(n, dtype=int)
    best_inertia = float("inf")

    for _ in range(n_init):
        centroids = [X[int(rng.integers(0, n))].copy()]
        while len(centroids) < k:
            dists = np.min(
                np.stack([np.sum((X - c) ** 2, axis=1) for c in centroids], axis=1),
                axis=1,
            )
            total = float(np.sum(dists))
            if total <= 1e-12:
                centroids.append(X[int(rng.integers(0, n))].copy())
            else:
                probs = dists / total
                chosen = int(rng.choice(n, p=probs))
                centroids.append(X[chosen].copy())
        cent_arr = np.stack(centroids, axis=0)

        labels = np.zeros(n, dtype=int)
        for _iter in range(100):
            dists = np.sum((X[:, None, :] - cent_arr[None, :, :]) ** 2, axis=2)
            new_labels = np.argmin(dists, axis=1)
            if np.array_equal(new_labels, labels) and _iter > 0:
                break
            labels = new_labels
            for c in range(k):
                mask = labels == c
                if np.any(mask):
                    cent_arr[c] = np.mean(X[mask], axis=0)

        inertia = float(np.sum((X - cent_arr[labels]) ** 2))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()

    return best_labels, best_inertia


def _silhouette_numpy(X: np.ndarray, labels: np.ndarray) -> Optional[float]:
    unique = np.unique(labels)
    n = X.shape[0]
    if len(unique) < 2 or len(unique) >= n:
        return None

    dist_mat = np.sqrt(np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=2))
    scores = []
    for i in range(n):
        own = labels[i]
        same_mask = (labels == own) & (np.arange(n) != i)
        a = float(np.mean(dist_mat[i, same_mask])) if np.any(same_mask) else 0.0
        b = min(
            float(np.mean(dist_mat[i, labels == other]))
            for other in unique
            if other != own
        )
        denom = max(a, b)
        scores.append((b - a) / denom if denom > 0 else 0.0)
    return float(np.mean(scores))


def _pca_2d_numpy(X: np.ndarray) -> Tuple[np.ndarray, List[float]]:
    cov = np.cov(X, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[idx], 0.0)
    eigenvectors = eigenvectors[:, idx]
    coords = X @ eigenvectors[:, :2]
    total_var = float(np.sum(eigenvalues)) or 1.0
    explained = [
        round(float(eigenvalues[0] / total_var * 100.0), 2),
        round(float(eigenvalues[1] / total_var * 100.0), 2),
    ]
    return coords, explained


def _fit_kmeans_and_silhouette(X_scaled: np.ndarray, k: int) -> Tuple[np.ndarray, float, Optional[float]]:
    if HAS_SKLEARN:
        model = SklearnKMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(X_scaled)
        sil = None
        if 2 <= k < len(X_scaled) and len(np.unique(labels)) > 1:
            sil = float(sklearn_silhouette_score(X_scaled, labels))
        return labels, float(model.inertia_), sil

    labels, inertia = _kmeans_numpy(X_scaled, k=k, n_init=10, seed=42)
    sil = _silhouette_numpy(X_scaled, labels) if 2 <= k < len(X_scaled) else None
    return labels, inertia, sil


def evaluate_k_range(X_scaled: np.ndarray, k_max: int) -> List[Dict[str, Any]]:
    """Menghitung Inertia (Elbow Method) dan Silhouette Score untuk k = 1..k_max."""
    records: List[Dict[str, Any]] = []
    for k in range(1, k_max + 1):
        _labels, inertia, sil = _fit_kmeans_and_silhouette(X_scaled, k)
        records.append(
            {
                "k": k,
                "inertia": round(inertia, 4),
                "silhouette": round(sil, 4) if sil is not None else None,
            }
        )
    return records


def _classify_level(value: float, global_mean: float, global_std: float) -> str:
    if global_std <= 1e-9:
        return "sedang"
    z = (value - global_mean) / global_std
    if z >= 0.45:
        return "tinggi"
    if z <= -0.45:
        return "rendah"
    return "sedang"


def _build_cluster_explanations(
    records: List[Dict[str, Any]], k: int
) -> List[ClusterExplanation]:
    palette = get_cluster_palette(k)

    rain_vals = np.array([r["Total_Curah_Hujan_mm"] for r in records], dtype=float)
    hum_vals = np.array([r["Rata_Rata_Kelembapan_Persen"] for r in records], dtype=float)
    temp_vals = np.array([r["Rata_Rata_Suhu_Celcius"] for r in records], dtype=float)

    g_rain, s_rain = float(np.mean(rain_vals)), float(np.std(rain_vals, ddof=0))
    g_hum, s_hum = float(np.mean(hum_vals)), float(np.std(hum_vals, ddof=0))
    g_temp, s_temp = float(np.mean(temp_vals)), float(np.std(temp_vals, ddof=0))

    explanations: List[ClusterExplanation] = []
    for cid in range(1, k + 1):
        sub = [r for r in records if r["Cluster"] == cid]
        if not sub:
            continue
        color_name, color_hex = palette[cid - 1]
        members = sorted(r["Kabupaten_Kota"] for r in sub)

        sub_rain = [r["Total_Curah_Hujan_mm"] for r in sub]
        sub_daily = [r["Rata_Rata_Curah_Hujan_Harian_mm"] for r in sub]
        sub_hum = [r["Rata_Rata_Kelembapan_Persen"] for r in sub]
        sub_temp = [r["Rata_Rata_Suhu_Celcius"] for r in sub]

        m_rain_total = float(np.mean(sub_rain))
        m_rain_daily = float(np.mean(sub_daily))
        m_hum = float(np.mean(sub_hum))
        m_temp = float(np.mean(sub_temp))

        rain_lvl = _classify_level(m_rain_total, g_rain, s_rain)
        hum_lvl = _classify_level(m_hum, g_hum, s_hum)
        temp_lvl = _classify_level(m_temp, g_temp, s_temp)

        rain_map = {
            "tinggi": "Curah Hujan Tinggi",
            "sedang": "Curah Hujan Sedang",
            "rendah": "Curah Hujan Lebih Rendah",
        }
        temp_map = {
            "tinggi": "Suhu Hangat",
            "sedang": "Suhu Moderat",
            "rendah": "Suhu Sejuk",
        }
        hum_desc = {
            "tinggi": "kelembapan tinggi",
            "sedang": "kelembapan moderat",
            "rendah": "kelembapan relatif lebih rendah",
        }

        judul_kategori = f"{rain_map[rain_lvl]} & {temp_map[temp_lvl]}"
        ringkasan = (
            f"Cluster {cid} ({color_name}) beranggotakan {len(members)} wilayah "
            f"({', '.join(members)}). Rata-rata total curah hujan {m_rain_total:.1f} mm/bln "
            f"({m_rain_daily:.2f} mm/hari) dibanding rata-rata provinsi {g_rain:.1f} mm/bln, "
            f"suhu rata-rata {m_temp:.2f} °C, dan {hum_desc[hum_lvl]} ({m_hum:.1f}%)."
        )

        if rain_lvl == "tinggi" and temp_lvl == "rendah":
            implikasi = (
                "Zona iklim basah dan sejuk (pegunungan/pesisir barat). Cocok untuk komoditas "
                "kopi, kakao, dan hortikultura; BPBD dan Pemda perlu memprioritaskan mitigasi longsor dan banjir."
            )
        elif rain_lvl == "tinggi":
            implikasi = (
                "Zona intensitas hujan tinggi. Pasokan air pertanian melimpah, namun perlu "
                "penguatan sistem drainase dan kesiapsiagaan genangan saat puncak musim hujan."
            )
        elif rain_lvl == "rendah" and temp_lvl == "tinggi":
            implikasi = (
                "Zona lebih hangat dan hujan relatif lebih rendah (dataran rendah/pesisir timur-selatan). "
                "Dinas Pertanian perlu mengoptimalkan irigasi dan pola tanam tahan kering saat kemarau."
            )
        elif rain_lvl == "rendah":
            implikasi = (
                "Intensitas hujan lebih rendah dibanding klaster lain. Sesuai untuk tanaman pangan "
                "atau palawija dengan pengaturan jadwal tanam berbasis kalender musim."
            )
        else:
            implikasi = (
                "Zona iklim moderat/seimbang. Relatif stabil untuk beragam aktivitas pertanian, "
                "permukiman, serta perencanaan infrastruktur wilayah."
            )

        explanations.append(
            ClusterExplanation(
                cluster_id=cid,
                cluster_name=f"Cluster {cid} ({color_name})",
                color_name=color_name,
                color_hex=color_hex,
                judul_kategori=judul_kategori,
                members=members,
                member_count=len(members),
                mean_rain_total=round(m_rain_total, 2),
                min_rain_total=round(float(min(sub_rain)), 2),
                max_rain_total=round(float(max(sub_rain)), 2),
                mean_rain_daily=round(m_rain_daily, 2),
                mean_humidity=round(m_hum, 2),
                min_humidity=round(float(min(sub_hum)), 2),
                max_humidity=round(float(max(sub_hum)), 2),
                mean_temp=round(m_temp, 2),
                min_temp=round(float(min(sub_temp)), 2),
                max_temp=round(float(max(sub_temp)), 2),
                ringkasan=ringkasan,
                implikasi=implikasi,
            )
        )
    return explanations


def run_kmeans_clustering(
    agg_rows: List[Dict[str, Any]],
    selected_features: List[str],
    n_clusters: int,
) -> Dict[str, Any]:
    """Menjalankan StandardScaler + K-Means, label deterministik, PCA 2D, dan evaluasi."""
    if len(agg_rows) < 2:
        raise ValueError("Minimal diperlukan 2 wilayah untuk melakukan clustering.")

    k = max(2, min(n_clusters, len(agg_rows) - 1))
    features = [f for f in selected_features if f in agg_rows[0]]
    if not features:
        raise ValueError("Minimal pilih 1 fitur numerik untuk K-Means Clustering.")

    X_raw = np.array([[row[f] for f in features] for row in agg_rows], dtype=float)
    if HAS_SKLEARN:
        X_scaled = SklearnStandardScaler().fit_transform(X_raw)
    else:
        X_scaled = _standardize_numpy(X_raw)

    k_max = min(8, len(agg_rows) - 1)
    eval_list = evaluate_k_range(X_scaled, k_max=k_max)

    raw_labels, inertia, sil_val = _fit_kmeans_and_silhouette(X_scaled, k)

    sort_col = "Total_Curah_Hujan_mm" if "Total_Curah_Hujan_mm" in features or "Total_Curah_Hujan_mm" in agg_rows[0] else features[0]
    raw_ids = sorted({int(lbl) for lbl in raw_labels})
    raw_ids.sort(
        key=lambda cid: float(
            np.mean([agg_rows[i][sort_col] for i, lbl in enumerate(raw_labels) if lbl == cid])
        )
    )
    remap = {old_id: idx + 1 for idx, old_id in enumerate(raw_ids)}

    pca_variance: Optional[List[float]] = None
    pca_coords: Optional[np.ndarray] = None
    if len(features) >= 2:
        if HAS_SKLEARN:
            pca = SklearnPCA(n_components=2, random_state=42)
            pca_coords = pca.fit_transform(X_scaled)
            pca_variance = [round(float(v * 100), 2) for v in pca.explained_variance_ratio_]
        else:
            pca_coords, pca_variance = _pca_2d_numpy(X_scaled)

    palette = get_cluster_palette(k)
    records: List[Dict[str, Any]] = []
    for idx, row in enumerate(agg_rows):
        cid = remap[int(raw_labels[idx])]
        color_name, color_hex = palette[cid - 1]
        rec = {
            **row,
            "Cluster": cid,
            "Warna_Cluster": color_name,
            "Hex_Warna": color_hex,
            "Label_Cluster": f"Cluster {cid} ({color_name})",
        }
        for key in ("Latitude", "Longitude", *DEFAULT_FEATURES):
            if key in rec:
                rec[key] = round(float(rec[key]), 4)
        if pca_coords is not None:
            rec["PCA_1"] = round(float(pca_coords[idx, 0]), 4)
            rec["PCA_2"] = round(float(pca_coords[idx, 1]), 4)
        records.append(rec)

    explanations = _build_cluster_explanations(records, k=k)
    cat_map = {exp.cluster_id: exp.judul_kategori for exp in explanations}
    for rec in records:
        rec["Kategori_Iklim"] = cat_map.get(rec["Cluster"], "-")

    return {
        "records": records,
        "eval": eval_list,
        "silhouette": round(sil_val, 4) if sil_val is not None else None,
        "inertia": round(inertia, 4),
        "used_features": features,
        "pca_explained_variance": pca_variance,
        "explanations": [asdict(exp) for exp in explanations],
    }


def analyze_temporal_and_climate_change(
    rows: List[Dict[str, Any]],
    selected_features: List[str],
    n_clusters: int,
) -> Dict[str, Any]:
    """Menganalisis pola musiman, transisi cluster antar-tahun, dan tren perubahan iklim."""
    seasonal_rows: List[Dict[str, Any]] = []
    for b in range(1, 13):
        m_rows = [r for r in rows if r.get("Bulan") == b]
        if not m_rows:
            continue
        musim = (
            "Musim Hujan"
            if b in SEASON_MONTHS["hujan"]
            else ("Musim Kemarau" if b in SEASON_MONTHS["kemarau"] else "Pancaroba")
        )
        seasonal_rows.append(
            {
                "bulan": b,
                "musim": musim,
                "rain_total": round(float(np.mean([r["Total_Curah_Hujan_mm"] for r in m_rows])), 2),
                "rain_daily": round(float(np.mean([r["Rata_Rata_Curah_Hujan_Harian_mm"] for r in m_rows])), 2),
                "humidity": round(float(np.mean([r["Rata_Rata_Kelembapan_Persen"] for r in m_rows])), 2),
                "temp": round(float(np.mean([r["Rata_Rata_Suhu_Celcius"] for r in m_rows])), 2),
            }
        )

    years = sorted({int(r["Tahun"]) for r in rows if "Tahun" in r})
    yearly_summary: List[Dict[str, Any]] = []
    yearly_clusters: Dict[int, Dict[str, int]] = {}

    for yr in years:
        yr_rows = [r for r in rows if r.get("Tahun") == yr]
        yearly_summary.append(
            {
                "tahun": yr,
                "mean_rain_total": round(float(np.mean([r["Total_Curah_Hujan_mm"] for r in yr_rows])), 2),
                "mean_humidity": round(float(np.mean([r["Rata_Rata_Kelembapan_Persen"] for r in yr_rows])), 2),
                "mean_temp": round(float(np.mean([r["Rata_Rata_Suhu_Celcius"] for r in yr_rows])), 2),
                "extreme_rain_months": sum(1 for r in yr_rows if r["Total_Curah_Hujan_mm"] >= 300),
            }
        )
        agg_yr = prepare_clustering_data(rows, mode="agregasi_wilayah", selected_years=[yr])
        if len(agg_yr) >= 3:
            res_yr = run_kmeans_clustering(agg_yr, selected_features, n_clusters)
            yearly_clusters[yr] = {
                rec["Kabupaten_Kota"]: int(rec["Cluster"]) for rec in res_yr["records"]
            }

    transitions: List[Dict[str, Any]] = []
    climate_trend: Dict[str, Any] = {}
    if len(years) >= 2:
        first_yr, last_yr = years[0], years[-1]
        c_first = yearly_clusters.get(first_yr, {})
        c_last = yearly_clusters.get(last_yr, {})
        for region in sorted(set(c_first.keys()) & set(c_last.keys())):
            transitions.append(
                {
                    "kabupaten_kota": region,
                    "tahun_awal": first_yr,
                    "cluster_awal": c_first[region],
                    "tahun_akhir": last_yr,
                    "cluster_akhir": c_last[region],
                    "berubah": c_first[region] != c_last[region],
                }
            )

        x_yr = np.array([item["tahun"] for item in yearly_summary], dtype=float)
        y_temp = np.array([item["mean_temp"] for item in yearly_summary], dtype=float)
        y_rain = np.array([item["mean_rain_total"] for item in yearly_summary], dtype=float)
        y_hum = np.array([item["mean_humidity"] for item in yearly_summary], dtype=float)

        climate_trend = {
            "tahun_awal": first_yr,
            "tahun_akhir": last_yr,
            "jumlah_tahun": len(years),
            "temp_slope_per_year": round(float(np.polyfit(x_yr, y_temp, 1)[0]), 4),
            "rain_slope_per_year": round(float(np.polyfit(x_yr, y_rain, 1)[0]), 2),
            "humidity_slope_per_year": round(float(np.polyfit(x_yr, y_hum, 1)[0]), 3),
            "temp_delta": round(float(y_temp[-1] - y_temp[0]), 3),
            "rain_delta": round(float(y_rain[-1] - y_rain[0]), 2),
        }

    return {
        "seasonal_pattern": seasonal_rows,
        "yearly_summary": yearly_summary,
        "cluster_transitions": transitions,
        "climate_trend": climate_trend,
    }


def build_full_analysis_payload(
    rows: List[Dict[str, Any]],
    mode: str = "agregasi_wilayah",
    selected_years: Optional[List[int]] = None,
    selected_period: Optional[str] = None,
    season: str = "semua",
    selected_features: Optional[List[str]] = None,
    n_clusters: int = 3,
) -> Dict[str, Any]:
    """Menjalankan seluruh pipeline analisis dan mengembalikan dictionary siap JSON."""
    features = selected_features or DEFAULT_FEATURES
    profile = compute_data_profile(rows)
    agg_rows = prepare_clustering_data(
        rows,
        mode=mode,
        selected_years=selected_years,
        selected_period=selected_period,
        season=season,
    )
    clustering_res = run_kmeans_clustering(agg_rows, features, n_clusters)
    temporal = analyze_temporal_and_climate_change(rows, features, n_clusters)

    return {
        "data_profile": profile,
        "clustering": clustering_res,
        "temporal": temporal,
    }
