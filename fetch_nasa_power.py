"""Pengambil data satelit iklim bulanan NASA POWER per Kabupaten/Kota di Provinsi Lampung."""

from __future__ import annotations

import argparse
import calendar
from pathlib import Path
from typing import Any, Dict, List, Tuple

import requests

from clustering import rows_to_csv_text

NASA_POWER_MONTHLY_URL = "https://power.larc.nasa.gov/api/temporal/monthly/point"

# Koordinat 15 Kabupaten/Kota di Provinsi Lampung
LAMPUNG_REGIONS: Dict[str, Tuple[float, float]] = {
    "Bandar Lampung": (-5.40, 105.27),
    "Lampung Barat": (-5.02, 104.10),
    "Lampung Selatan": (-5.56, 105.55),
    "Lampung Tengah": (-4.87, 105.27),
    "Lampung Timur": (-5.10, 105.68),
    "Lampung Utara": (-4.82, 104.80),
    "Mesuji": (-3.93, 105.37),
    "Metro": (-5.11, 105.31),
    "Pesawaran": (-5.42, 105.07),
    "Pesisir Barat": (-5.19, 103.93),
    "Pringsewu": (-5.36, 104.98),
    "Tanggamus": (-5.38, 104.62),
    "Tulang Bawang": (-4.20, 105.58),
    "Tulang Bawang Barat": (-4.43, 105.05),
    "Way Kanan": (-4.45, 104.53),
}


def fetch_region_monthly(
    region_name: str,
    lat: float,
    lon: float,
    start_year: int,
    end_year: int,
    timeout: int = 30,
) -> List[Dict[str, Any]]:
    """Mengambil data bulanan PRECTOTCORR, RH2M, T2M dari NASA POWER API untuk satu wilayah."""
    params = {
        "parameters": "PRECTOTCORR,RH2M,T2M",
        "community": "AG",
        "longitude": lon,
        "latitude": lat,
        "start": str(start_year),
        "end": str(end_year),
        "format": "JSON",
    }
    resp = requests.get(NASA_POWER_MONTHLY_URL, params=params, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()

    param_data = payload["properties"]["parameter"]
    rain_daily_map = param_data.get("PRECTOTCORR", {})
    humidity_map = param_data.get("RH2M", {})
    temp_map = param_data.get("T2M", {})

    rows: List[Dict[str, Any]] = []
    for ym_key in sorted(rain_daily_map.keys()):
        if len(ym_key) != 6 or not ym_key.isdigit():
            continue
        year = int(ym_key[:4])
        month = int(ym_key[4:6])
        if month < 1 or month > 12:
            continue

        rain_daily = float(rain_daily_map.get(ym_key, -999))
        humidity = float(humidity_map.get(ym_key, -999))
        temp = float(temp_map.get(ym_key, -999))

        # Abaikan nilai sentinel NASA POWER (-999)
        if rain_daily <= -900 or humidity <= -900 or temp <= -900:
            continue

        days_in_month = calendar.monthrange(year, month)[1]
        total_rain = round(rain_daily * days_in_month, 2)

        rows.append(
            {
                "Kabupaten_Kota": region_name,
                "Latitude": lat,
                "Longitude": lon,
                "Tahun": year,
                "Bulan": month,
                "Periode_Bulan": f"{year}-{month:02d}",
                "Total_Curah_Hujan_mm": total_rain,
                "Rata_Rata_Curah_Hujan_Harian_mm": round(rain_daily, 2),
                "Rata_Rata_Kelembapan_Persen": round(humidity, 2),
                "Rata_Rata_Suhu_Celcius": round(temp, 2),
            }
        )
    return rows


def fetch_lampung_nasa_power(start_year: int = 2016, end_year: int = 2025) -> List[Dict[str, Any]]:
    """Mengambil data NASA POWER untuk seluruh 15 Kabupaten/Kota di Lampung."""
    all_rows: List[Dict[str, Any]] = []
    for region_name, (lat, lon) in LAMPUNG_REGIONS.items():
        all_rows.extend(fetch_region_monthly(region_name, lat, lon, start_year, end_year))

    all_rows.sort(key=lambda r: (r["Kabupaten_Kota"], r["Tahun"], r["Bulan"]))
    return all_rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unduh data satelit iklim bulanan NASA POWER untuk 15 Kab/Kota di Lampung."
    )
    parser.add_argument("--start", type=int, default=2016, help="Tahun awal (default: 2016)")
    parser.add_argument("--end", type=int, default=2025, help="Tahun akhir (default: 2025)")
    parser.add_argument(
        "--output",
        type=str,
        default="data/iklim_lampung_10tahun.csv",
        help="Path file CSV keluaran",
    )
    args = parser.parse_args()

    print(f"Mengambil data NASA POWER Lampung ({args.start}-{args.end}) untuk 15 Kab/Kota...")
    rows = fetch_lampung_nasa_power(start_year=args.start, end_year=args.end)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(rows_to_csv_text(rows), encoding="utf-8")
    print(f"Selesai! {len(rows)} baris tersimpan ke {output_path}")


if __name__ == "__main__":
    main()
