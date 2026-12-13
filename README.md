# LampungClima (Kelompok RB-6) — Dashboard K-Means Clustering Iklim & Cuaca Lampung

Aplikasi web berbasis **Python (Flask + scikit-learn)** dan siap tayang statis di **GitHub Pages** maupun **Vercel** untuk mengelompokkan **15 Kabupaten/Kota di Provinsi Lampung** berdasarkan data iklim dan cuaca satelit **NASA POWER** menggunakan metode **K-Means Clustering**.

## Anggota Kelompok RB-6 (Kelas RB)
- **Aldi Eko Purnama**
- **Nurul Fitriyani**
- **Fazlur Yazid**
- **Arindya Salsabila Ayu**
- **Yodha Idmonia Razan**

---

## Kesesuaian Struktur Web dengan Komentar M14 (RB-6)

| Poin Komentar M14 | Implementasi di Proyek & Dashboard |
| --- | --- |
| **1. Sumber data & bentuk data** | Bagian **Sumber Data, Bentuk Data & Metodologi** menjelaskan asal data **NASA POWER** (`PRECTOTCORR`, `RH2M`, `T2M`), format panel time-series bulanan CSV (10 kolom), statistik deskriptif, dan pratinjau data mentah. |
| **2. Analisis tiap Kab/Kota (bukan 1 provinsi)** | Pemodelan, peta, tabel, dan grafik tren spesifik mencakup seluruh **15 Kabupaten/Kota** di Provinsi Lampung. |
| **3. Ambil data NASA POWER per Kab/Kota** | Tersedia skrip Python `fetch_nasa_power.py` sekaligus tombol **"Ambil Data NASA POWER 10 Tahun (2016–2025)"** langsung di dashboard web. |
| **4. Produk analisis + layanan Dashboard & Peta** | Dashboard web interaktif dilengkapi peta geospasial **Leaflet**, filter mode agregasi/snapshot, slider `k`, evaluasi Elbow & Silhouette, scatter 2D, PCA 2D, dan export CSV. |
| **5. Manfaat klastering & penerima manfaat** | Bagian khusus menjelaskan nilai guna K-Means & dashboard peta serta 3 kelompok penerima manfaat utama (Dinas Pertanian & Petani, BPBD & Pemda, Perencana Infrastruktur & Peneliti). |
| **6. Data multi-waktu (10 tahun), musim & *climate change*** | Bagian **Analisis Temporal, Pola Musim & Perubahan Iklim** menampilkan siklus Musim Hujan–Kemarau–Pancaroba, tren suhu/hujan tahunan, perpindahan klaster antar-tahun, serta dukungan unduh 10 tahun data NASA POWER. |
| **7. Publikasi permanen (GitHub Pages / Vercel, bukan Streamlit)** | Tidak menggunakan Streamlit. Folder `docs/` + `.github/workflows/deploy-pages.yml` siap langsung untuk **GitHub Pages** (selalu aktif), sementara `app.py` + `vercel.json` mendukung **Python Flask** di lokal maupun **Vercel**. |

---

## Struktur Proyek

```text
lampung-iklim-kmeans/
├── api/
│   └── index.py                        # Entrypoint Serverless Python untuk Vercel
├── app.py                              # Server Web Python (Flask) & REST API (/api/analyze, /api/nasa-power)
├── clustering.py                       # Pipeline K-Means (NumPy / scikit-learn opsional), PCA, Silhouette & temporal
├── fetch_nasa_power.py                 # Pengambil data satelit NASA POWER untuk 15 Kab/Kota Lampung
├── build_pages.py                      # Skrip sinkronisasi aset ke public/ (Vercel) dan docs/ (GitHub Pages)
├── requirements.txt                    # Dependensi ringan untuk Vercel (Flask, NumPy, Requests)
├── requirements-local.txt              # Dependensi lengkap lokal (tambah scikit-learn & gunicorn)
├── vercel.json                         # Konfigurasi routing & serverless function Vercel
├── .github/
│   └── workflows/
│       └── deploy-pages.yml            # GitHub Actions otomatis menjalankan Python & deploy ke GitHub Pages
├── data/
│   └── iklim_lampung.csv               # Dataset iklim Lampung 15 Kab/Kota (2024–2025, 360 baris)
├── public/                             # Aset statis CDN untuk Vercel (dan dilayani Flask lokal)
│   ├── index.html
│   ├── css/style.css
│   ├── js/kmeans.js
│   ├── js/app.js
│   └── data/iklim_lampung.csv
└── docs/                               # Aset statis untuk GitHub Pages
    ├── index.html
    ├── css/style.css
    ├── js/kmeans.js
    ├── js/app.js
    └── data/iklim_lampung.csv
```

---

## Cara Menjalankan di Lokal (Python)

1. Pastikan **Python 3.10+** sudah terpasang.
2. Masuk ke folder proyek lalu pasang dependensi:
   ```bash
   pip install -r requirements.txt
   ```
   *(Opsional, jika ingin memakai engine `scikit-learn` secara lokal: `pip install -r requirements-local.txt`)*
3. (Opsional) Jika ingin mengunduh data satelit **10 tahun terakhir (2016–2025)** via CLI Python:
   ```bash
   python fetch_nasa_power.py --start 2016 --end 2025 --output data/iklim_lampung.csv
   python build_pages.py
   ```
4. Jalankan server web Python Flask:
   ```bash
   python app.py
   ```
5. Buka browser ke `http://localhost:5000`.

---

## Cara Deploy ke Vercel (Python Serverless + CDN)

Struktur proyek sudah mengikuti standar resmi **Vercel Python Flask** (`api/index.py` + `public/` + `vercel.json`) dengan `requirements.txt` yang ringan (`flask`, `numpy`, `requests`) agar build cepat dan aman dari batas ukuran fungsi serverless:

1. Push seluruh isi folder proyek ini ke repository GitHub Anda.
2. Login ke [vercel.com](https://vercel.com/) → klik **Add New… → Project** → pilih repository GitHub Anda.
3. Pada pengaturan proyek Vercel, biarkan **Framework Preset: Other** dan **Root Directory: `./`** (jangan ubah Output Directory karena `public/` dan `api/index.py` otomatis dikenali melalui `vercel.json`).
4. Klik **Deploy**. Endpoint Python (`/api/health`, `/api/analyze`, `/api/nasa-power`) dan frontend di `public/` akan aktif online.

---

## Cara Alternatif: GitHub Pages

1. Setelah push ke GitHub, buka **Settings → Pages** di repository GitHub Anda.
2. Pilih **Source: GitHub Actions** (memakai `.github/workflows/deploy-pages.yml`) **atau** pilih **Deploy from a branch → `main` → `/docs`**.
3. Link publik GitHub Pages (`https://<username>.github.io/<nama-repo>/`) akan selalu aktif 24/7.
