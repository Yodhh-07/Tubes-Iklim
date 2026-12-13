/**
 * Engine K-Means Clustering, PCA 2D, Silhouette Score, dan Analisis Temporal (JavaScript).
 * Digunakan otomatis sebagai fallback penuh ketika dashboard dijalankan secara statis
 * di GitHub Pages (tanpa backend Flask), dengan algoritma setara clustering.py.
 */

const FEATURE_LABELS = {
  Total_Curah_Hujan_mm: "Total Curah Hujan (mm/bln)",
  Rata_Rata_Curah_Hujan_Harian_mm: "Curah Hujan Harian (mm/hari)",
  Rata_Rata_Kelembapan_Persen: "Kelembapan (%)",
  Rata_Rata_Suhu_Celcius: "Suhu (°C)",
};

const DEFAULT_FEATURES = [
  "Total_Curah_Hujan_mm",
  "Rata_Rata_Curah_Hujan_Harian_mm",
  "Rata_Rata_Kelembapan_Persen",
  "Rata_Rata_Suhu_Celcius",
];

const PALETTE_2 = [
  ["Oranye", "#EA580C"],
  ["Biru", "#2563EB"],
];

const PALETTE_MULTI = [
  ["Oranye", "#EA580C"],
  ["Hijau", "#16A34A"],
  ["Biru", "#2563EB"],
  ["Ungu", "#7C3AED"],
  ["Merah", "#DC2626"],
  ["Toska", "#0D9488"],
];

const SEASON_MONTHS = {
  semua: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
  hujan: [11, 12, 1, 2, 3],
  kemarau: [6, 7, 8, 9],
  pancaroba: [4, 5, 10],
};

function getPalette(k) {
  return k === 2 ? PALETTE_2 : PALETTE_MULTI.slice(0, k);
}

function parseCSV(csvText) {
  const lines = csvText
    .replace(/\r\n/g, "\n")
    .replace(/\r/g, "\n")
    .split("\n")
    .filter((l) => l.trim().length > 0);
  if (lines.length < 2) {
    throw new Error("CSV kosong atau hanya berisi header.");
  }
  const headers = lines[0].split(",").map((h) => h.trim());
  const required = [
    "Kabupaten_Kota",
    "Latitude",
    "Longitude",
    "Total_Curah_Hujan_mm",
    "Rata_Rata_Curah_Hujan_Harian_mm",
    "Rata_Rata_Kelembapan_Persen",
    "Rata_Rata_Suhu_Celcius",
  ];
  const missing = required.filter((col) => !headers.includes(col));
  if (missing.length > 0) {
    throw new Error("Kolom wajib tidak ditemukan: " + missing.join(", "));
  }

  const rows = [];
  for (let i = 1; i < lines.length; i++) {
    const vals = lines[i].split(",");
    if (vals.length < headers.length) continue;
    const obj = {};
    headers.forEach((h, idx) => {
      obj[h] = (vals[idx] || "").trim();
    });

    const numericCols = [
      "Latitude",
      "Longitude",
      "Total_Curah_Hujan_mm",
      "Rata_Rata_Curah_Hujan_Harian_mm",
      "Rata_Rata_Kelembapan_Persen",
      "Rata_Rata_Suhu_Celcius",
    ];
    let valid = Boolean(obj.Kabupaten_Kota);
    for (const col of numericCols) {
      const n = Number(obj[col]);
      if (!Number.isFinite(n)) {
        valid = false;
        break;
      }
      obj[col] = n;
    }
    if (!valid) continue;

    if (obj.Tahun !== undefined && obj.Tahun !== "") obj.Tahun = Number(obj.Tahun);
    if (obj.Bulan !== undefined && obj.Bulan !== "") obj.Bulan = Number(obj.Bulan);
    if (!obj.Periode_Bulan && Number.isFinite(obj.Tahun) && Number.isFinite(obj.Bulan)) {
      obj.Periode_Bulan = `${obj.Tahun}-${String(obj.Bulan).padStart(2, "0")}`;
    }
    rows.push(obj);
  }
  return rows;
}

function mean(arr) {
  return arr.reduce((a, b) => a + b, 0) / arr.length;
}

function stdPop(arr, m) {
  const mu = m !== undefined ? m : mean(arr);
  const variance = arr.reduce((acc, v) => acc + (v - mu) ** 2, 0) / arr.length;
  return Math.sqrt(variance);
}

function standardizeMatrix(matrix) {
  const n = matrix.length;
  const d = matrix[0].length;
  const means = new Array(d).fill(0);
  const stds = new Array(d).fill(1);

  for (let j = 0; j < d; j++) {
    const col = matrix.map((r) => r[j]);
    const mu = mean(col);
    const sd = stdPop(col, mu);
    means[j] = mu;
    stds[j] = sd > 1e-12 ? sd : 1;
  }

  return matrix.map((row) => row.map((v, j) => (v - means[j]) / stds[j]));
}

function mulberry32(seed) {
  let t = seed >>> 0;
  return function () {
    t += 0x6d2b79f5;
    let r = Math.imul(t ^ (t >>> 15), 1 | t);
    r ^= r + Math.imul(r ^ (r >>> 7), 61 | r);
    return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
  };
}

function sqDist(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) {
    const diff = a[i] - b[i];
    s += diff * diff;
  }
  return s;
}

function fitKMeansSingle(X, k, rng) {
  const n = X.length;
  const d = X[0].length;

  // K-Means++ initialization
  const centroids = [X[Math.floor(rng() * n)].slice()];
  while (centroids.length < k) {
    const dists = X.map((pt) => Math.min(...centroids.map((c) => sqDist(pt, c))));
    const total = dists.reduce((a, b) => a + b, 0);
    if (total <= 1e-12) {
      centroids.push(X[Math.floor(rng() * n)].slice());
      continue;
    }
    let target = rng() * total;
    let chosen = n - 1;
    for (let i = 0; i < n; i++) {
      target -= dists[i];
      if (target <= 0) {
        chosen = i;
        break;
      }
    }
    centroids.push(X[chosen].slice());
  }

  let labels = new Array(n).fill(0);
  for (let iter = 0; iter < 100; iter++) {
    let changed = false;
    for (let i = 0; i < n; i++) {
      let bestC = 0;
      let bestD = Infinity;
      for (let c = 0; c < k; c++) {
        const dist = sqDist(X[i], centroids[c]);
        if (dist < bestD) {
          bestD = dist;
          bestC = c;
        }
      }
      if (labels[i] !== bestC) {
        labels[i] = bestC;
        changed = true;
      }
    }

    const sums = Array.from({ length: k }, () => new Array(d).fill(0));
    const counts = new Array(k).fill(0);
    for (let i = 0; i < n; i++) {
      const c = labels[i];
      counts[c]++;
      for (let j = 0; j < d; j++) sums[c][j] += X[i][j];
    }

    for (let c = 0; c < k; c++) {
      if (counts[c] > 0) {
        for (let j = 0; j < d; j++) centroids[c][j] = sums[c][j] / counts[c];
      }
    }
    if (!changed) break;
  }

  let inertia = 0;
  for (let i = 0; i < n; i++) {
    inertia += sqDist(X[i], centroids[labels[i]]);
  }
  return { labels, centroids, inertia };
}

function fitKMeans(X, k, nInit = 10, seed = 42) {
  const rng = mulberry32(seed);
  let best = null;
  for (let run = 0; run < nInit; run++) {
    const res = fitKMeansSingle(X, k, rng);
    if (!best || res.inertia < best.inertia) {
      best = res;
    }
  }
  return best;
}

function computeSilhouette(X, labels) {
  const n = X.length;
  const unique = [...new Set(labels)];
  if (unique.length < 2 || unique.length >= n) return null;

  let total = 0;
  for (let i = 0; i < n; i++) {
    const ownCluster = labels[i];
    let aSum = 0;
    let aCount = 0;
    const otherSums = {};
    const otherCounts = {};

    for (let j = 0; j < n; j++) {
      if (i === j) continue;
      const dist = Math.sqrt(sqDist(X[i], X[j]));
      const c = labels[j];
      if (c === ownCluster) {
        aSum += dist;
        aCount++;
      } else {
        otherSums[c] = (otherSums[c] || 0) + dist;
        otherCounts[c] = (otherCounts[c] || 0) + 1;
      }
    }

    const a = aCount > 0 ? aSum / aCount : 0;
    let b = Infinity;
    for (const c of Object.keys(otherSums)) {
      const avg = otherSums[c] / otherCounts[c];
      if (avg < b) b = avg;
    }
    const denom = Math.max(a, b);
    total += denom > 0 ? (b - a) / denom : 0;
  }
  return total / n;
}

function computePCA2D(X) {
  const n = X.length;
  const d = X[0].length;
  if (d < 2) return null;

  // Matriks kovarians d x d (data sudah terstandarisasi)
  const cov = Array.from({ length: d }, () => new Array(d).fill(0));
  for (let i = 0; i < d; i++) {
    for (let j = i; j < d; j++) {
      let s = 0;
      for (let r = 0; r < n; r++) s += X[r][i] * X[r][j];
      const val = s / Math.max(1, n - 1);
      cov[i][j] = val;
      cov[j][i] = val;
    }
  }

  // Jacobi eigenvalue algorithm untuk matriks simetris kecil (d <= 4)
  const V = Array.from({ length: d }, (_, i) =>
    Array.from({ length: d }, (__, j) => (i === j ? 1 : 0))
  );
  const A = cov.map((r) => r.slice());

  for (let iter = 0; iter < 50; iter++) {
    let p = 0;
    let q = 1;
    let maxVal = 0;
    for (let i = 0; i < d; i++) {
      for (let j = i + 1; j < d; j++) {
        if (Math.abs(A[i][j]) > maxVal) {
          maxVal = Math.abs(A[i][j]);
          p = i;
          q = j;
        }
      }
    }
    if (maxVal < 1e-10) break;

    const app = A[p][p];
    const aqq = A[q][q];
    const apq = A[p][q];
    const theta = 0.5 * Math.atan2(2 * apq, aqq - app);
    const c = Math.cos(theta);
    const s = Math.sin(theta);

    for (let i = 0; i < d; i++) {
      if (i !== p && i !== q) {
        const aip = A[i][p];
        const aiq = A[i][q];
        A[i][p] = A[p][i] = c * aip - s * aiq;
        A[i][q] = A[q][i] = s * aip + c * aiq;
      }
    }
    A[p][p] = c * c * app - 2 * c * s * apq + s * s * aqq;
    A[q][q] = s * s * app + 2 * c * s * apq + c * c * aqq;
    A[p][q] = A[q][p] = 0;

    for (let i = 0; i < d; i++) {
      const vip = V[i][p];
      const viq = V[i][q];
      V[i][p] = c * vip - s * viq;
      V[i][q] = s * vip + c * viq;
    }
  }

  const pairs = [];
  for (let j = 0; j < d; j++) {
    pairs.push({
      eigenvalue: Math.max(0, A[j][j]),
      vector: V.map((row) => row[j]),
    });
  }
  pairs.sort((a, b) => b.eigenvalue - a.eigenvalue);

  const totalVar = pairs.reduce((acc, p) => acc + p.eigenvalue, 0) || 1;
  const comps = [pairs[0].vector, pairs[1].vector];
  const coords = X.map((row) => [
    row.reduce((s, val, idx) => s + val * comps[0][idx], 0),
    row.reduce((s, val, idx) => s + val * comps[1][idx], 0),
  ]);
  const explained = [
    Number(((pairs[0].eigenvalue / totalVar) * 100).toFixed(2)),
    Number(((pairs[1].eigenvalue / totalVar) * 100).toFixed(2)),
  ];
  return { coords, explained };
}

function classifyLevel(val, gMean, gStd) {
  if (gStd <= 1e-9) return "sedang";
  const z = (val - gMean) / gStd;
  if (z >= 0.45) return "tinggi";
  if (z <= -0.45) return "rendah";
  return "sedang";
}

function prepareAggregatedData(rows, { mode, selectedYears, selectedPeriod, season }) {
  let filtered = rows;
  if (mode === "periode_spesifik" && selectedPeriod) {
    filtered = rows.filter((r) => r.Periode_Bulan === selectedPeriod);
  } else {
    if (selectedYears && selectedYears.length > 0) {
      filtered = filtered.filter((r) => selectedYears.includes(Number(r.Tahun)));
    }
    if (season && season !== "semua" && SEASON_MONTHS[season]) {
      const allowedMonths = SEASON_MONTHS[season];
      filtered = filtered.filter((r) => allowedMonths.includes(Number(r.Bulan)));
    }
  }

  const groups = {};
  for (const r of filtered) {
    const key = r.Kabupaten_Kota;
    if (!groups[key]) groups[key] = [];
    groups[key].push(r);
  }

  return Object.keys(groups)
    .sort()
    .map((region) => {
      const list = groups[region];
      return {
        Kabupaten_Kota: region,
        Latitude: mean(list.map((x) => x.Latitude)),
        Longitude: mean(list.map((x) => x.Longitude)),
        Total_Curah_Hujan_mm: mean(list.map((x) => x.Total_Curah_Hujan_mm)),
        Rata_Rata_Curah_Hujan_Harian_mm: mean(
          list.map((x) => x.Rata_Rata_Curah_Hujan_Harian_mm)
        ),
        Rata_Rata_Kelembapan_Persen: mean(list.map((x) => x.Rata_Rata_Kelembapan_Persen)),
        Rata_Rata_Suhu_Celcius: mean(list.map((x) => x.Rata_Rata_Suhu_Celcius)),
        Jumlah_Observasi: list.length,
      };
    });
}

function runClientKMeans(aggRows, selectedFeatures, nClusters) {
  if (aggRows.length < 2) {
    throw new Error("Minimal diperlukan 2 wilayah untuk clustering.");
  }
  const k = Math.max(2, Math.min(nClusters, aggRows.length - 1));
  const features = selectedFeatures.filter((f) => f in aggRows[0]);
  if (features.length === 0) {
    throw new Error("Pilih minimal 1 fitur numerik.");
  }

  const rawMat = aggRows.map((r) => features.map((f) => r[f]));
  const X = standardizeMatrix(rawMat);

  const kMax = Math.min(8, aggRows.length - 1);
  const evalList = [];
  let chosenModel = null;

  for (let testK = 1; testK <= kMax; testK++) {
    const fit = fitKMeans(X, testK, 10, 42);
    const sil = testK >= 2 ? computeSilhouette(X, fit.labels) : null;
    evalList.push({
      k: testK,
      inertia: Number(fit.inertia.toFixed(4)),
      silhouette: sil !== null ? Number(sil.toFixed(4)) : null,
    });
    if (testK === k) chosenModel = fit;
  }

  // Remap cluster ID secara deterministik berdasarkan curah hujan terendah -> tertinggi
  const sortCol = features.includes("Total_Curah_Hujan_mm")
    ? "Total_Curah_Hujan_mm"
    : features[0];
  const rawIds = [...new Set(chosenModel.labels)];
  rawIds.sort((a, b) => {
    const meanA = mean(
      aggRows.filter((_, i) => chosenModel.labels[i] === a).map((r) => r[sortCol])
    );
    const meanB = mean(
      aggRows.filter((_, i) => chosenModel.labels[i] === b).map((r) => r[sortCol])
    );
    return meanA - meanB;
  });
  const remap = {};
  rawIds.forEach((oldId, idx) => {
    remap[oldId] = idx + 1;
  });

  const palette = getPalette(k);
  const pca = computePCA2D(X);

  const records = aggRows.map((row, idx) => {
    const cid = remap[chosenModel.labels[idx]];
    const [colorName, colorHex] = palette[cid - 1];
    const rec = {
      ...row,
      Cluster: cid,
      Warna_Cluster: colorName,
      Hex_Warna: colorHex,
      Label_Cluster: `Cluster ${cid} (${colorName})`,
    };
    if (pca) {
      rec.PCA_1 = Number(pca.coords[idx][0].toFixed(4));
      rec.PCA_2 = Number(pca.coords[idx][1].toFixed(4));
    }
    return rec;
  });

  const gRain = mean(records.map((r) => r.Total_Curah_Hujan_mm));
  const gHum = mean(records.map((r) => r.Rata_Rata_Kelembapan_Persen));
  const gTemp = mean(records.map((r) => r.Rata_Rata_Suhu_Celcius));
  const sRain = stdPop(records.map((r) => r.Total_Curah_Hujan_mm), gRain);
  const sHum = stdPop(records.map((r) => r.Rata_Rata_Kelembapan_Persen), gHum);
  const sTemp = stdPop(records.map((r) => r.Rata_Rata_Suhu_Celcius), gTemp);

  const explanations = [];
  for (let cid = 1; cid <= k; cid++) {
    const sub = records.filter((r) => r.Cluster === cid);
    if (sub.length === 0) continue;
    const [colorName, colorHex] = palette[cid - 1];
    const members = sub.map((r) => r.Kabupaten_Kota).sort();

    const mRain = mean(sub.map((r) => r.Total_Curah_Hujan_mm));
    const mDaily = mean(sub.map((r) => r.Rata_Rata_Curah_Hujan_Harian_mm));
    const mHum = mean(sub.map((r) => r.Rata_Rata_Kelembapan_Persen));
    const mTemp = mean(sub.map((r) => r.Rata_Rata_Suhu_Celcius));

    const rLvl = classifyLevel(mRain, gRain, sRain);
    const hLvl = classifyLevel(mHum, gHum, sHum);
    const tLvl = classifyLevel(mTemp, gTemp, sTemp);

    const rainMap = {
      tinggi: "Curah Hujan Tinggi",
      sedang: "Curah Hujan Sedang",
      rendah: "Curah Hujan Lebih Rendah",
    };
    const tempMap = {
      tinggi: "Suhu Hangat",
      sedang: "Suhu Moderat",
      rendah: "Suhu Sejuk",
    };
    const humDesc = {
      tinggi: "kelembapan tinggi",
      sedang: "kelembapan moderat",
      rendah: "kelembapan relatif lebih rendah",
    };

    const judul = `${rainMap[rLvl]} & ${tempMap[tLvl]}`;
    sub.forEach((r) => {
      r.Kategori_Iklim = judul;
    });

    let implikasi =
      "Zona iklim moderat/seimbang. Relatif stabil untuk beragam aktivitas pertanian, permukiman, serta perencanaan infrastruktur wilayah.";
    if (rLvl === "tinggi" && tLvl === "rendah") {
      implikasi =
        "Zona iklim basah dan sejuk (pegunungan/pesisir barat). Cocok untuk komoditas kopi, kakao, dan hortikultura; BPBD perlu mewaspadai longsor dan genangan saat puncak hujan.";
    } else if (rLvl === "tinggi") {
      implikasi =
        "Zona intensitas hujan tinggi. Pasokan air pertanian melimpah, namun memerlukan penguatan drainase dan kesiapsiagaan banjir.";
    } else if (rLvl === "rendah" && tLvl === "tinggi") {
      implikasi =
        "Zona lebih hangat dan hujan relatif lebih rendah (dataran rendah/pesisir timur-selatan). Perlu optimalisasi irigasi dan pola tanam tahan kering saat kemarau.";
    } else if (rLvl === "rendah") {
      implikasi =
        "Intensitas hujan lebih rendah dibanding klaster lain. Sesuai untuk tanaman pangan/palawija dengan jadwal tanam berbasis kalender musim.";
    }

    explanations.push({
      cluster_id: cid,
      cluster_name: `Cluster ${cid} (${colorName})`,
      color_name: colorName,
      color_hex: colorHex,
      judul_kategori: judul,
      members,
      member_count: members.length,
      mean_rain_total: Number(mRain.toFixed(2)),
      min_rain_total: Number(Math.min(...sub.map((r) => r.Total_Curah_Hujan_mm)).toFixed(2)),
      max_rain_total: Number(Math.max(...sub.map((r) => r.Total_Curah_Hujan_mm)).toFixed(2)),
      mean_rain_daily: Number(mDaily.toFixed(2)),
      mean_humidity: Number(mHum.toFixed(2)),
      min_humidity: Number(Math.min(...sub.map((r) => r.Rata_Rata_Kelembapan_Persen)).toFixed(2)),
      max_humidity: Number(Math.max(...sub.map((r) => r.Rata_Rata_Kelembapan_Persen)).toFixed(2)),
      mean_temp: Number(mTemp.toFixed(2)),
      min_temp: Number(Math.min(...sub.map((r) => r.Rata_Rata_Suhu_Celcius)).toFixed(2)),
      max_temp: Number(Math.max(...sub.map((r) => r.Rata_Rata_Suhu_Celcius)).toFixed(2)),
      ringkasan: `Cluster ${cid} (${colorName}) beranggotakan ${members.length} wilayah (${members.join(
        ", "
      )}). Rata-rata total curah hujan ${mRain.toFixed(1)} mm/bln (${mDaily.toFixed(
        2
      )} mm/hari) dibanding rata-rata provinsi ${gRain.toFixed(
        1
      )} mm/bln, suhu rata-rata ${mTemp.toFixed(2)} °C, dan ${humDesc[hLvl]} (${mHum.toFixed(
        1
      )}%).`,
      implikasi,
    });
  }

  const evalChosen = evalList.find((e) => e.k === k);
  return {
    records,
    eval: evalList,
    silhouette: evalChosen ? evalChosen.silhouette : null,
    inertia: Number(chosenModel.inertia.toFixed(4)),
    used_features: features,
    pca_explained_variance: pca ? pca.explained : null,
    explanations,
  };
}

function linearSlope(xs, ys) {
  const mx = mean(xs);
  const my = mean(ys);
  let num = 0;
  let den = 0;
  for (let i = 0; i < xs.length; i++) {
    num += (xs[i] - mx) * (ys[i] - my);
    den += (xs[i] - mx) ** 2;
  }
  return den > 1e-12 ? num / den : 0;
}

function analyzeClientFull(rawRows, params) {
  const years = [...new Set(rawRows.map((r) => r.Tahun).filter(Number.isFinite))].sort(
    (a, b) => a - b
  );
  const periods = [...new Set(rawRows.map((r) => r.Periode_Bulan).filter(Boolean))].sort();
  const regions = [...new Set(rawRows.map((r) => r.Kabupaten_Kota))].sort();

  const stats = {};
  for (const col of DEFAULT_FEATURES) {
    const vals = rawRows.map((r) => r[col]);
    const mu = mean(vals);
    stats[col] = {
      min: Number(Math.min(...vals).toFixed(2)),
      max: Number(Math.max(...vals).toFixed(2)),
      mean: Number(mu.toFixed(2)),
      std: Number(stdPop(vals, mu).toFixed(2)),
    };
  }

  const aggRows = prepareAggregatedData(rawRows, params);
  const clustering = runClientKMeans(
    aggRows,
    params.selectedFeatures || DEFAULT_FEATURES,
    params.nClusters || 3
  );

  // Pola musiman bulanan (1..12)
  const seasonal_pattern = [];
  for (let b = 1; b <= 12; b++) {
    const mRows = rawRows.filter((r) => Number(r.Bulan) === b);
    if (mRows.length === 0) continue;
    const musim = SEASON_MONTHS.hujan.includes(b)
      ? "Musim Hujan"
      : SEASON_MONTHS.kemarau.includes(b)
      ? "Musim Kemarau"
      : "Pancaroba";
    seasonal_pattern.push({
      bulan: b,
      musim,
      rain_total: Number(mean(mRows.map((r) => r.Total_Curah_Hujan_mm)).toFixed(2)),
      rain_daily: Number(mean(mRows.map((r) => r.Rata_Rata_Curah_Hujan_Harian_mm)).toFixed(2)),
      humidity: Number(mean(mRows.map((r) => r.Rata_Rata_Kelembapan_Persen)).toFixed(2)),
      temp: Number(mean(mRows.map((r) => r.Rata_Rata_Suhu_Celcius)).toFixed(2)),
    });
  }

  // Ringkasan tahunan & perpindahan klaster antar tahun
  const yearly_summary = [];
  const yearlyClusters = {};
  for (const yr of years) {
    const yRows = rawRows.filter((r) => Number(r.Tahun) === yr);
    yearly_summary.push({
      tahun: yr,
      mean_rain_total: Number(mean(yRows.map((r) => r.Total_Curah_Hujan_mm)).toFixed(2)),
      mean_humidity: Number(mean(yRows.map((r) => r.Rata_Rata_Kelembapan_Persen)).toFixed(2)),
      mean_temp: Number(mean(yRows.map((r) => r.Rata_Rata_Suhu_Celcius)).toFixed(2)),
      extreme_rain_months: yRows.filter((r) => r.Total_Curah_Hujan_mm >= 300).length,
    });
    const aggYr = prepareAggregatedData(rawRows, {
      mode: "agregasi_wilayah",
      selectedYears: [yr],
      season: "semua",
    });
    if (aggYr.length >= 3) {
      const resYr = runClientKMeans(
        aggYr,
        params.selectedFeatures || DEFAULT_FEATURES,
        params.nClusters || 3
      );
      yearlyClusters[yr] = {};
      resYr.records.forEach((rec) => {
        yearlyClusters[yr][rec.Kabupaten_Kota] = rec.Cluster;
      });
    }
  }

  const cluster_transitions = [];
  let climate_trend = {};
  if (years.length >= 2) {
    const firstYr = years[0];
    const lastYr = years[years.length - 1];
    const cFirst = yearlyClusters[firstYr] || {};
    const cLast = yearlyClusters[lastYr] || {};
    regions.forEach((reg) => {
      if (cFirst[reg] !== undefined && cLast[reg] !== undefined) {
        cluster_transitions.push({
          kabupaten_kota: reg,
          tahun_awal: firstYr,
          cluster_awal: cFirst[reg],
          tahun_akhir: lastYr,
          cluster_akhir: cLast[reg],
          berubah: cFirst[reg] !== cLast[reg],
        });
      }
    });

    const xs = yearly_summary.map((y) => y.tahun);
    climate_trend = {
      tahun_awal: firstYr,
      tahun_akhir: lastYr,
      jumlah_tahun: years.length,
      temp_slope_per_year: Number(
        linearSlope(xs, yearly_summary.map((y) => y.mean_temp)).toFixed(4)
      ),
      rain_slope_per_year: Number(
        linearSlope(xs, yearly_summary.map((y) => y.mean_rain_total)).toFixed(2)
      ),
      humidity_slope_per_year: Number(
        linearSlope(xs, yearly_summary.map((y) => y.mean_humidity)).toFixed(3)
      ),
      temp_delta: Number(
        (yearly_summary[yearly_summary.length - 1].mean_temp - yearly_summary[0].mean_temp).toFixed(3)
      ),
      rain_delta: Number(
        (
          yearly_summary[yearly_summary.length - 1].mean_rain_total -
          yearly_summary[0].mean_rain_total
        ).toFixed(2)
      ),
    };
  }

  return {
    data_profile: {
      total_rows: rawRows.length,
      total_regions: regions.length,
      regions,
      years,
      periods,
      period_start: periods[0] || null,
      period_end: periods[periods.length - 1] || null,
      columns: Object.keys(rawRows[0] || {}),
      stats,
    },
    clustering,
    temporal: {
      seasonal_pattern,
      yearly_summary,
      cluster_transitions,
      climate_trend,
    },
    raw_rows: rawRows,
    engine: "static-js",
  };
}

window.LampungKMeans = {
  DEFAULT_FEATURES,
  FEATURE_LABELS,
  parseCSV,
  analyzeClientFull,
};
