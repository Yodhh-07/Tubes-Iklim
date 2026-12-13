/**
 * Controller utama Dashboard LampungClima (RB-6).
 * Mendukung mode ganda: Python Flask Backend (/api/analyze) & Statis GitHub Pages.
 */

const LAMPUNG_COORDS = {
  "Bandar Lampung": [-5.4, 105.27],
  "Lampung Barat": [-5.02, 104.1],
  "Lampung Selatan": [-5.56, 105.55],
  "Lampung Tengah": [-4.87, 105.27],
  "Lampung Timur": [-5.1, 105.68],
  "Lampung Utara": [-4.82, 104.8],
  Mesuji: [-3.93, 105.37],
  Metro: [-5.11, 105.31],
  Pesawaran: [-5.42, 105.07],
  "Pesisir Barat": [-5.19, 103.93],
  Pringsewu: [-5.36, 104.98],
  Tanggamus: [-5.38, 104.62],
  "Tulang Bawang": [-4.2, 105.58],
  "Tulang Bawang Barat": [-4.43, 105.05],
  "Way Kanan": [-4.45, 104.53],
};

const MONTH_NAMES = [
  "Jan",
  "Feb",
  "Mar",
  "Apr",
  "Mei",
  "Jun",
  "Jul",
  "Agu",
  "Sep",
  "Okt",
  "Nov",
  "Des",
];

const state = {
  pythonAvailable: false,
  customCsvText: null,
  rawRows: [],
  payload: null,
  map: null,
  markersLayer: null,
  markerByRegion: {},
  charts: {},
  selectedRegion: "Bandar Lampung",
};

function setStatus(msg, isError = false) {
  const el = document.getElementById("statusMsg");
  if (!el) return;
  el.textContent = msg;
  el.style.color = isError ? "#dc2626" : "#475569";
}

async function detectBackend() {
  let engineLabel = "Engine: GitHub Pages (Static Web)";
  const host = window.location.hostname || "";
  const isStaticKnown =
    window.location.protocol === "file:" || host.endsWith("github.io");

  if (!isStaticKnown) {
    try {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), 4500);
      const resp = await fetch("/api/health", { signal: controller.signal });
      clearTimeout(timer);
      if (resp.ok) {
        const data = await resp.json();
        if (data.status === "ok") {
          state.pythonAvailable = true;
          engineLabel =
            data.engine === "python-flask-scikit-learn"
              ? "Engine: Python (Flask + scikit-learn)"
              : "Engine: Python (Flask + Vercel)";
        }
      }
    } catch (_) {
      state.pythonAvailable = false;
    }
  }

  const badge = document.getElementById("engineBadge");
  if (badge) {
    badge.textContent = engineLabel;
    if (state.pythonAvailable) {
      badge.classList.add("python");
    } else {
      badge.classList.remove("python");
    }
  }
}

function getSelectedParams() {
  const mode = document.getElementById("modeSelect").value;
  const yearVal = document.getElementById("yearSelect").value;
  const periodVal = document.getElementById("periodSelect").value;
  const season = document.getElementById("seasonSelect").value;
  const nClusters = Number(document.getElementById("kRange").value);

  const selectedFeatures = Array.from(
    document.querySelectorAll('input[name="featureCheck"]:checked')
  ).map((el) => el.value);

  const selectedYears = yearVal === "all" ? null : [Number(yearVal)];
  return {
    mode,
    selectedYears,
    selectedPeriod: periodVal || null,
    season,
    selectedFeatures:
      selectedFeatures.length > 0 ? selectedFeatures : window.LampungKMeans.DEFAULT_FEATURES,
    nClusters,
  };
}

async function loadInitialCsvIfNeeded() {
  if (state.customCsvText) return state.customCsvText;
  const resp = await fetch("data/iklim_lampung.csv");
  if (!resp.ok) {
    throw new Error("Gagal memuat dataset bawaan data/iklim_lampung.csv");
  }
  state.customCsvText = await resp.text();
  return state.customCsvText;
}

async function runAnalysis() {
  const params = getSelectedParams();
  setStatus("Memproses K-Means clustering...");

  try {
    let payload = null;
    if (state.pythonAvailable) {
      const resp = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          csv_text: state.customCsvText,
          mode: params.mode,
          selected_years: params.selectedYears,
          selected_period: params.selectedPeriod,
          season: params.season,
          selected_features: params.selectedFeatures,
          n_clusters: params.nClusters,
        }),
      });
      const json = await resp.json();
      if (!resp.ok) throw new Error(json.error || "Gagal memproses di backend Python.");
      payload = json;
    } else {
      const csvText = await loadInitialCsvIfNeeded();
      const rows = window.LampungKMeans.parseCSV(csvText);
      payload = window.LampungKMeans.analyzeClientFull(rows, params);
    }

    state.payload = payload;
    state.rawRows = payload.raw_rows || [];
    syncFilterOptions(payload.data_profile);
    renderAll();
    setStatus(
      `Selesai: ${payload.clustering.records.length} Kab/Kota, ${payload.data_profile.total_rows} baris observasi.`
    );
  } catch (err) {
    console.error(err);
    setStatus(err.message || "Terjadi kesalahan saat analisis.", true);
  }
}

function syncFilterOptions(profile) {
  const yearSelect = document.getElementById("yearSelect");
  const prevYear = yearSelect.value;
  yearSelect.innerHTML = '<option value="all">Semua Tahun</option>';
  (profile.years || []).forEach((y) => {
    const opt = document.createElement("option");
    opt.value = String(y);
    opt.textContent = String(y);
    yearSelect.appendChild(opt);
  });
  if ([...yearSelect.options].some((o) => o.value === prevYear)) {
    yearSelect.value = prevYear;
  }

  const periodSelect = document.getElementById("periodSelect");
  const prevPeriod = periodSelect.value;
  periodSelect.innerHTML = "";
  (profile.periods || []).forEach((p) => {
    const opt = document.createElement("option");
    opt.value = p;
    opt.textContent = p;
    periodSelect.appendChild(opt);
  });
  if (prevPeriod && [...periodSelect.options].some((o) => o.value === prevPeriod)) {
    periodSelect.value = prevPeriod;
  } else if (periodSelect.options.length > 0) {
    periodSelect.selectedIndex = periodSelect.options.length - 1;
  }

  const regionSelect = document.getElementById("regionDetailSelect");
  const prevReg = regionSelect.value || state.selectedRegion;
  regionSelect.innerHTML = "";
  (profile.regions || []).forEach((reg) => {
    const opt = document.createElement("option");
    opt.value = reg;
    opt.textContent = reg;
    regionSelect.appendChild(opt);
  });
  if ([...regionSelect.options].some((o) => o.value === prevReg)) {
    regionSelect.value = prevReg;
    state.selectedRegion = prevReg;
  } else if (profile.regions && profile.regions.length > 0) {
    state.selectedRegion = profile.regions[0];
    regionSelect.value = state.selectedRegion;
  }

  const mode = document.getElementById("modeSelect").value;
  document.getElementById("yearField").style.display =
    mode === "agregasi_wilayah" ? "block" : "none";
  document.getElementById("seasonField").style.display =
    mode === "agregasi_wilayah" ? "block" : "none";
  document.getElementById("periodField").style.display =
    mode === "periode_spesifik" ? "block" : "none";
}

function renderKPIs() {
  const { data_profile, clustering } = state.payload;
  document.getElementById("kpiRegions").textContent = `${data_profile.total_regions} Kab/Kota`;
  document.getElementById("kpiRegionsSub").textContent = "Analisis spesifik per kabupaten/kota";

  document.getElementById("kpiClusters").textContent = `${clustering.explanations.length} Klaster`;
  document.getElementById("kpiClustersSub").textContent = `Inertia: ${clustering.inertia.toFixed(2)}`;

  document.getElementById("kpiSilhouette").textContent =
    clustering.silhouette !== null ? clustering.silhouette.toFixed(3) : "N/A";
  document.getElementById("kpiSilhouetteSub").textContent =
    "Validitas pemisahan klaster (-1 s.d. 1)";

  const rangeText =
    data_profile.period_start && data_profile.period_end
      ? `${data_profile.period_start} – ${data_profile.period_end}`
      : "-";
  document.getElementById("kpiPeriod").textContent = rangeText;
  document.getElementById("kpiPeriodSub").textContent = `${data_profile.total_rows} baris satelit NASA POWER`;
}

function initMapIfNeeded() {
  if (state.map) return;
  state.map = L.map("lampungMap").setView([-4.85, 104.95], 8);
  L.tileLayer("https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png", {
    attribution: '&copy; OpenStreetMap &copy; CARTO',
    maxZoom: 18,
  }).addTo(state.map);
  state.markersLayer = L.layerGroup().addTo(state.map);
}

function renderMap() {
  initMapIfNeeded();
  state.markersLayer.clearLayers();
  state.markerByRegion = {};

  const { records, explanations } = state.payload.clustering;
  const bounds = [];

  records.forEach((rec) => {
    const lat = Number(rec.Latitude);
    const lon = Number(rec.Longitude);
    bounds.push([lat, lon]);

    const marker = L.circleMarker([lat, lon], {
      radius: 11,
      color: "#ffffff",
      weight: 2.5,
      fillColor: rec.Hex_Warna,
      fillOpacity: 0.92,
    });

    const popupHtml = `
      <div style="min-width:210px;font-family:inherit;font-size:12.5px;">
        <div style="font-weight:800;font-size:14px;margin-bottom:4px;">${rec.Kabupaten_Kota}</div>
        <span style="display:inline-block;padding:2px 8px;border-radius:999px;background:${rec.Hex_Warna};color:#fff;font-weight:700;font-size:11px;margin-bottom:6px;">
          ${rec.Label_Cluster}
        </span>
        <div><b>Kategori:</b> ${rec.Kategori_Iklim || "-"}</div>
        <div><b>Total Hujan:</b> ${rec.Total_Curah_Hujan_mm.toFixed(1)} mm/bln</div>
        <div><b>Hujan Harian:</b> ${rec.Rata_Rata_Curah_Hujan_Harian_mm.toFixed(2)} mm/hari</div>
        <div><b>Kelembapan:</b> ${rec.Rata_Rata_Kelembapan_Persen.toFixed(1)}%</div>
        <div><b>Suhu:</b> ${rec.Rata_Rata_Suhu_Celcius.toFixed(2)} °C</div>
        <div style="color:#64748b;margin-top:4px;font-size:11px;">Koordinat: ${lat.toFixed(2)}, ${lon.toFixed(2)}</div>
      </div>
    `;

    marker.bindPopup(popupHtml);
    marker.on("click", () => {
      state.selectedRegion = rec.Kabupaten_Kota;
      document.getElementById("regionDetailSelect").value = rec.Kabupaten_Kota;
      renderRegionDetailChart();
      renderRawPreviewTable();
    });

    marker.addTo(state.markersLayer);
    state.markerByRegion[rec.Kabupaten_Kota] = marker;
  });

  if (bounds.length > 0) {
    state.map.fitBounds(bounds, { padding: [24, 24] });
  }

  const legend = document.getElementById("mapLegend");
  legend.innerHTML = explanations
    .map(
      (exp) => `
      <div class="legend-item">
        <span class="legend-dot" style="background:${exp.color_hex};"></span>
        <span>${exp.cluster_name} (${exp.member_count} wilayah)</span>
      </div>`
    )
    .join("");
}

function renderClusterCards() {
  const container = document.getElementById("clusterCards");
  const { explanations } = state.payload.clustering;
  container.innerHTML = explanations
    .map(
      (exp) => `
      <div class="cluster-card" style="border-left-color:${exp.color_hex};">
        <div class="cluster-head">
          <span class="cluster-badge" style="background:${exp.color_hex};">${exp.cluster_name}</span>
          <span class="cluster-cat">${exp.judul_kategori}</span>
        </div>
        <div style="font-size:12.5px;font-weight:600;">
          Anggota (${exp.member_count}): ${exp.members.join(", ")}
        </div>
        <div class="cluster-metrics">
          <span class="metric-pill">Hujan: <b>${exp.mean_rain_total.toFixed(1)}</b> mm/bln (${exp.min_rain_total.toFixed(0)}–${exp.max_rain_total.toFixed(0)})</span>
          <span class="metric-pill">Harian: <b>${exp.mean_rain_daily.toFixed(2)}</b> mm/hr</span>
          <span class="metric-pill">Kelembapan: <b>${exp.mean_humidity.toFixed(1)}%</b> (${exp.min_humidity.toFixed(1)}–${exp.max_humidity.toFixed(1)}%)</span>
          <span class="metric-pill">Suhu: <b>${exp.mean_temp.toFixed(2)} °C</b> (${exp.min_temp.toFixed(1)}–${exp.max_temp.toFixed(1)} °C)</span>
        </div>
        <div class="cluster-desc">${exp.ringkasan}</div>
        <div class="cluster-imp"><b>Implikasi:</b> ${exp.implikasi}</div>
      </div>`
    )
    .join("");
}

function renderRegionTable() {
  const tbody = document.getElementById("regionTableBody");
  const { records } = state.payload.clustering;
  const query = (document.getElementById("regionSearch").value || "").toLowerCase();

  const filtered = records.filter((r) =>
    r.Kabupaten_Kota.toLowerCase().includes(query)
  );

  tbody.innerHTML = filtered
    .map(
      (r) => `
      <tr style="cursor:pointer;" data-region="${r.Kabupaten_Kota}">
        <td><b>${r.Kabupaten_Kota}</b></td>
        <td>
          <span class="cluster-badge" style="background:${r.Hex_Warna};">${r.Label_Cluster}</span>
        </td>
        <td>${r.Kategori_Iklim || "-"}</td>
        <td>${r.Total_Curah_Hujan_mm.toFixed(1)}</td>
        <td>${r.Rata_Rata_Curah_Hujan_Harian_mm.toFixed(2)}</td>
        <td>${r.Rata_Rata_Kelembapan_Persen.toFixed(1)}%</td>
        <td>${r.Rata_Rata_Suhu_Celcius.toFixed(2)} °C</td>
        <td>${r.Jumlah_Observasi}</td>
      </tr>`
    )
    .join("");

  tbody.querySelectorAll("tr").forEach((tr) => {
    tr.addEventListener("click", () => {
      const reg = tr.getAttribute("data-region");
      const marker = state.markerByRegion[reg];
      if (marker && state.map) {
        state.map.setView(marker.getLatLng(), 10);
        marker.openPopup();
      }
      state.selectedRegion = reg;
      document.getElementById("regionDetailSelect").value = reg;
      renderRegionDetailChart();
      renderRawPreviewTable();
    });
  });
}

function upsertChart(id, config) {
  if (state.charts[id]) {
    state.charts[id].destroy();
  }
  const ctx = document.getElementById(id).getContext("2d");
  state.charts[id] = new Chart(ctx, config);
}

function renderEvalChart() {
  const evalRows = state.payload.clustering.eval;
  upsertChart("chartEval", {
    type: "line",
    data: {
      labels: evalRows.map((e) => `k=${e.k}`),
      datasets: [
        {
          label: "Inertia (Elbow)",
          data: evalRows.map((e) => e.inertia),
          borderColor: "#2563eb",
          backgroundColor: "rgba(37,99,235,0.12)",
          yAxisID: "y",
          tension: 0.25,
        },
        {
          label: "Silhouette Score",
          data: evalRows.map((e) => e.silhouette),
          borderColor: "#0f766e",
          backgroundColor: "rgba(15,118,110,0.15)",
          yAxisID: "y1",
          tension: 0.25,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: { type: "linear", position: "left", title: { display: true, text: "Inertia" } },
        y1: {
          type: "linear",
          position: "right",
          min: 0,
          max: 1,
          grid: { drawOnChartArea: false },
          title: { display: true, text: "Silhouette" },
        },
      },
    },
  });
}

function renderProfileChart() {
  const exps = state.payload.clustering.explanations;
  upsertChart("chartProfile", {
    type: "bar",
    data: {
      labels: exps.map((e) => e.cluster_name),
      datasets: [
        {
          label: "Curah Hujan (mm/bln)",
          data: exps.map((e) => e.mean_rain_total),
          backgroundColor: exps.map((e) => e.color_hex),
          yAxisID: "y",
        },
        {
          label: "Kelembapan (%)",
          data: exps.map((e) => e.mean_humidity),
          backgroundColor: "rgba(14,165,233,0.45)",
          borderColor: "#0284c7",
          borderWidth: 1.5,
          yAxisID: "y1",
        },
        {
          label: "Suhu (°C)",
          data: exps.map((e) => e.mean_temp),
          backgroundColor: "rgba(245,158,11,0.5)",
          borderColor: "#d97706",
          borderWidth: 1.5,
          yAxisID: "y1",
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: { position: "left", title: { display: true, text: "Curah Hujan (mm/bln)" } },
        y1: {
          position: "right",
          grid: { drawOnChartArea: false },
          title: { display: true, text: "Kelembapan (%) / Suhu (°C)" },
        },
      },
    },
  });
}

function renderScatterChart() {
  const xKey = document.getElementById("scatterX").value;
  const yKey = document.getElementById("scatterY").value;
  const { records, explanations } = state.payload.clustering;

  const datasets = explanations.map((exp) => ({
    label: exp.cluster_name,
    backgroundColor: exp.color_hex,
    pointRadius: 7,
    data: records
      .filter((r) => r.Cluster === exp.cluster_id)
      .map((r) => ({ x: r[xKey], y: r[yKey], region: r.Kabupaten_Kota })),
  }));

  upsertChart("chartScatter", {
    type: "scatter",
    data: { datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        tooltip: {
          callbacks: {
            label: (ctx) => {
              const p = ctx.raw;
              return `${p.region}: (${p.x.toFixed(2)}, ${p.y.toFixed(2)})`;
            },
          },
        },
      },
      scales: {
        x: { title: { display: true, text: window.LampungKMeans.FEATURE_LABELS[xKey] || xKey } },
        y: { title: { display: true, text: window.LampungKMeans.FEATURE_LABELS[yKey] || yKey } },
      },
    },
  });
}

function renderPCAChart() {
  const { records, explanations, pca_explained_variance } = state.payload.clustering;
  const hasPCA = records.length > 0 && records[0].PCA_1 !== undefined;
  const pcaTitle = document.getElementById("pcaTitle");

  if (!hasPCA) {
    pcaTitle.textContent = "Proyeksi PCA 2D (Butuh minimal 2 fitur aktif)";
    if (state.charts.chartPCA) state.charts.chartPCA.destroy();
    return;
  }

  pcaTitle.textContent = pca_explained_variance
    ? `Proyeksi PCA 2D (PC1: ${pca_explained_variance[0]}%, PC2: ${pca_explained_variance[1]}%)`
    : "Proyeksi PCA 2D";

  const datasets = explanations.map((exp) => ({
    label: exp.cluster_name,
    backgroundColor: exp.color_hex,
    pointRadius: 7,
    data: records
      .filter((r) => r.Cluster === exp.cluster_id)
      .map((r) => ({ x: r.PCA_1, y: r.PCA_2, region: r.Kabupaten_Kota })),
  }));

  upsertChart("chartPCA", {
    type: "scatter",
    data: { datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        tooltip: {
          callbacks: {
            label: (ctx) => {
              const p = ctx.raw;
              return `${p.region}: PC1=${p.x.toFixed(2)}, PC2=${p.y.toFixed(2)}`;
            },
          },
        },
      },
      scales: {
        x: { title: { display: true, text: "PCA Komponen 1" } },
        y: { title: { display: true, text: "PCA Komponen 2" } },
      },
    },
  });
}

function renderRegionDetailChart() {
  const region = document.getElementById("regionDetailSelect").value || state.selectedRegion;
  const rows = state.rawRows
    .filter((r) => r.Kabupaten_Kota === region)
    .sort((a, b) => String(a.Periode_Bulan).localeCompare(String(b.Periode_Bulan)));

  upsertChart("chartRegionTrend", {
    type: "line",
    data: {
      labels: rows.map((r) => r.Periode_Bulan),
      datasets: [
        {
          label: "Total Curah Hujan (mm/bln)",
          data: rows.map((r) => r.Total_Curah_Hujan_mm),
          borderColor: "#2563eb",
          backgroundColor: "rgba(37,99,235,0.12)",
          fill: true,
          yAxisID: "y",
          tension: 0.25,
        },
        {
          label: "Suhu Rata-Rata (°C)",
          data: rows.map((r) => r.Rata_Rata_Suhu_Celcius),
          borderColor: "#ea580c",
          yAxisID: "y1",
          tension: 0.25,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: { position: "left", title: { display: true, text: "Curah Hujan (mm)" } },
        y1: {
          position: "right",
          grid: { drawOnChartArea: false },
          title: { display: true, text: "Suhu (°C)" },
        },
      },
    },
  });
}

function renderTemporalSection() {
  const { seasonal_pattern, yearly_summary, cluster_transitions, climate_trend } =
    state.payload.temporal;

  upsertChart("chartSeasonal", {
    type: "bar",
    data: {
      labels: seasonal_pattern.map((s) => `${MONTH_NAMES[s.bulan - 1]} (${s.musim})`),
      datasets: [
        {
          label: "Rata-rata Curah Hujan (mm/bln)",
          data: seasonal_pattern.map((s) => s.rain_total),
          backgroundColor: seasonal_pattern.map((s) =>
            s.musim === "Musim Hujan"
              ? "#2563eb"
              : s.musim === "Musim Kemarau"
              ? "#ea580c"
              : "#16a34a"
          ),
          yAxisID: "y",
        },
        {
          type: "line",
          label: "Suhu Rata-rata (°C)",
          data: seasonal_pattern.map((s) => s.temp),
          borderColor: "#0f172a",
          backgroundColor: "#0f172a",
          yAxisID: "y1",
          tension: 0.25,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: { position: "left", title: { display: true, text: "Curah Hujan (mm/bln)" } },
        y1: {
          position: "right",
          grid: { drawOnChartArea: false },
          title: { display: true, text: "Suhu (°C)" },
        },
      },
    },
  });

  upsertChart("chartClimateTrend", {
    type: "line",
    data: {
      labels: yearly_summary.map((y) => String(y.tahun)),
      datasets: [
        {
          label: "Rata-rata Curah Hujan Tahunan (mm/bln)",
          data: yearly_summary.map((y) => y.mean_rain_total),
          borderColor: "#0f766e",
          backgroundColor: "rgba(15,118,110,0.12)",
          fill: true,
          yAxisID: "y",
          tension: 0.2,
        },
        {
          label: "Suhu Rata-rata Tahunan (°C)",
          data: yearly_summary.map((y) => y.mean_temp),
          borderColor: "#dc2626",
          yAxisID: "y1",
          tension: 0.2,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: { position: "left", title: { display: true, text: "Curah Hujan (mm/bln)" } },
        y1: {
          position: "right",
          grid: { drawOnChartArea: false },
          title: { display: true, text: "Suhu (°C)" },
        },
      },
    },
  });

  const trendSummaryEl = document.getElementById("climateTrendBox");
  if (climate_trend && climate_trend.jumlah_tahun >= 2) {
    const tempSign = climate_trend.temp_delta >= 0 ? "+" : "";
    const rainSign = climate_trend.rain_delta >= 0 ? "+" : "";
    trendSummaryEl.innerHTML = `
      <b>Ringkasan Tren (${climate_trend.tahun_awal} → ${climate_trend.tahun_akhir}, ${climate_trend.jumlah_tahun} tahun):</b>
      Perubahan suhu rata-rata <b>${tempSign}${climate_trend.temp_delta} °C</b> (slope ${climate_trend.temp_slope_per_year} °C/tahun),
      perubahan curah hujan rata-rata <b>${rainSign}${climate_trend.rain_delta} mm/bln</b> (slope ${climate_trend.rain_slope_per_year} mm/tahun).
      ${
        climate_trend.jumlah_tahun < 5
          ? "Catatan: dataset bawaan mencakup 2 tahun (2024–2025). Gunakan tombol <b>Ambil Data NASA POWER 10 Tahun (2016–2025)</b> di panel kontrol untuk menganalisis dinamika <i>climate change</i> jangka panjang."
          : "Rentang multi-tahun (>=5 tahun) aktif untuk mengamati pergeseran anomali suhu dan pola curah hujan."
      }
    `;
  } else {
    trendSummaryEl.textContent = "Minimal diperlukan 2 tahun data untuk menghitung tren antar-tahun.";
  }

  const transBody = document.getElementById("transitionTableBody");
  transBody.innerHTML = cluster_transitions
    .map(
      (t) => `
      <tr>
        <td><b>${t.kabupaten_kota}</b></td>
        <td>Cluster ${t.cluster_awal} (${t.tahun_awal})</td>
        <td>Cluster ${t.cluster_akhir} (${t.tahun_akhir})</td>
        <td>
          <span class="pill-change ${t.berubah ? "pill-shift" : "pill-stay"}">
            ${t.berubah ? "Berpindah Klaster" : "Tetap / Stabil"}
          </span>
        </td>
      </tr>`
    )
    .join("");
}

function renderDataProfileSection() {
  const { stats, total_rows, total_regions, period_start, period_end } =
    state.payload.data_profile;

  document.getElementById("dataSummaryText").innerHTML = `
    Dataset aktif memuat <b>${total_rows} baris</b> observasi bulanan dari <b>${total_regions} Kabupaten/Kota</b>
    di Provinsi Lampung pada rentang <b>${period_start || "-"} s.d. ${period_end || "-"}</b>.
    Sumber utama berasal dari data satelit <b>NASA POWER</b> (parameter <code>PRECTOTCORR</code>, <code>RH2M</code>, <code>T2M</code>).
    <i>Catatan ilmiah:</i> karena resolusi grid satelit NASA POWER sebesar 0,5° × 0,5°, wilayah berdekatan
    (misal Bandar Lampung–Pesawaran–Pringsewu atau Metro–Lampung Tengah–Lampung Utara) dapat menempati sel grid yang sama.
  `;

  const statsBody = document.getElementById("dataStatsBody");
  statsBody.innerHTML = Object.keys(stats)
    .map((col) => {
      const s = stats[col];
      return `
        <tr>
          <td><code>${col}</code></td>
          <td>${window.LampungKMeans.FEATURE_LABELS[col] || col}</td>
          <td>${s.min}</td>
          <td>${s.max}</td>
          <td>${s.mean}</td>
          <td>${s.std}</td>
        </tr>`;
    })
    .join("");

  renderRawPreviewTable();
}

function renderRawPreviewTable() {
  const region = document.getElementById("regionDetailSelect").value || state.selectedRegion;
  const rows = state.rawRows.filter((r) => !region || r.Kabupaten_Kota === region).slice(0, 24);
  const tbody = document.getElementById("rawPreviewBody");
  tbody.innerHTML = rows
    .map(
      (r) => `
      <tr>
        <td>${r.Kabupaten_Kota}</td>
        <td>${r.Periode_Bulan || `${r.Tahun}-${r.Bulan}`}</td>
        <td>${Number(r.Total_Curah_Hujan_mm).toFixed(2)}</td>
        <td>${Number(r.Rata_Rata_Curah_Hujan_Harian_mm).toFixed(2)}</td>
        <td>${Number(r.Rata_Rata_Kelembapan_Persen).toFixed(2)}%</td>
        <td>${Number(r.Rata_Rata_Suhu_Celcius).toFixed(2)} °C</td>
      </tr>`
    )
    .join("");
}

function renderAll() {
  if (!state.payload) return;
  renderKPIs();
  renderMap();
  renderClusterCards();
  renderRegionTable();
  renderEvalChart();
  renderProfileChart();
  renderScatterChart();
  renderPCAChart();
  renderRegionDetailChart();
  renderTemporalSection();
  renderDataProfileSection();
}

async function fetchNasaPower10Years() {
  const btn = document.getElementById("btnFetchNasa");
  btn.disabled = true;
  setStatus("Mengambil data satelit NASA POWER 10 tahun (2016–2025) untuk 15 Kab/Kota...");

  try {
    let csvText = null;
    const params = getSelectedParams();

    if (state.pythonAvailable) {
      const resp = await fetch("/api/nasa-power", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          start_year: 2016,
          end_year: 2025,
          n_clusters: params.nClusters,
          selected_features: params.selectedFeatures,
        }),
      });
      const json = await resp.json();
      if (!resp.ok) throw new Error(json.error || "Gagal mengambil NASA POWER via Python.");
      state.customCsvText = json.csv_text;
      state.payload = json;
      state.rawRows = json.raw_rows || [];
      syncFilterOptions(json.data_profile);
      renderAll();
      setStatus(`Berhasil memuat ${json.data_profile.total_rows} baris NASA POWER (2016–2025)!`);
      return;
    }

    // Mode Statis GitHub Pages: fetch langsung ke API publik NASA POWER (CORS enabled)
    const lines = [
      "Kabupaten_Kota,Latitude,Longitude,Tahun,Bulan,Periode_Bulan,Total_Curah_Hujan_mm,Rata_Rata_Curah_Hujan_Harian_mm,Rata_Rata_Kelembapan_Persen,Rata_Rata_Suhu_Celcius",
    ];
    const entries = Object.entries(LAMPUNG_COORDS);

    for (let idx = 0; idx < entries.length; idx++) {
      const [region, [lat, lon]] = entries[idx];
      setStatus(`Mengunduh NASA POWER (${idx + 1}/${entries.length}): ${region}...`);
      const url = `https://power.larc.nasa.gov/api/temporal/monthly/point?parameters=PRECTOTCORR,RH2M,T2M&community=AG&longitude=${lon}&latitude=${lat}&start=2016&end=2025&format=JSON`;
      const resp = await fetch(url);
      if (!resp.ok) throw new Error(`HTTP ${resp.status} untuk ${region}`);
      const data = await resp.json();
      const p = data.properties.parameter;
      const keys = Object.keys(p.PRECTOTCORR || {}).sort();

      for (const ym of keys) {
        if (ym.length !== 6) continue;
        const yr = Number(ym.slice(0, 4));
        const mo = Number(ym.slice(4, 6));
        if (mo < 1 || mo > 12) continue;
        const rainDaily = Number(p.PRECTOTCORR[ym]);
        const hum = Number(p.RH2M[ym]);
        const temp = Number(p.T2M[ym]);
        if (rainDaily <= -900 || hum <= -900 || temp <= -900) continue;

        const days = new Date(yr, mo, 0).getDate();
        const totalRain = (rainDaily * days).toFixed(2);
        lines.push(
          `${region},${lat},${lon},${yr},${mo},${yr}-${String(mo).padStart(
            2,
            "0"
          )},${totalRain},${rainDaily.toFixed(2)},${hum.toFixed(2)},${temp.toFixed(2)}`
        );
      }
    }

    csvText = lines.join("\n");
    state.customCsvText = csvText;
    await runAnalysis();
  } catch (err) {
    console.error(err);
    setStatus(`Gagal mengambil NASA POWER: ${err.message}`, true);
  } finally {
    btn.disabled = false;
  }
}

function downloadClusterCSV() {
  if (!state.payload) return;
  const rows = state.payload.clustering.records;
  const headers = [
    "Kabupaten_Kota",
    "Cluster",
    "Warna_Cluster",
    "Kategori_Iklim",
    "Latitude",
    "Longitude",
    "Total_Curah_Hujan_mm",
    "Rata_Rata_Curah_Hujan_Harian_mm",
    "Rata_Rata_Kelembapan_Persen",
    "Rata_Rata_Suhu_Celcius",
    "Jumlah_Observasi",
  ];
  const csvLines = [headers.join(",")];
  rows.forEach((r) => {
    csvLines.push(headers.map((h) => `"${r[h] ?? ""}"`).join(","));
  });

  const blob = new Blob([csvLines.join("\n")], { type: "text/csv;charset=utf-8;" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "hasil_clustering_iklim_lampung_rb6.csv";
  a.click();
}

function downloadActiveDatasetCSV() {
  if (!state.customCsvText) return;
  const blob = new Blob([state.customCsvText], { type: "text/csv;charset=utf-8;" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "dataset_iklim_lampung.csv";
  a.click();
}

function bindEvents() {
  const kRange = document.getElementById("kRange");
  const kValue = document.getElementById("kValue");
  kRange.addEventListener("input", () => {
    kValue.textContent = kRange.value;
  });
  kRange.addEventListener("change", runAnalysis);

  ["modeSelect", "yearSelect", "periodSelect", "seasonSelect"].forEach((id) => {
    document.getElementById(id).addEventListener("change", runAnalysis);
  });

  document.querySelectorAll('input[name="featureCheck"]').forEach((el) => {
    el.addEventListener("change", runAnalysis);
  });

  document.getElementById("regionSearch").addEventListener("input", renderRegionTable);
  document.getElementById("scatterX").addEventListener("change", renderScatterChart);
  document.getElementById("scatterY").addEventListener("change", renderScatterChart);

  document.getElementById("regionDetailSelect").addEventListener("change", () => {
    state.selectedRegion = document.getElementById("regionDetailSelect").value;
    renderRegionDetailChart();
    renderRawPreviewTable();
  });

  document.getElementById("csvUploadInput").addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    state.customCsvText = await file.text();
    await runAnalysis();
  });

  document.getElementById("btnResetSample").addEventListener("click", async () => {
    state.customCsvText = null;
    document.getElementById("csvUploadInput").value = "";
    await runAnalysis();
  });

  document.getElementById("btnFetchNasa").addEventListener("click", fetchNasaPower10Years);
  document.getElementById("btnDownloadResult").addEventListener("click", downloadClusterCSV);
  document.getElementById("btnDownloadSource").addEventListener("click", downloadActiveDatasetCSV);
}

window.addEventListener("DOMContentLoaded", async () => {
  bindEvents();
  await detectBackend();
  await runAnalysis();
});
