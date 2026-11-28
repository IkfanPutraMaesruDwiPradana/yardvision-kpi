# 📦 YardVision KPI

**Container Damage Inspection & Maintenance Workload Forecasting** untuk depo/yard kontainer, dibangun end-to-end: dataset open-source → audit kualitas data → YOLOv8n transfer learning → ONNX → inferensi gambar/video di CPU → KPI logistik → forecasting 14 hari → dashboard Streamlit → Docker.

> **Status hasil:** repo ini **belum** berisi model yang dilatih pada data riil. Semua angka di bagian [Metrics](#-metrics) berasal dari `--sample-check` pada **data sintetis** dan hanya membuktikan pipeline berjalan. Training riil dilakukan di Google Colab (lihat notebook).

---

## 1. Executive Summary

| Pertanyaan bisnis | Jawaban sistem |
|---|---|
| Berapa persen kontainer yang rusak? | `damage_rate_pct` dari deteksi YOLOv8 per foto/frame |
| Seberapa berat kerusakannya? | `severity_index` berbobot per kelas (High/Medium/Low, bobot di config) |
| Berapa biaya & waktu perbaikan? | `estimated_repair_cost_usd`, `estimated_downtime_hours` (tarif = asumsi yang Anda atur) |
| Berapa beban kerja bengkel 14 hari ke depan? | LightGBM vs SeasonalNaive / MovingAverage, walk-forward CV, interval kepercayaan empiris |

Target lingkungan: training di **Colab T4**, semua sisanya (inferensi ONNX, KPI, forecasting, dashboard) di **Windows 16 GB RAM, CPU saja**.

## 2. Arsitektur

```mermaid
flowchart LR
    A[Roboflow Universe<br/>Container Damage<br/>YOLOv8 format] -->|download_opensource.py| B[Data Quality Audit<br/>audit_dataset.py]
    B --> C[YOLOv8n Transfer Learning<br/>train.py · Colab T4]
    C --> D[ONNX Export]
    D --> E[ONNX Runtime CPU Inference<br/>infer.py · image & video]
    E --> F[(detection_logs.parquet)]
    F --> G[KPI Engine<br/>engine.py]
    G --> H[(daily_workload.csv)]
    K[Kaggle daily port activity<br/>kagglehub] -.->|opsional| H
    H --> I[Forecasting<br/>features.py · forecaster.py<br/>LightGBM vs baselines]
    G --> J[Streamlit Dashboard]
    I --> J
    J --> L[Docker / docker-compose]
```

## 3. Struktur Repo

```
yardvision-kpi/
├── configs/config.yaml            # path, kelas, parameter CV, tarif KPI [ASUMSI], hyperparameter forecasting
├── .env.example                   # ROBOFLOW_API_KEY, KAGGLE_USERNAME, KAGGLE_KEY
├── requirements.txt               # versi terkunci, teruji resolve di Python 3.10 & 3.11
├── Dockerfile · docker-compose.yml · .dockerignore
├── Makefile · run_pipeline.ps1    # 1-klik (Linux/WSL · Windows PowerShell)
├── notebooks/01_train_yolov8_colab.ipynb
├── src/
│   ├── pipeline.py                # orkestrator + mode --sample-check
│   ├── utils/{config,logger}.py
│   ├── data/{download_opensource,audit_dataset,timeseries,synthetic}.py
│   ├── vision/{train,infer}.py
│   ├── kpi/engine.py
│   └── forecasting/{features,forecaster}.py
├── app/dashboard.py
└── tests/test_pipeline.py         # 16 test: config, audit, KPI, features, forecaster, decoder ONNX
```

## 4. Setup Dataset Open-Source

### 4.1 Vision — Roboflow Universe
- Proyek: [`project-gvpak/container-damage-detection-6-balanced-classes`](https://universe.roboflow.com/project-gvpak/container-damage-detection-6-balanced-classes), lisensi **CC BY 4.0**.
- Kelas (sesuai halaman publik): `DAMAGE - DEFRAME`, `DAMAGE - HOLE`, `DAMAGE - MAJOR DENT`, `DAMAGE - MINOR DENT`, `DAMAGE - RUST`.
- **Perlu konfirmasi Anda:** nomor versi dan jumlah gambar tidak tampil di halaman publik. `version: null` membuat downloader memakai versi terbaru dari API. Setelah download, cek `reports/audit_report.md` → `class_names_match_config` harus `True`.
- Pemetaan severity (bisa diubah di `kpi.class_severity`): DEFRAME & HOLE = **High**, MAJOR/MINOR DENT = **Medium**, RUST = **Low**. Kunci generik `hole/crack/dent/rust/scratch` juga tersedia agar dataset lain tetap terpetakan.
- Alternatif yang juga terverifikasi ada: [`querre/container-damage-clkku`](https://universe.roboflow.com/querre/container-damage-clkku) (22 kelas, 64 gambar, CC BY 4.0) — terlalu kecil untuk model utama.

### 4.2 Time series — Kaggle (opsional)
- Dataset: [`arunvithyasegar/daily-port-activity-data-and-trade-estimates`](https://www.kaggle.com/datasets/arunvithyasegar/daily-port-activity-data-and-trade-estimates) ("Global Daily Port Activity and Trade Estimates").
- Struktur (dicek dari output `--inspect`, 2026-11-28): 1 file `Daily_Port_Activity_Data_and_Trade_Estimates.csv`, 3.486.153 baris, 2019-01-01 s.d. 2024-10-27, satu baris per pelabuhan per hari (`date`, `portid`, `portname`, `portcalls_*`, `import_*`, `export_*`).
- Konfigurasi default: target `portcalls_container` (kunjungan kapal kontainer per hari), filter `portid: port514` (Tanjung Priok). Loader hanya membaca kolom yang diperlukan per chunk (uji 3,5 juta baris: ±6 detik, ±355 MB RAM).
- Series ini adalah **proksi volume kedatangan kontainer**, bukan jam perawatan; beban kerja bengkel riil berasal dari `daily_workload.csv` hasil KPI engine setelah sistem dipakai harian.

## 5. Quickstart

### Windows (PowerShell, Python 3.10/3.11)
```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\run_pipeline.ps1                 # buat .venv, install, sample-check, pytest, buka dashboard
.\run_pipeline.ps1 -Task sample-check
.\run_pipeline.ps1 -Task infer -Source D:\foto_inspeksi
.\run_pipeline.ps1 -Task kpi
.\run_pipeline.ps1 -Task forecast -ForecastSource kaggle
```

### Linux / macOS / WSL
```bash
python -m venv .venv && source .venv/bin/activate
make install sample-check test
make dashboard            # http://localhost:8501
```

### Alur data riil
1. `make download` (butuh `.env`) → `make audit`.
2. Latih di Colab: `notebooks/01_train_yolov8_colab.ipynb` → unduh `yardvision_yolov8n.onnx` → taruh di `models/`.
3. `python -m src.pipeline --stages infer,kpi,forecast --source <folder foto/video>`
   (forecast dari deteksi butuh ≥ `min_train_days + horizon` = 74 hari data; sebelum itu pakai `--forecast-source kaggle`).
4. `streamlit run app/dashboard.py`.

### Docker
```bash
docker compose build
docker compose up dashboard                         # http://localhost:8501
docker compose run --rm sample-check                # profil "tools"
```

## 6. Definisi KPI (`src/kpi/engine.py`)

| KPI | Rumus |
|---|---|
| `damage_rate_pct` | unit (foto/frame) dengan ≥1 deteksi ≥ `min_confidence` ÷ total unit × 100 |
| `severity_index` | Σ bobot severity semua deteksi ÷ total unit (`severity_index_norm` = 0–100 relatif terhadap 1 temuan High per unit) |
| `estimated_repair_cost_usd` | Σ `repair_cost_usd[severity]` per deteksi |
| `estimated_downtime_hours` | (Σ `repair_hours[severity]` + `inspection_overhead_hours` × unit rusak) ÷ `parallel_crews` |

Semua tarif di `config.yaml` bertanda **[ASUMSI]** — ganti dengan tarif bengkel/depo Anda sebelum dipakai untuk keputusan.

## 7. Forecasting
- Fitur: lag (1, 2, 3, 7, 14), rolling mean/std/min/max (7, 14) dengan `shift(1)` (tanpa kebocoran), EWM, kalender.
- Validasi: **walk-forward expanding window**, 4 fold × 14 hari; model dibandingkan dengan MAE, RMSE, MAPE (MAPE mengabaikan aktual = 0).
- Forecast akhir 14 hari memakai model dengan MAE terendah; interval kepercayaan 80% dari kuantil residual walk-forward per langkah horizon.
- Artefak: `models/lgbm_forecaster*.joblib`, `outputs/forecast/{model_comparison,cv_fold_metrics,forecast_14d}*.csv`.

## 📊 Metrics

> ⚠️ **SEMUA ANGKA DI BAWAH = DATA SINTETIS (`python -m src.pipeline --sample-check`).** Ini bukan performa model atau KPI riil. Dihasilkan di Linux, CPU 4 core, Python 3.10 & 3.11 (hasil identik, seed 42). Tabel riil diisi setelah training Colab dan data inspeksi nyata tersedia.

**Forecasting — series beban kerja sintetis 365 hari, walk-forward 4 × 14 hari**

| Model | MAE | RMSE | MAPE (%) |
|---|---|---|---|
| LightGBM | 3.162 | 3.774 | 7.64 |
| SeasonalNaive (7) | 3.547 | 4.305 | 8.30 |
| MovingAverage (7) | 9.232 | 10.420 | 25.19 |

**KPI engine — 12 gambar validasi sintetis (ground-truth label, tarif asumsi config)**

| damage_rate_pct | severity_index | estimated_repair_cost_usd | estimated_downtime_hours |
|---|---|---|---|
| 83.33 | 2.0 | 2700.0 | 21.25 |

**YOLOv8n — 1 epoch, imgsz 160, 40 gambar sintetis (uji jalur kode saja):** mAP50 = 0.0, jadi deteksi = 0. Ini wajar untuk 1 epoch dan **tidak** mencerminkan performa pada dataset Roboflow.

**Detection (dataset riil):** _belum ada — isi dari `reports/train_metrics.json` setelah training Colab._

## 8. Status Verifikasi

| Item | Status |
|---|---|
| `pytest` (17 test) | ✅ lulus di Python 3.10 & 3.11 (Linux) |
| `--sample-check` end-to-end (audit → train → ONNX → infer → KPI → forecast) | ✅ lulus, ±10 detik di CPU |
| Decoder ONNX vs Ultralytics (`yolov8n.pt` COCO, `bus.jpg`) | ✅ kelas & box sama, confidence sedikit berbeda karena letterbox persegi |
| Dashboard Streamlit (upload gambar + video, tab forecast) | ✅ dijalankan headless, tanpa exception |
| Install `requirements.txt` bersih | ✅ Python 3.10 & 3.11 (Linux). Windows belum diuji langsung, semua paket punya wheel Windows |
| Download Roboflow / Kaggle | ⏳ belum diuji (butuh kredensial Anda) |
| `docker build` | ⏳ belum terverifikasi (jaringan sandbox memblokir mirror apt Debian) |
| Training YOLOv8 pada dataset riil | ⏳ jalankan notebook Colab |

## 9. Keterbatasan & Catatan Metodologi
- "Unit" = satu foto atau satu frame video tersampel. Untuk video, satu kontainer bisa muncul di banyak frame; tambahkan tracking/ID kontainer (mis. OCR nomor kontainer) bila perlu damage rate per kontainer.
- Biaya/jam perbaikan adalah asumsi; validasi dengan data bengkel.
- Dataset Roboflow komunitas bisa memiliki label tidak konsisten; selalu baca laporan audit sebelum training.
- Interval kepercayaan empiris dari 4 fold masih kasar; tambah fold seiring bertambahnya histori.

## 10. Sumber Data & Lisensi
- Roboflow Universe — project-gvpak, *Container Damage Detection 6 (Balanced classes)*, CC BY 4.0.
- Kaggle — arunvithyasegar, *Global Daily Port Activity and Trade Estimates* (lisensi: cek halaman dataset).
- Ultralytics YOLOv8 (AGPL-3.0) — perhatikan lisensi bila dipakai komersial.
