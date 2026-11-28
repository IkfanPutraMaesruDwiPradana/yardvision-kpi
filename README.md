# YardVision KPI

**Inspeksi kerusakan kontainer berbasis computer vision, KPI logistik, dan forecasting beban kerja untuk depo/yard kontainer.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://yardvision-kpi-detectiondamagecontainer.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB?logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8n-ONNX%20Runtime-111F68)
![LightGBM](https://img.shields.io/badge/Forecasting-LightGBM-9ACD32)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)

🔗 **Live demo:** https://yardvision-kpi-detectiondamagecontainer.streamlit.app/

![Dashboard forecast Tanjung Priok](docs/img/dashboard_forecast_tanjung_priok.png)

---

## Daftar Isi
1. [Latar Belakang](#1-latar-belakang)
2. [Fitur Utama](#2-fitur-utama)
3. [Arsitektur](#3-arsitektur)
4. [Hasil](#4-hasil)
5. [Menjalankan Proyek](#5-menjalankan-proyek)
6. [Definisi KPI](#6-definisi-kpi)
7. [Metodologi Forecasting](#7-metodologi-forecasting)
8. [Struktur Repository](#8-struktur-repository)
9. [Pengujian](#9-pengujian)
10. [Keterbatasan](#10-keterbatasan)
11. [Roadmap](#11-roadmap)
12. [Sumber Data & Lisensi](#12-sumber-data--lisensi)

---

## 1. Latar Belakang

Inspeksi kontainer di depo umumnya masih manual: surveyor memeriksa setiap unit, mencatat kerusakan, lalu bengkel menjadwalkan perbaikan tanpa gambaran beban kerja ke depan. Proyek ini membangun pipeline end-to-end yang menjawab empat pertanyaan operasional:

| Pertanyaan bisnis | Jawaban sistem |
|---|---|
| Berapa persen kontainer yang rusak? | `damage_rate_pct` dari deteksi YOLOv8 per foto/frame |
| Seberapa berat kerusakannya? | `severity_index` berbobot per kelas kerusakan |
| Berapa biaya dan waktu perbaikannya? | `estimated_repair_cost_usd`, `estimated_downtime_hours` |
| Berapa volume kerja 14 hari ke depan? | Forecast LightGBM vs baseline, divalidasi walk-forward |

Training dilakukan di GPU (Google Colab T4). Inferensi, KPI, forecasting, dan dashboard berjalan **sepenuhnya di CPU** (laptop 16 GB RAM) melalui ONNX Runtime.

## 2. Fitur Utama

- **Deteksi 5 jenis kerusakan** (deframe, hole, major dent, minor dent, rust) dengan YOLOv8n hasil transfer learning, diekspor ke ONNX.
- **Audit kualitas dataset** sebelum training: gambar korup, label hilang/yatim, kelas tidak valid, box di luar batas/terlalu kecil/duplikat, ketidakseimbangan kelas, dan kebocoran duplikat antar split.
- **Inferensi gambar & video** di CPU dengan decoder ONNX sendiri (letterbox + class-aware NMS), tanpa dependensi PyTorch saat produksi.
- **KPI engine** yang dapat dikonfigurasi: bobot severity, tarif biaya, jam perbaikan, dan jumlah tim bengkel diatur di `configs/config.yaml`.
- **Forecasting 14 hari** dengan LightGBM rekursif, dibandingkan dengan Seasonal Naive dan Moving Average memakai walk-forward cross-validation serta interval kepercayaan empiris.
- **Dashboard Streamlit**: unggah foto/video, atur confidence & IoU, lihat anotasi, kartu KPI, tabel per unit, grafik forecast, dan ekspor CSV.
- **Siap produksi ringan**: Docker image tanpa PyTorch, `docker-compose`, runner PowerShell & Makefile, logging terstruktur, dan 21 unit test.

## 3. Arsitektur

```mermaid
flowchart LR
    A[Roboflow Universe<br/>Container Damage] -->|download_opensource.py| B[Data Quality Audit<br/>audit_dataset.py]
    B --> C[YOLOv8n Transfer Learning<br/>train.py · Colab T4]
    C --> D[Export ONNX]
    D --> E[ONNX Runtime CPU<br/>infer.py · gambar & video]
    E --> F[(detection_logs.parquet)]
    F --> G[KPI Engine<br/>engine.py]
    G --> H[(daily_workload.csv)]
    K[Kaggle Daily Port Activity<br/>Tanjung Priok] --> I
    H --> I[Forecasting<br/>LightGBM vs baseline]
    G --> J[Streamlit Dashboard]
    I --> J
    J --> L[Docker · Streamlit Cloud]
```

**Tech stack:** Python · Ultralytics YOLOv8 · ONNX / ONNX Runtime · OpenCV · pandas · LightGBM · scikit-learn · Streamlit · Plotly · Docker · pytest · MLflow (opsional)

## 4. Hasil

Semua angka di bawah berasal dari run nyata pada data open-source, kecuali yang diberi label lain.

### 4.1 Deteksi kerusakan: YOLOv8n

Dataset Roboflow *Container Damage Detection 6 (Balanced classes)*, 60 epoch (early stopping patience 15), imgsz 640, Colab T4. Metrik pada split validasi.

| mAP50 | mAP50-95 | Precision | Recall |
|:---:|:---:|:---:|:---:|
| **0.516** | **0.265** | **0.709** | **0.537** |

**Interpretasi**
- Precision lebih tinggi daripada recall: model lebih sering *melewatkan* kerusakan daripada memberi alarm palsu. Konsekuensinya, estimasi biaya dan downtime cenderung **under-estimate**.
- Untuk baseline YOLOv8n (model terkecil) pada dataset komunitas, hasil ini layak sebagai alat bantu surveyor, tetapi belum untuk keputusan perbaikan otomatis tanpa verifikasi manusia.

### 4.2 KPI pada 30 gambar validasi

| Unit | Unit rusak | Deteksi | Damage rate | Severity index | Est. biaya (USD) | Est. downtime (jam) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 30 | 25 | 43 | 83.33% | 2.867 | 10,290 | 77.0 |

Distribusi deteksi: RUST 17, DEFRAME 16, MAJOR DENT 6, MINOR DENT 3, HOLE 1. Damage rate yang tinggi mencerminkan komposisi dataset (mayoritas foto memang kontainer rusak), bukan kondisi yard sebenarnya. Tarif biaya dan jam perbaikan adalah parameter asumsi di config.

### 4.3 Forecasting: kunjungan kapal kontainer Tanjung Priok

Target `portcalls_container` untuk pelabuhan Tanjung Priok (`port514`), data harian 2019-01-01 s.d. 2024-10-27. Walk-forward expanding window 4 fold × 14 hari.

| Model | MAE | RMSE | MAPE (%) |
|---|:---:|:---:|:---:|
| **LightGBM** | **1.942** | **2.368** | **18.11** |
| Moving Average (7) | 2.145 | 2.607 | 19.61 |
| Seasonal Naive (7) | 2.696 | 3.424 | 24.77 |

**Interpretasi**
- LightGBM unggul di ketiga metrik, dengan MAE sekitar 9.5% lebih rendah dari Moving Average.
- Selisihnya kecil dan diukur pada 56 hari, jadi keunggulan ini belum tentu signifikan secara statistik.
- Seasonal Naive paling lemah, yang menandakan pola mingguan pada data ini tidak kuat.
- Error harian sekitar ±2 kapal pada level rata-rata sekitar 11 kapal per hari. Forecast hari pertama (2024-10-28): 10.57 kapal, interval 80% 9.91 sampai 14.30.

### 4.4 Contoh inferensi

Satu foto kontainer rusak di luar dataset menghasilkan 2× `HOLE` (confidence 0.95 dan 0.87) dan 2× `MAJOR DENT` (0.77 dan 0.76). Severity score 10, estimasi biaya USD 1,260, dan estimasi 17.5 jam kerja. Ini contoh kualitatif, bukan metrik evaluasi.

## 5. Menjalankan Proyek

### 5.1 Coba langsung
Buka **[live demo](https://yardvision-kpi-detectiondamagecontainer.streamlit.app/)**, unggah foto atau video kontainer di tab *Deteksi & KPI*, lalu buka tab *Forecast Workload*.

### 5.2 Lokal: dashboard saja (tanpa PyTorch)
```bash
git clone https://github.com/IkfanPutraMaesruDwiPradana/yardvision-kpi.git
cd yardvision-kpi
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-app.txt
streamlit run app/dashboard.py                      # http://localhost:8501
```

### 5.3 Docker
```bash
docker compose up --build dashboard                 # http://localhost:8501
```

### 5.4 Pipeline lengkap
```bash
pip install -r requirements.txt
cp .env.example .env              # isi ROBOFLOW_API_KEY, KAGGLE_USERNAME, KAGGLE_KEY

python -m src.data.download_opensource --vision --timeseries
python -m src.data.audit_dataset --data data/raw/container_damage/data.yaml
python -m src.pipeline --stages infer,kpi --source <folder_foto_atau_video>
python -m src.forecasting.forecaster --source kaggle
```

Training model dilakukan lewat [`notebooks/01_train_yolov8_colab.ipynb`](notebooks/01_train_yolov8_colab.ipynb) (Run all di Colab GPU). Notebook menghasilkan `yardvision_yolov8n.onnx` untuk ditaruh di `models/`.

Di Windows tersedia runner satu perintah:
```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\run_pipeline.ps1                         # setup, sample check, test, dashboard
.\run_pipeline.ps1 -Task forecast -ForecastSource kaggle
```

Untuk verifikasi cepat tanpa dataset, `python -m src.pipeline --sample-check` menjalankan seluruh pipeline pada data sintetis kecil (sekitar 10 detik di CPU). Hasilnya diberi label *synthetic* dan tidak dipakai sebagai metrik.

## 6. Definisi KPI

| KPI | Rumus |
|---|---|
| `damage_rate_pct` | unit dengan ≥ 1 deteksi (≥ `min_confidence`) ÷ total unit × 100 |
| `severity_index` | Σ bobot severity seluruh deteksi ÷ total unit |
| `estimated_repair_cost_usd` | Σ `repair_cost_usd[severity]` per deteksi |
| `estimated_downtime_hours` | (Σ `repair_hours[severity]` + overhead inspeksi × unit rusak) ÷ `parallel_crews` |

Pemetaan severity default: DEFRAME dan HOLE = **High**, MAJOR/MINOR DENT = **Medium**, RUST = **Low**. Semua tarif dan bobot dapat diganti di `configs/config.yaml` sesuai tarif bengkel masing-masing.

## 7. Metodologi Forecasting

- **Fitur:** lag (1, 2, 3, 7, 14), rolling mean/std/min/max (7 dan 14 hari) dengan `shift(1)` agar tidak ada kebocoran informasi, EWM, dan fitur kalender.
- **Model:** LightGBM rekursif multi-step, dibandingkan dengan Seasonal Naive (7) dan Moving Average (7).
- **Validasi:** walk-forward expanding window, 4 fold × 14 hari, metrik MAE, RMSE, dan MAPE.
- **Ketidakpastian:** interval kepercayaan 80% dari kuantil residual walk-forward per langkah horizon.
- **Seleksi:** model dengan MAE terendah dipakai untuk forecast 14 hari ke depan.

## 8. Struktur Repository

```
yardvision-kpi/
├── app/
│   ├── dashboard.py               # Streamlit dashboard
│   └── requirements.txt           # dependensi deploy (tanpa PyTorch)
├── configs/config.yaml            # path, kelas, severity, tarif, parameter forecasting
├── models/yardvision_yolov8n.onnx # model terlatih
├── outputs/forecast/              # hasil forecast Tanjung Priok
├── notebooks/01_train_yolov8_colab.ipynb
├── src/
│   ├── pipeline.py                # orkestrator stage
│   ├── data/                      # download, audit, persiapan split, time series
│   ├── vision/                    # training + export ONNX, inferensi
│   ├── kpi/engine.py              # KPI engine
│   ├── forecasting/               # feature engineering, model, walk-forward CV
│   └── utils/                     # config & logging
├── tests/test_pipeline.py
├── Dockerfile · docker-compose.yml
├── Makefile · run_pipeline.ps1
└── requirements*.txt              # lokal, Colab, dan app
```

## 9. Pengujian

```bash
pytest -q        # 21 test
```

Cakupan test: pemuatan config, audit dataset, perhitungan KPI terhadap hitungan manual, fitur forecasting tanpa look-ahead, baseline dan walk-forward CV, decoder ONNX pada graph buatan, loader data Kaggle, persiapan split dataset, serta deteksi kebocoran duplikat antar split.

## 10. Keterbatasan

- **Recall model masih rendah (0.54)**, sehingga sebagian kerusakan tidak terdeteksi dan KPI biaya/downtime cenderung lebih kecil dari kondisi sebenarnya.
- **Belum ada test set independen.** Split validasi juga dipakai untuk memilih bobot terbaik, sehingga metrik sedikit optimistis.
- **Unit = foto atau frame.** Pada video, satu kontainer bisa terhitung di banyak frame karena belum ada tracking per kontainer.
- **Tarif biaya dan jam perbaikan adalah asumsi** dan perlu dikalibrasi dengan data bengkel.
- **Series forecasting adalah proksi** (kunjungan kapal kontainer), bukan jam perawatan riil. Interval kepercayaan dari 4 fold masih kasar.
- **Dataset komunitas** dapat memiliki label yang tidak konsisten. Laporan audit perlu ditinjau sebelum training ulang.

## 11. Roadmap

- [ ] **Integrasi CCTV / RTSP stream** untuk inspeksi real-time di gate dan stacking area.
- [ ] **Multi-object tracking** (ByteTrack/BoT-SORT) agar damage rate dihitung per kontainer, bukan per frame.
- [ ] **OCR nomor kontainer (ISO 6346)** untuk menautkan temuan kerusakan ke riwayat unit.
- [ ] **Peningkatan model:** YOLOv8s/YOLO11, 100+ epoch, tuning threshold untuk recall, dan test set independen.
- [ ] **Kalibrasi tarif** biaya dan jam perbaikan dengan data bengkel riil.
- [ ] **Forecast beban kerja bengkel** dari log deteksi harian setelah histori cukup (≥ 74 hari).

## 12. Sumber Data & Lisensi

| Sumber | Keterangan | Lisensi |
|---|---|---|
| [Roboflow Universe: project-gvpak / Container Damage Detection 6](https://universe.roboflow.com/project-gvpak/container-damage-detection-6-balanced-classes) | Gambar kontainer, 5 kelas kerusakan | CC BY 4.0 |
| [Kaggle: Global Daily Port Activity and Trade Estimates](https://www.kaggle.com/datasets/arunvithyasegar/daily-port-activity-data-and-trade-estimates) | Aktivitas pelabuhan harian 2019–2024 | Lihat halaman dataset |
| [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) | Framework deteksi objek | AGPL-3.0 |

Penggunaan komersial perlu memperhatikan lisensi AGPL-3.0 dari Ultralytics.

---

**Ikfan Putra Maesru Dwi Pradana** · [GitHub](https://github.com/IkfanPutraMaesruDwiPradana)
