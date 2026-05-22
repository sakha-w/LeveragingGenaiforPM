# Process Mining Project — Maintenance Event Log
## Pipeline: As-Is vs Enriched Model Comparison

---

## Struktur Project

```
pm_project/
├── main.py                        ← Orchestrator (jalankan ini)
├── config.yaml                    ← Semua parameter pipeline
├── requirements.txt
│
├── src/
│   ├── step1_ingest.py            ← Data ingestion, preprocessing, imputation, split
│   ├── step2_annotate.py          ← AI annotation (OpenRouter SDK: Claude Sonnet 4.6)
│   ├── step3_discover.py          ← PM4Py IMf discovery + conformance checking
│   └── step4_report.py            ← DFG analysis + Markdown report
│
├── notebooks/
│   └── pm_analysis.ipynb          ← Jupyter/Colab notebook (visualisasi lengkap)
│
├── data/
│   ├── raw/
│   │   └── event_log-time.csv     ← Input: raw event log
│   ├── processed/
│   │   ├── log_raw.csv            ← As-Is event log (clean)
│   │   ├── log_enriched.csv       ← Enriched event log (6 kategori)
│   │   ├── log_enriched_ai.csv    ← + AI annotations (component, subsystem, anomaly)
│   │   └── annotation_log.json    ← Audit trail AI responses
│   └── output/
│       ├── model_asis.pnml        ← Petri Net As-Is (import ke ProM)
│       ├── model_enriched.pnml    ← Petri Net Enriched (import ke ProM)
│       ├── conformance_results.json
│       ├── dfg_asis.csv
│       └── dfg_enriched.csv
│
└── reports/
    ├── pm_report.md               ← Laporan lengkap (Markdown)
    ├── conformance_table.csv      ← Tabel metrik untuk presentasi
    └── figures/
        ├── petri_net_asis.png
        ├── petri_net_enriched.png
        ├── dfg_asis.png
        ├── dfg_enriched.png
        ├── conformance_radar.png  ← (dari notebook)
        ├── dfg_heatmap.png        ← (dari notebook)
        ├── case_timeline.png      ← (dari notebook)
        └── dashboard.png          ← (dari notebook)
```

---

## Quick Start

### 1. Install

```bash
pip install pm4py openrouter pandas matplotlib
# Linux: sudo apt-get install graphviz
```

### 2. Letakkan raw CSV

```
data/raw/event_log-time.csv
```

### 3. Jalankan pipeline

```bash
# Tanpa AI (rule-based annotation):
python main.py --skip-ai

# Dengan OpenRouter AI (Claude Sonnet 4.6):
# API key sudah dikonfigurasi di src/step2_annotate.py
python main.py

# Start dari step tertentu (jika sudah punya processed data):
python main.py --step 3 --skip-ai

# Custom noise threshold (default 0.20):
python main.py --noise 0.15 --skip-ai
```

### 4. Buka notebook untuk visualisasi

```bash
jupyter notebook notebooks/pm_analysis.ipynb
# atau upload ke Google Colab
```

---

## Hasil Pipeline (Data Aktual)

| Metric | As-Is | Enriched | Δ |
|--------|-------|----------|---|
| Unique Activities | **71** | **8** | 11× lebih sedikit |
| Trace Variants | 30 | 22 | -8 variants |
| Petri Net Places | 46 | 27 | lebih compact |
| Petri Net Transitions | 76 | 37 | lebih compact |
| Fitness | 1.0000 | 1.0000 | → sama |
| Precision | 0.8657 | 0.3844 | ↓ (wajar: enriched lebih general) |
| **Generalization** | 0.0895 | **0.6693** | **↑ +0.58 (signifikan!)** |
| Simplicity | 0.6703 | 0.6667 | → sama |
| F1(fit×prec) | 0.9280 | 0.5554 | disesuaikan |

### Interpretasi:

**Generalization naik dari 0.09 → 0.67** adalah temuan kunci. Ini berarti:
- Model As-Is sangat "overfit" terhadap 71 nama aktivitas unik — hampir tidak bisa
  generalisasi ke trace baru yang belum pernah dilihat
- Model Enriched dengan 6 kategori MAMPU menggeneralisasi — ini adalah tujuan utama
  dari enrichment/abstraction dalam Process Mining
- Precision As-Is tinggi (0.87) karena model dengan 76 transisi memang "sangat spesifik"
  terhadap data training — bukan pertanda baik dalam konteks proses yang bervariasi

### Top DFG Patterns (Enriched):

| Pattern | Freq | Avg Duration |
|---------|------|--------------|
| CLEANING → INSPECTION | 29 | 23.7 jam |
| INSPECTION → TESTING | 26 | 18.8 jam |
| MEASUREMENT → CLEANING | 19 | 9.0 jam |
| SAFETY_INDUCTION → CLEANING | 16 | 0.44 jam |

**Pola quality loop teridentifikasi**: `MEASUREMENT → CLEANING` (19×) mengkonfirmasi
bahwa setelah pengukuran, komponen sering harus dibersihkan ulang — iterasi kualitas.

---

## Desain Keputusan Utama

### ❶ Compound Activity → SPLIT
Aktivitas seperti `"PEMBERSIHAN, PEMERIKSAAN DAN PENGUKURAN CYLINDER HEAD"` di-SPLIT
menjadi 3 event terpisah dengan urutan logis:
```
CLEANING → INSPECTION → MEASUREMENT
```
Durasi dibagi rata. **Tidak di-split = 71+ unique activities, spaghetti model.**

### ❷ Timestamp Kosong → IMPUTE (bukan DROP)
~41% events tidak punya timestamp. Drop = incomplete trace, fitness turun.
Strategi imputasi: posisi proporsional dalam rentang tanggal case + work hours constraint.
Semua hasil imputasi diberi flag `is_imputed=True`.

### ❸ Work Hours 08:00–16:30
Fungsi `add_work_minutes()` melompati di luar jam kerja secara otomatis.
Aktivitas 40 jam yang dimulai Senin 08:00 akan tersebar ke hari-hari berikutnya.

### ❹ AI Annotation (Step 2)
Optional. Menggunakan OpenRouter SDK dengan Claude Sonnet 4.6 untuk:
- Validasi klasifikasi kategori yang ambigu
- Ekstrak `component_name` dan `sub_system` (ENGINE_TOP_END, ELECTRICAL, dll)
- Flag `anomaly_flag` untuk urutan event yang tidak lazim
- Mengaktifkan Object-Centric Process Mining di masa depan
- Streaming response dengan reasoning tokens tracking

---

## Penggunaan di Notebook (Colab)

```python
# Cell pertama di Colab:
!pip install pm4py openai -q
!git clone YOUR_REPO_URL /content/pm_project
%cd /content/pm_project

# Upload CSV:
from google.colab import files
uploaded = files.upload()
import shutil
shutil.move(list(uploaded.keys())[0], 'data/raw/event_log-time.csv')

# Run pipeline:
!python main.py --skip-ai

# Lanjutkan dengan cells notebook...
```

---

## Kompatibilitas Tools

| Tool | File | Cara Import |
|------|------|-------------|
| **ProM** | `*.pnml` | File → Open → Import Net |
| **Disco** | `log_enriched.csv` | Map: case_id, abstracted_activity, timestamp |
| **Celonis** | `log_enriched_ai.csv` | Include component_name sebagai object |
| **PM4Py** | `*.csv` atau `*.xes` | `pm4py.read_xes()` atau load CSV |
| **Power BI** | `conformance_table.csv`, `dfg_*.csv` | Direct import |

---

*pm_project v1.0 — Process Mining Pipeline for Maintenance Event Log Analysis*
