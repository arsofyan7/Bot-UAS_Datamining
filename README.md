# 🤖 Domain-Agnostic Intent Classification Chatbot (Bahasa Indonesia)

Proyek penelitian Data Mining / Natural Language Processing (NLP) berbasis pendekatan **CRISP-DM** untuk klasifikasi intent teks percakapan Bahasa Indonesia. Proyek ini mengimplementasikan algoritma *Supervised Multi-Class Classification* dengan metrik evaluasi utama **Macro F1** dan dilengkapi dengan antarmuka interaktif Web UI Chatbot berbasis **Streamlit**.

---

## 📌 Fitur Utama

- **Domain-Agnostic Architecture**: Fleksibel untuk diterapkan pada berbagai domain percakapan; knowledge base **data/fakta terstruktur murni** dipisahkan di `data/intent_responses.json`.
- **Hybrid Fact-Grounded NLG (2-Stage Pipeline)**:
  - **Stage 1 (Router & OOS Gate)**: Klasifikasi intent cepat (< 50 ms) yang juga mendukung **Multi-Intent** (memecah 2–3 pertanyaan dalam satu pesan maupun *"informasi lengkap"*) serta menyaring pertanyaan *Out-of-Scope* sebelum menyentuh LLM.
  - **Stage 2 (Response Composer)**: Menggunakan **`Qwen/Qwen2.5-0.5B-Instruct`** lokal (`src/llm_generator.py`) untuk merangkai kalimat pembuka natural dengan *refusal guard* dan menggabungkannya dengan fakta presisi dari JSON (**0% halusinasi**), atau mode **JSON Terstruktur (Tanpa LLM)** untuk latensi instan.
- **Indonesian NLP Preprocessing Pipeline**: Pembersihan teks, case folding, normalisasi kata gaul/slang, stopword removal, dan stemming (khusus Classical ML; sementara model semantik/Transformer memakai *light cleaning* agar konteks terjaga).
- **8 Model dari 8 Paradigma Berbeda**:
  1. **Multinomial Naive Bayes** (*Probabilistic TF-IDF*)
  2. **Logistic Regression** (*Linear Discriminative TF-IDF*)
  3. **Linear SVM (Calibrated)** (*Maximum Margin TF-IDF + Platt Scaling*)
  4. **Random Forest** (*Bagging Tree Ensemble TF-IDF*)
  5. **LightGBM** (*Gradient Boosting TF-IDF*)
  6. **MLP Classifier** (*Classical Neural Network TF-IDF*)
  7. **FastEmbed ONNX** (`paraphrase-multilingual-MiniLM-L12-v2` via *ONNX Runtime*, tanpa PyTorch)
  8. **IndoBERT-Lite** (`indobenchmark/indobert-lite-base-p1` via *PyTorch + HuggingFace Transformers*)
- **Benchmark Komputasi & Deployment Footprint (`E7`)**: Mengukur *Accuracy*, *Macro F1*, *OOS Rejection Rate*, *Training Time*, *Load Time*, *Inference Latency (ms)*, *Peak RAM (psutil)*, *Model Size*, dan *Library Dependencies Size*.
- **Out-of-Scope (OOS) Detection**: Mendeteksi pertanyaan di luar domain menggunakan ambang batas confidence score (*OOS Threshold*).
- **Interactive Web UI (Streamlit)**: Simulasi percakapan langsung dengan dropdown pemilih **8 kandidat model (Stage 1)**, pemilih **mode Stage 2 NLG (`Qwen2.5-0.5B-Instruct` / `JSON Terstruktur`)**, visualisasi *confidence score*, dan *latency* per tahap.

---

## 📂 Struktur Direktori

```text
intent-classification-nlp/
├── app/
│   ├── __init__.py
│   └── main.py                     # Entry point Web UI Chatbot (Streamlit)
├── data/
│   ├── intent_responses.json       # Knowledge base fakta terstruktur (data-only JSON) per intent
│   ├── raw/                        # Dataset mentah (e.g., dataset.csv 10.800 baris)
│   ├── processed/                  # Dataset hasil pembersihan & splitting
│   └── templates/
│       └── dataset_template.csv    # Format standar skema dataset
├── src/
│   ├── __init__.py
│   ├── preprocessing.py           # Pipeline pra-pemrosesan teks Bahasa Indonesia
│   ├── feature_extraction.py       # Vectorizer (TF-IDF, Count, N-Grams)
│   ├── models.py                   # MNB, LogReg, Linear SVM, Random Forest, LightGBM, MLP
│   ├── fastembed_model.py          # Classifier Semantic Embedding via ONNX (FastEmbed)
│   ├── transformer_model.py        # Classifier Transformer (indobenchmark/indobert-lite-base-p1)
│   ├── llm_generator.py            # Stage 2 Hybrid NLG (Qwen2.5-0.5B-Instruct) & JSON formatter
│   ├── benchmark.py                # Pengukuran Latency, Peak RAM, Model Size & Library Size
│   ├── evaluation.py               # Perhitungan Macro F1 & metrik OOS
│   └── utils.py                    # Konfigurasi, seed, dan helper persistence
├── scripts/
│   ├── validate_dataset.py         # Skrip validasi integritas dataset & leakage
│   ├── generate_expanded_dataset.py# Generator dataset sintetis skala besar (10.800 baris)
│   └── run_experiments.py          # Runner eksperimen E0–E7 & benchmark 8 model
├── notebooks/
│   └── 01_dummy_experiment.ipynb   # Notebook eksplorasi & eksperimen
├── models/                         # Folder penyimpanan model (.joblib, fastembed_onnx/, indobert_lite/)
├── reports/
│   ├── figures/                    # Grafik evaluasi & confusion matrix
│   └── metrics/
│       ├── experiment_results.json # Hasil metrik teknis terstruktur (E0–E7)
│       └── experiment_result.txt   # Laporan ringkas siap salin untuk paper/UAS
├── config.yaml                     # Konfigurasi parameter & eksperimen global
├── requirements.txt                # Daftar pustaka dependensi Python
├── .gitignore                      # Konfigurasi git ignore
└── README.md                       # Dokumentasi utama proyek
```

---

## 🚀 Panduan Memulai

### 1. Setup Virtual Environment

Disarankan menggunakan Python 3.10+:

```bash
# Buat virtual environment
python -m venv venv

# Aktifkan virtual environment
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# Windows (CMD):
.\venv\Scripts\activate.bat
# Linux/macOS:
source venv/bin/activate
```

### 2. Instalasi Dependensi

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 🧪 Validasi Dataset

Sebelum melatih model, pastikan file dataset Anda mematuhi skema standar dan bebas dari *Data Leakage*:

```bash
# Validasi file template default
python scripts/validate_dataset.py

# Validasi file dataset kustom
python scripts/validate_dataset.py data/raw/dataset_kamu.csv
```

---

## 💬 Menjalankan Web UI Chatbot

Jalankan antarmuka interaktif Streamlit lokal:

```bash
python -m streamlit run app/main.py
# atau jika streamlit sudah ada di PATH:
# streamlit run app/main.py
```

Setelah perintah dijalankan, antarmuka browser akan terbuka secara otomatis di `http://localhost:8501`.

---

## 📊 Metrik Evaluasi & Hasil Benchmark 8 Model

Proyek ini mengutamakan metrik **Macro F1-Score** untuk menjamin performa klasifikasi yang adil pada setiap kelas intent tanpa terbiaskan oleh ketimpangan distribusi data (*class imbalance*), serta mengukur **Trade-off Efisiensi Deployment** pada dataset **10.800 baris** (`7.680` train, `1.920` eval, `1.200` oos-test):

| Model | Paradigma | Acc | Macro F1 | OOS@0.5 | Latency | Peak RAM | Model Size | Lib Size |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Multinomial NB** | Probabilistic | `1.0000` | `1.0000` | `42.7%` | `2.38 ms` | `449.5 MB` | `57.1 KB` | `303.0 MB` |
| **Logistic Regression** | Linear | `1.0000` | `1.0000` | `62.7%` | `2.34 ms` | `449.5 MB` | `36.0 KB` | `303.0 MB` |
| **Linear SVM** | Maximum Margin | `1.0000` | `1.0000` | `15.6%` | `12.02 ms` | `449.3 MB` | `84.4 KB` | `303.0 MB` |
| **Random Forest** | Bagging Tree | `1.0000` | `1.0000` | `63.0%` | `150.36 ms` | `473.9 MB` | `9.18 MB` | `303.0 MB` |
| **LightGBM** | Gradient Boosting | `0.9995` | `0.9995` | **`71.6%`** | `14.00 ms` | `482.1 MB` | `2.29 MB` | `227.1 MB` |
| **MLP Classifier** | Classical Neural Net | `1.0000` | `1.0000` | `52.4%` | `3.95 ms` | `482.1 MB` | `1.22 MB` | `303.0 MB` |
| **FastEmbed ONNX** | ONNX Semantic | `1.0000` | `1.0000` | `37.4%` | `32.06 ms` | `1617.7 MB` | `480.93 MB` | **`154.9 MB`** |
| **IndoBERT-Lite** | Transformer DL | `0.9984` | `0.9984` | `55.2%` | `98.47 ms` | `1841.0 MB` | `45.29 MB` | `702.5 MB` |

> **Rekomendasi Edge / Raspberry Pi:** Gunakan **`Logistic Regression`** untuk latensi tercepat (`2.34 ms`) & ukuran model terkecil (`36 KB`), atau **`LightGBM`** jika mengutamakan penolakan Out-of-Scope tertinggi (`71.6%`). Laporan lengkap tersedia di `reports/metrics/experiment_result.txt`.
