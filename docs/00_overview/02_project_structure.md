# 📂 02. Struktur Proyek & Penjelasan Berkas

Dokumen ini menjelaskan fungsi dan tanggung jawab setiap direktori dan berkas dalam repositori [Bot-UAS_Datamining](file:///d:/Kuliah/1_Data%20Mining/Chatbot%20UAS/Bot-UAS_Datamining).

---

## 🌳 Pohon Direktori

```text
intent-classification-nlp/
├── app/
│   ├── __init__.py                 # Marker package aplikasi Web UI
│   └── main.py                     # Entry point antarmuka Web UI Chatbot (Streamlit)
│
├── data/
│   ├── raw/                        # Tempat penyimpanan dataset mentah (.csv)
│   ├── processed/                  # Tempat dataset hasil pembersihan / split
│   └── templates/
│       └── dataset_template.csv    # Template referensi 8 kolom standar
│
├── src/
│   ├── __init__.py                 # Inisialisasi package module core
│   ├── preprocessing.py           # Kelas TextPreprocessor (pembersihan, slang, stopwords, stem)
│   ├── feature_extraction.py       # Kelas FeatureExtractor (TF-IDF, N-Grams, persistence)
│   ├── models.py                   # Model factory & IntentClassifierPipeline
│   ├── fastembed_model.py          # Classifier Semantic Embedding via ONNX (FastEmbed)
│   ├── transformer_model.py        # Classifier Transformer (indobenchmark/indobert-lite-base-p1)
│   ├── llm_generator.py            # Stage 2 Hybrid NLG (Qwen2.5-0.5B-Instruct) & JSON formatter
│   ├── benchmark.py                # Pengukuran Latency, Peak RAM, Model Size & Library Size
│   ├── evaluation.py               # Perhitungan Macro F1, plot confusion matrix, & OOS
│   └── utils.py                    # Loader konfigurasi YAML, setting seed, & helper I/O
│
├── notebooks/
│   └── 01_dummy_experiment.ipynb   # Jupyter Notebook untuk eksplorasi interaktif
│
├── models/
│   └── best_model.joblib           # Model terbaik hasil serialisasi pipeline ML
│
├── reports/
│   ├── figures/
│   │   └── confusion_matrix.png    # Gambar plot Confusion Matrix resolusi tinggi (300 DPI)
│   └── metrics/
│       └── experiment_results.json # Hasil ringkasan evaluasi seluruh matriks eksperimen E0–E6
│
├── scripts/
│   ├── validate_dataset.py         # Skrip CLI validasi format dataset & anti-data leakage
│   └── run_experiments.py         # Skrip CLI otomatisasi eksperimen matriks E0–E6
│
├── config.yaml                     # Konfigurasi terpusat parameter eksperimen, path, & UI
├── requirements.txt                # Daftar pustaka dependensi Python
├── .gitignore                      # Berkas pengecualian Git
└── README.md                       # Ringkasan panduan cepat proyek
```

---

## 📑 Penjelasan Detail Per Berkas

### 1. Folder `src/` (Core Logic Library)
- **`src/preprocessing.py`**: Berisi kelas `TextPreprocessor`. Bertugas mengubah kalimat mentah menjadi bentuk baku. Menangani *case folding*, penghapusan karakter khusus, normalisasi kata tidak baku (*slang* seperti `dmn` $\rightarrow$ `dimana`), penghapusan kata umum (*stopwords*), dan pemenggalan kata dasar (*stemming*).
- **`src/feature_extraction.py`**: Berisi kelas `FeatureExtractor`. Bertugas mengubah teks yang sudah bersih menjadi matriks vektor numerik menggunakan algoritma TF-IDF (*Term Frequency-Inverse Document Frequency*) dengan dukungan fitur N-Gram (Unigram dan Bigram).
- **`src/models.py`**: Berisi fungsi `get_model()` untuk menginisialisasi 6 algoritma berbasis TF-IDF (`MultinomialNB`, `LogisticRegression`, `LinearSVM`, `RandomForest`, `LightGBM`, `MLPClassifier`) dan kelas `IntentClassifierPipeline` yang dapat disimpan/dimuat via `joblib`.
- **`src/fastembed_model.py`**: Berisi `FastEmbedIntentClassifier` untuk inferensi semantic embedding (`MiniLM-L12-v2`) berbasis **ONNX Runtime** tanpa PyTorch.
- **`src/transformer_model.py`**: Berisi `TransformerIntentClassifier` untuk *contextual embeddings* berbasis **IndoBERT-Lite** (`indobenchmark/indobert-lite-base-p1`) dengan `BertTokenizer` WordPiece + kalibrasi OOS.
- **`src/llm_generator.py`**: Berisi `LocalQwenResponder` (`Qwen/Qwen2.5-0.5B-Instruct` untuk menyusun pembuka jawaban natural berbahasa Indonesia dengan *refusal guard*) dan `format_facts_deterministic()` untuk merender fakta JSON terstruktur secara presisi tanpa LLM.
- **`src/benchmark.py`**: Berisi utilitas pengukuran efisiensi komputasi (*Training Time*, *Model Load Time*, *Inference Latency*, *Peak RAM* via `psutil`, *Model Size*, dan *Library Dependencies Size*).
- **`src/evaluation.py`**: Berisi fungsi `calculate_metrics()`, `plot_and_save_confusion_matrix()`, dan `evaluate_oos_threshold()`. Bertugas menghitung metrik performa riset dengan fokus utama pada **Macro F1**.
- **`src/utils.py`**: Menyediakan fungsi pembantu seperti `load_config()`, `seed_everything()` untuk menjamin replikasi hasil riset, serta fungsi baca/tulis berkas.

### 2. Folder `scripts/` (Automated Runners)
- **`scripts/validate_dataset.py`**: Skrip mandiri yang memeriksa validitas dataset CSV sebelum dilakukan proses *training*. Memeriksa kelengkapan 8 kolom wajib, keabsahan nilai split (`train`, `val`, `test`, `oos-test`), serta mendeteksi kebocoran data (*Data Leakage*) jika ada kalimat pada data uji yang persis sama dengan data latih.
- **`scripts/generate_expanded_dataset.py`**: Generator dataset sintetis skala besar (10.800 baris unik bebas *data leakage*).
- **`scripts/run_experiments.py`**: Skrip otomasi riset yang menjalankan eksperimen E0 hingga E7 (termasuk benchmark 8 model lintas paradigma), menyimpan log ke `experiment_results.json` & laporan siap salin `experiment_result.txt`, menggambar Confusion Matrix, dan mengekspor model ke folder `models/`.

### 3. Folder `app/` (Web User Interface)
- **`app/main.py`**: Aplikasi web interaktif berbasis Streamlit. Mendukung pemilihan **8 kandidat model (Stage 1)** dan **mode Stage 2 NLG (`Qwen2.5-0.5B-Instruct` / `JSON Terstruktur`)**, *multi-intent clause splitting*, memuat fakta terstruktur dari `data/intent_responses.json`, serta menampilkan skor keyakinan (*confidence score*) dan latensi per tahap.

### 4. Folder `data/`, `models/`, & `reports/` (Data & Artifacts)
- **`data/intent_responses.json`**: Knowledge base berisi **data/fakta terstruktur murni** per kelas intent (terpisah dari kode UI agar mudah diganti domain).
- **`data/raw/`**: Tempat meletakkan berkas CSV dataset mentah Anda (misal `dataset.csv`).
- **`data/templates/dataset_template.csv`**: Contoh acuan format CSV dengan 8 kolom wajib.
- **`models/`**: Menyimpan seluruh model terlatih (`best_model.joblib`, `multinomial_nb.joblib`, `logistic_regression.joblib`, `linear_svm.joblib`, `random_forest.joblib`, `lightgbm.joblib`, `mlp.joblib`, `fastembed_onnx/`, dan `indobert_lite/`).
- **`reports/figures/`**: Folder keluaran gambar visualisasi analisis riset (contoh: `confusion_matrix.png`).
- **`reports/metrics/`**: Folder penyimpanan log hasil evaluasi teknis (`experiment_results.json`) dan laporan teks siap salin (`experiment_result.txt`).

### 5. File Konfigurasi
- **`config.yaml`**: Pusat kendali seluruh parameter sistem (random seed, path direktori, pilihan fitur, kandidat model, dan nilai ambang batas OOS).
- **`requirements.txt`**: Daftar pustaka Python yang wajib diinstal (`pandas`, `scikit-learn`, `sastrawi`, `streamlit`, dll.).
