# 🧠 01. Arsitektur Model Machine Learning

Dokumen ini menjelaskan teori dan implementasi tiga algoritma *Supervised Learning* yang dievaluasi pada proyek ini di [src/models.py](file:///d:/Kuliah/1_Data%20Mining/Chatbot%20UAS/Bot-UAS_Datamining/src/models.py).

---

## 1. Multinomial Naive Bayes (MNB)

- **Dasar Teori:** Menggunakan Teorema Bayes dengan asumsi independensi fitur (*naive*):
  $$P(C_k \mid \mathbf{x}) \propto P(C_k) \prod_{i=1}^n P(x_i \mid C_k)$$
- **Kelebihan:** Sangat cepat dilatih, efisien memori, bekerja baik pada teks sederhana.
- **Keterbatasan:** Probabilitas prediksi pada kalimat pendek sering terbagi rata pada banyak kelas karena pengaruh *Laplace smoothing* ($\alpha=1.0$), sehingga nilai *confidence score* puncak cenderung tidak tajam.

---

## 2. Logistic Regression (Multinomial / Softmax)

- **Dasar Teori:** Memetakan kombinasi linear bobot fitur ke dalam distribusi probabilitas kelas menggunakan fungsi Softmax:
  $$P(y = c \mid \mathbf{x}) = \frac{e^{\mathbf{w}_c^T \mathbf{x} + b_c}}{\sum_{k=1}^K e^{\mathbf{w}_k^T \mathbf{x} + b_k}}$$
- **Kelebihan:** Menghasilkan batas keputusan linear yang stabil dan probabilitas terdistribusi lebih proporsional.
- **Regularisasi:** Menggunakan penalti L2 (*Ridge*) untuk mencegah *overfitting* pada vektor berdimensi tinggi.

---

## 3. Linear Support Vector Machine (Linear SVM) + Kalibrasi Probabilitas

- **Dasar Teori:** Menemukan *hyperplane* pemisah dengan margin terbesar (*maximum margin classifier*):
  $$\min_{\mathbf{w}, b} \frac{1}{2} \|\mathbf{w}\|^2 + C \sum_{i=1}^N \xi_i$$
- **Kalibrasi Platt (`CalibratedClassifierCV`):**
  Linear SVM murni hanya menghasilkan nilai jarak margin (*decision function*), bukan nilai probabilitas 0 s/d 1. Oleh karena itu, model dibungkus dengan metode *Platt Scaling* via 3-Fold Cross-Validation menggunakan fungsi sigmoid logistik:
- **Kelebihan Utama:** Memberikan estimasi *confidence score* yang sangat tegas (di atas 75–90% untuk kalimat in-scope yang cocok) dan rendah (di bawah 20–30% untuk pertanyaan acak), menjadikannya **model terbaik** untuk filtering Out-of-Scope (OOS).

---

## 4. Model Tambahan Lintas Paradigma (Tree, Boosting, Neural Net, ONNX, Transformer)

Selain 3 model utama di atas, sistem ini juga mengimplementasikan 5 paradigma lanjutan untuk komparasi komprehensif:

### A. Random Forest (`random_forest` — Bagging Tree Ensemble)
- Menggabungkan 150 pohon keputusan (*decision trees*) yang dilatih pada subset fitur TF-IDF berbeda.
- Memberikan sudut pandang performa algoritma berbasis pohon Data Mining pada ruang fitur teks berdimensi tinggi.

### B. LightGBM (`lightgbm` — Gradient Boosted Decision Trees)
- Membangun pohon keputusan secara sekuensial (*histogram-based gradient boosting*).
- Terbukti menghasilkan **OOS Rejection tertinggi (`71.6%` pada threshold 0.50)** di antara 8 model yang diuji dengan ukuran library ringan (`227.1 MB`).

### C. MLP Classifier (`mlp` — Classical Artificial Neural Network)
- Jaringan saraf tiruan klasik (*Multi-Layer Perceptron* 2 hidden layer `(128, 64)`) di atas vektor TF-IDF sebagai jembatan sebelum masuk ke Deep Learning Transformer.

### D. FastEmbed ONNX (`fastembed_onnx` — ONNX Semantic Embedding)
- Diimplementasikan di `src/fastembed_model.py` menggunakan model `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` di atas **ONNX Runtime** tanpa PyTorch (`154.9 MB` library stack).
- Memahami makna semantik multibahasa dengan latensi jauh lebih cepat dibanding PyTorch CPU.

### E. IndoBERT-Lite (`indobert_lite` — Pretrained Indonesian Transformer)
- Diimplementasikan di `src/transformer_model.py` menggunakan `indobenchmark/indobert-lite-base-p1` (arsitektur ALBERT) dengan `BertTokenizer` (WordPiece), *L2-normalized mean-pooling* pada `last_hidden_state`, dan *regularized logistic head* (`C=5.0`) agar kalibrasi probabilitas OOS tetap tajam.

---

## 5. Mekanisme Seleksi & Penggunaan di Web UI

1. **Evaluasi Terstandarisasi:** Seluruh 8 model dilatih pada data `train` yang sama dan diuji pada data `val + test` serta `oos-test` yang identik (**E7 Model Benchmark** di `scripts/run_experiments.py`).
2. **Persistensi Seluruh Kandidat:** Setiap model disimpan ke folder `models/` (`*.joblib`, `fastembed_onnx/`, `indobert_lite/`).
3. **Eksekusi Interaktif (Streamlit):** Di `app/main.py`, pengguna dapat langsung memilih salah satu dari **8 model** pada sidebar untuk membandingkan prediksi, *confidence score*, dan *inference latency (ms)* secara langsung.

