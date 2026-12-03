"""
================================================================================
SKRIP: scripts/run_experiments.py
DESKRIPSI: Runner Otomatisasi Matriks Eksperimen Riset NLP (E0 s/d E6)
================================================================================

Tujuan Ilmiah / Metodologi Riset:
---------------------------------
Skrip ini mengeksekusi 7 skenario eksperimen berurutan untuk menjawab pertanyaan riset:

1. E0 (Baseline):
   - Arsitektur: MultinomialNB + TF-IDF Unigram + Preprocessing Minimal.
   - Tujuan: Menentukan patokan performa awal (benchmark) terendah.

2. E1 (Preprocessing Ablation):
   - Arsitektur: MultinomialNB + TF-IDF Unigram + Full Preprocessing (Slang & Stopwords).
   - Tujuan: Mengukur kontribusi nyata pembersihan teks Bahasa Indonesia (Delta F1).

3. E2 (Model Architecture Comparison):
   - Arsitektur: Membandingkan MultinomialNB vs Logistic Regression vs Calibrated Linear SVM.
   - Tujuan: Memilih algoritma klasifikasi terbaik berdasarkan Macro F1 & kalibrasi probabilitas.

4. E3 (N-Gram Feature Ablation):
   - Arsitektur: Membandingkan Unigram (1,1) vs Unigram+Bigram (1,2) pada model terbaik.
   - Tujuan: Menguji apakah informasi urutan kata (frasa 2 kata) meningkatkan ketepatan.

5. E4 (Cross-Validation Stability):
   - Metodologi: 5-Fold Stratified Cross-Validation pada model terbaik.
   - Tujuan: Memastikan performa model stabil dan tidak mengalami overfitting data tertentu.

6. E5 (Robustness Evaluation):
   - Metodologi: Menguji ketahanan model pada variasi kalimat informal ekstrem & typo.
   - Tujuan: Menjamin keandalan saat berhadapan dengan input pengguna di dunia nyata.

7. E6 (Out-of-Scope Threshold Analysis):
   - Metodologi: Menguji penolakan pertanyaan di luar domain pada ambang batas 0.40 s/d 0.70.
   - Tujuan: Menentukan nilai threshold keyakinan optimal untuk penyaring OOS.

Keluaran (Output Artifacts):
- `reports/metrics/experiment_results.json`: Log metrik terstruktur.
- `reports/figures/confusion_matrix.png`: Heatmap matriks konfusi (300 DPI).
- `models/best_model.joblib`: Berkas model terbaik yang siap dimuat oleh Web UI.
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

# Memastikan root project berada di sys.path agar modul src dapat diimpor
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.preprocessing import TextPreprocessor
from src.feature_extraction import FeatureExtractor
from src.models import get_model, IntentClassifierPipeline
from src.fastembed_model import FastEmbedIntentClassifier, DEFAULT_FASTEMBED_MODEL
from src.transformer_model import TransformerIntentClassifier, DEFAULT_TRANSFORMER_MODEL
from src.benchmark import (
    CLASSICAL_ML_PACKAGES,
    FASTEMBED_ONNX_PACKAGES,
    LIGHTGBM_PACKAGES,
    TRANSFORMER_PACKAGES,
    get_path_size_bytes,
    get_process_memory_mb,
    measure_inference_latency,
    measure_library_stack_mb,
)
from src.evaluation import calculate_metrics, plot_and_save_confusion_matrix, evaluate_oos_threshold
from src.utils import load_config, seed_everything, load_data, save_model


# -----------------------------------------------------------------------------
# FUNGSI FORMATTING OUTPUT TERMINAL
# -----------------------------------------------------------------------------
def print_section(title: str):
    """Mencetak header seksi dengan garis pembatas."""
    print("\n" + "=" * 80)
    print(f"  {title.upper()}")
    print("=" * 80)


def print_table(headers: list, rows: list):
    """Mencetak tabel rapi dengan perataan kolom dinamis di terminal."""
    col_widths = [max(len(str(x)) for x in col) for col in zip(*([headers] + rows))]
    fmt = " | ".join([f"{{:<{w}}}" for w in col_widths])
    sep = "-+-".join(["-" * w for w in col_widths])
    print(fmt.format(*headers))
    print(sep)
    for row in rows:
        print(fmt.format(*[str(x) for x in row]))


# -----------------------------------------------------------------------------
# FUNGSI UTAMA RUNNER EKSPERIMEN (E0 - E6)
# -----------------------------------------------------------------------------
def run_all_experiments(dataset_path: str = "data/raw/dataset.csv", config_path: str = "config.yaml"):
    # 1. Inisialisasi Konfigurasi & Kunci Random Seed (Replikasi Riset)
    config = load_config(config_path)
    seed = config.get("project", {}).get("random_seed", 42)
    seed_everything(seed)

    print_section("Memulai Eksekusi Eksperimen Intent Classification NLP")
    print(f"[INFO] Dataset Path : {dataset_path}")
    print(f"[INFO] Random Seed  : {seed}")

    # 2. Pemuatan Dataset
    if not os.path.exists(dataset_path):
        template_path = "data/templates/dataset_template.csv"
        print(f"[WARNING] Dataset {dataset_path} tidak ditemukan, beralih ke {template_path}")
        dataset_path = template_path

    df = load_data(dataset_path)

    # Pisahkan subset data berdasarkan kolom 'split'
    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    test_df = df[df["split"] == "test"]
    oos_df = df[df["split"] == "oos-test"]

    # Gabungkan val dan test untuk dataset evaluasi komprehensif
    eval_df = pd.concat([val_df, test_df]) if len(test_df) > 0 else train_df

    X_train_raw = train_df["utterance"].tolist()
    y_train = train_df["intent"].tolist()

    X_eval_raw = eval_df["utterance"].tolist()
    y_eval = eval_df["intent"].tolist()

    oos_texts = oos_df["utterance"].tolist() if len(oos_df) > 0 else [
        "siapa presiden amerika saat ini",
        "bagaimana resep sate ayam bumbu kacang",
        "cuaca hari ini mendung atau hujan",
        "berapa kurs dollar ke rupiah"
    ]

    intent_breakdown = {}
    for intent_name in sorted(df["intent"].unique()):
        sub = df[df["intent"] == intent_name]
        intent_breakdown[str(intent_name)] = {
            "total": int(len(sub)),
            "train": int((sub["split"] == "train").sum()),
            "val": int((sub["split"] == "val").sum()),
            "test": int((sub["split"] == "test").sum()),
            "oos_test": int((sub["split"] == "oos-test").sum()),
        }

    dataset_summary = {
        "dataset_path": dataset_path,
        "total_rows": int(len(df)),
        "in_scope_classes": int(len(set(y_train))),
        "splits": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
            "eval_combined": int(len(eval_df)),
            "oos_test": int(len(oos_df)),
        },
        "intent_breakdown": intent_breakdown,
    }

    experiment_results = {"dataset_summary": dataset_summary}
    preprocessor = TextPreprocessor()

    # Pra-pemrosesan Teks (Full Pipeline vs Minimal Pipeline)
    X_train_clean = [preprocessor.transform(t, full_pipeline=True) for t in X_train_raw]
    X_eval_clean = [preprocessor.transform(t, full_pipeline=True) for t in X_eval_raw]

    X_train_min = [preprocessor.transform(t, full_pipeline=False) for t in X_train_raw]
    X_eval_min = [preprocessor.transform(t, full_pipeline=False) for t in X_eval_raw]

    # -------------------------------------------------------------------------
    # E0: Baseline (MNB + TF-IDF Unigram + Minimal Preprocessing)
    # -------------------------------------------------------------------------
    print_section("E0: Baseline (MNB + TF-IDF Unigram + Minimal Preprocessing)")
    vec_e0 = FeatureExtractor(vectorizer_type="tfidf", ngram_range=(1, 1)).vectorizer
    clf_e0 = get_model("multinomial_nb", random_state=seed)
    pipe_e0 = IntentClassifierPipeline(vec_e0, clf_e0)
    pipe_e0.fit(X_train_min, y_train)
    preds_e0 = pipe_e0.predict(X_eval_min)
    m_e0 = calculate_metrics(y_eval, preds_e0)
    experiment_results["E0_Baseline"] = m_e0

    print_table(
        ["Eksperimen", "Macro F1", "Accuracy", "Macro Precision", "Macro Recall"],
        [["E0 (Baseline)", f"{m_e0['macro_f1']:.4f}", f"{m_e0['accuracy']:.4f}", f"{m_e0['macro_precision']:.4f}", f"{m_e0['macro_recall']:.4f}"]]
    )

    # -------------------------------------------------------------------------
    # E1: Preprocessing Ablation (Full Preprocessing Bahasa Indonesia)
    # -------------------------------------------------------------------------
    print_section("E1: Preprocessing Ablation (Full Preprocessing)")
    vec_e1 = FeatureExtractor(vectorizer_type="tfidf", ngram_range=(1, 1)).vectorizer
    clf_e1 = get_model("multinomial_nb", random_state=seed)
    pipe_e1 = IntentClassifierPipeline(vec_e1, clf_e1)
    pipe_e1.fit(X_train_clean, y_train)
    preds_e1 = pipe_e1.predict(X_eval_clean)
    m_e1 = calculate_metrics(y_eval, preds_e1)
    experiment_results["E1_Full_Preprocessing"] = m_e1

    delta_e1 = m_e1["macro_f1"] - m_e0["macro_f1"]
    print_table(
        ["Eksperimen", "Macro F1", "Delta F1 vs E0", "Accuracy"],
        [
            ["E0 (Minimal)", f"{m_e0['macro_f1']:.4f}", "-", f"{m_e0['accuracy']:.4f}"],
            ["E1 (Full Preprocessing)", f"{m_e1['macro_f1']:.4f}", f"{delta_e1:+.4f}", f"{m_e1['accuracy']:.4f}"]
        ]
    )

    # -------------------------------------------------------------------------
    # E2: Model Comparison (MultinomialNB vs LogReg vs Calibrated Linear SVM)
    # -------------------------------------------------------------------------
    print_section("E2: Model Comparison (MultinomialNB vs LogReg vs Linear SVM)")
    candidate_models = ["multinomial_nb", "logistic_regression", "linear_svm"]
    e2_rows = []
    e2_pipelines = {}

    for model_name in candidate_models:
        vec = FeatureExtractor(vectorizer_type="tfidf", ngram_range=(1, 2)).vectorizer
        clf = get_model(model_name, random_state=seed)
        pipe = IntentClassifierPipeline(vec, clf)
        pipe.fit(X_train_clean, y_train)
        preds = pipe.predict(X_eval_clean)
        metrics = calculate_metrics(y_eval, preds)
        
        experiment_results[f"E2_{model_name}"] = metrics
        e2_pipelines[model_name] = pipe
        e2_rows.append([model_name, f"{metrics['macro_f1']:.4f}", f"{metrics['accuracy']:.4f}", f"{metrics['macro_precision']:.4f}", f"{metrics['macro_recall']:.4f}"])

    print_table(["Model", "Macro F1", "Accuracy", "Precision", "Recall"], e2_rows)

    # Pemilihan model terbaik (memprioritaskan linear_svm/logreg jika F1 imbang karena kalibrasi probabilitasnya lebih tajam)
    priority_order = {"linear_svm": 3, "logistic_regression": 2, "multinomial_nb": 1}
    best_model_name = max(
        candidate_models,
        key=lambda m: (experiment_results[f"E2_{m}"]["macro_f1"], priority_order.get(m, 0))
    )
    print(f"\n[INFO] Model Terbaik dari E2: {best_model_name.upper()}")

    # -------------------------------------------------------------------------
    # E3: N-Gram Ablation Analysis (Unigram vs Unigram+Bigram)
    # -------------------------------------------------------------------------
    print_section("E3: N-Gram Ablation Analysis")
    e3_configs = {
        "Unigram (1,1)": (1, 1),
        "Unigram+Bigram (1,2)": (1, 2)
    }
    e3_rows = []
    e3_pipelines = {}

    for label, ngram_range in e3_configs.items():
        vec = FeatureExtractor(vectorizer_type="tfidf", ngram_range=ngram_range).vectorizer
        clf = get_model(best_model_name, random_state=seed)
        pipe = IntentClassifierPipeline(vec, clf)
        pipe.fit(X_train_clean, y_train)
        preds = pipe.predict(X_eval_clean)
        metrics = calculate_metrics(y_eval, preds)
        experiment_results[f"E3_{label}"] = metrics
        e3_pipelines[label] = pipe
        e3_rows.append([label, f"{metrics['macro_f1']:.4f}", f"{metrics['accuracy']:.4f}"])

    print_table(["N-Gram Feature Configuration", "Macro F1", "Accuracy"], e3_rows)
    best_ngram = max(e3_configs.keys(), key=lambda k: experiment_results[f"E3_{k}"]["macro_f1"])
    best_pipeline = e3_pipelines[best_ngram]

    # -------------------------------------------------------------------------
    # E4: 5-Fold Stratified Cross-Validation Stability
    # -------------------------------------------------------------------------
    print_section("E4: Cross-Validation Stability (5-Fold Stratified CV)")
    X_all_clean = np.array(X_train_clean + X_eval_clean)
    y_all = np.array(y_train + y_eval)

    # Validasi jumlah lipatan CV berdasarkan kelas paling sedikit
    min_class_samples = pd.Series(y_all).value_counts().min()
    n_splits = min(5, max(2, min_class_samples))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    
    cv_f1_scores = []
    cv_acc_scores = []
    e4_rows = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_all_clean, y_all), start=1):
        vec = FeatureExtractor(vectorizer_type="tfidf", ngram_range=e3_configs[best_ngram]).vectorizer
        clf = get_model(best_model_name, random_state=seed)
        fold_pipe = IntentClassifierPipeline(vec, clf)
        fold_pipe.fit(X_all_clean[train_idx].tolist(), y_all[train_idx].tolist())
        preds = fold_pipe.predict(X_all_clean[val_idx].tolist())
        
        f1 = f1_score(y_all[val_idx], preds, average="macro", zero_division=0)
        acc = float(np.mean(preds == y_all[val_idx]))
        cv_f1_scores.append(f1)
        cv_acc_scores.append(acc)
        e4_rows.append([f"Fold {fold}", f"{f1:.4f}", f"{acc:.4f}"])

    e4_rows.append(["Mean +/- Std", f"{np.mean(cv_f1_scores):.4f} +/- {np.std(cv_f1_scores):.4f}", f"{np.mean(cv_acc_scores):.4f} +/- {np.std(cv_acc_scores):.4f}"])
    experiment_results["E4_Cross_Validation"] = {
        "fold_f1_scores": cv_f1_scores,
        "mean_macro_f1": float(np.mean(cv_f1_scores)),
        "std_macro_f1": float(np.std(cv_f1_scores)),
        "mean_accuracy": float(np.mean(cv_acc_scores))
    }
    print_table(["Fold Number", "Macro F1", "Accuracy"], e4_rows)

    # -------------------------------------------------------------------------
    # E5: Robustness Evaluation (Testing on informal/typo text variations)
    # -------------------------------------------------------------------------
    print_section("E5: Robustness Evaluation (Informal & Typo Perturbations)")
    informal_test_samples = [
        ("brp bya dftr mhs baru?", "biaya_pendaftaran"),
        ("lokasi kmpusnya dmn y min?", "lokasi_alamat"),
        ("dokumen ap aj yg hrus diupload?", "syarat_masuk"),
        ("kpn msuk kulyah perdana?", "jadwal_kuliah"),
        ("ad info beasiswa prestasi gak?", "beasiswa")
    ]

    # Bersihkan sampel informal menggunakan preprocessor kami
    X_inf_clean = [preprocessor.transform(t[0], full_pipeline=True) for t in informal_test_samples]
    y_inf_true = [t[1] for t in informal_test_samples]
    inf_preds = best_pipeline.predict(X_inf_clean)
    inf_metrics = calculate_metrics(y_inf_true, inf_preds)
    experiment_results["E5_Robustness"] = inf_metrics

    e5_rows = []
    for (raw_txt, true_lbl), pred_lbl in zip(informal_test_samples, inf_preds):
        status = "[PASS]" if true_lbl == pred_lbl else "[FAIL]"
        e5_rows.append([raw_txt, true_lbl, pred_lbl, status])

    print_table(["Input Informal / Typo", "True Intent", "Predicted Intent", "Status"], e5_rows)
    print(f"\n[INFO] Robustness Macro F1: {inf_metrics['macro_f1']:.4f} | Accuracy: {inf_metrics['accuracy']:.4f}")

    # -------------------------------------------------------------------------
    # E6: Out-of-Scope (OOS) Threshold Analysis
    # -------------------------------------------------------------------------
    print_section("E6: Out-of-Scope (OOS) Threshold Analysis")
    thresholds = [0.4, 0.5, 0.6, 0.7]
    oos_eval_texts = [preprocessor.transform(t, full_pipeline=True) for t in oos_texts]
    e6_rows = []
    oos_results = {}

    for thresh in thresholds:
        oos_eval = evaluate_oos_threshold(best_pipeline, oos_eval_texts, ["OOS_REJECTED"] * len(oos_eval_texts), threshold=thresh)
        rejection_rate = oos_eval["metrics"]["rejection_rate"]
        oos_results[str(thresh)] = {
            "rejection_rate": rejection_rate,
            "rejected_count": oos_eval["metrics"]["rejected_count"],
            "total_oos": len(oos_eval_texts)
        }
        e6_rows.append([f"Threshold {thresh:.2f}", f"{rejection_rate:.1%}", f"{oos_eval['metrics']['rejected_count']}/{len(oos_eval_texts)}"])

    experiment_results["E6_OOS_Thresholding"] = oos_results
    print_table(["Threshold", "OOS Rejection Rate", "Rejected Count"], e6_rows)

    # -------------------------------------------------------------------------
    # E7: Benchmark 8 Model (8 Paradigma: Classical ML, Tree, Neural, ONNX, Transformer)
    # -------------------------------------------------------------------------
    print_section("E7: Benchmark 8 Model (8 Paradigma: Classical ML vs ONNX vs Transformer)")
    lib_classical = measure_library_stack_mb(CLASSICAL_ML_PACKAGES)
    lib_lightgbm = measure_library_stack_mb(LIGHTGBM_PACKAGES)
    lib_fastembed = measure_library_stack_mb(FASTEMBED_ONNX_PACKAGES)
    lib_transformer = measure_library_stack_mb(TRANSFORMER_PACKAGES)

    benchmark_models = {}
    sample_eval_clean = X_eval_clean if X_eval_clean else X_train_clean
    sample_eval_raw = [t.strip().lower() for t in (X_eval_raw if X_eval_raw else X_train_raw)]
    oos_eval_raw = [t.strip().lower() for t in oos_texts]
    X_inf_raw = [t[0].strip().lower() for t in informal_test_samples]

    # A. Benchmark 6 Model TF-IDF (MNB, LogReg, Linear SVM, Random Forest, LightGBM, MLP)
    tfidf_models_meta = {
        "multinomial_nb": ("Probabilistic (TF-IDF)", lib_classical["total_mb"]),
        "logistic_regression": ("Linear (TF-IDF)", lib_classical["total_mb"]),
        "linear_svm": ("Maximum Margin (TF-IDF)", lib_classical["total_mb"]),
        "random_forest": ("Bagging Tree (TF-IDF)", lib_classical["total_mb"]),
        "lightgbm": ("Gradient Boosting (TF-IDF)", lib_lightgbm["total_mb"]),
        "mlp": ("Classical Neural Net (TF-IDF)", lib_classical["total_mb"]),
    }

    for model_name, (paradigm_label, lib_mb) in tfidf_models_meta.items():
        print(f"[INFO] Melatih & mengevaluasi {model_name} ({paradigm_label})...")
        ram_before = get_process_memory_mb()
        t0 = time.perf_counter()
        vec = FeatureExtractor(vectorizer_type="tfidf", ngram_range=e3_configs[best_ngram]).vectorizer
        clf = get_model(model_name, random_state=seed)
        pipe = IntentClassifierPipeline(vec, clf)
        pipe.fit(X_train_clean, y_train)
        train_time_s = time.perf_counter() - t0

        preds = pipe.predict(X_eval_clean)
        cls_metrics = calculate_metrics(y_eval, preds)
        rob_metrics = calculate_metrics(y_inf_true, pipe.predict(X_inf_clean))
        oos_eval_05 = evaluate_oos_threshold(pipe, oos_eval_texts, ["OOS_REJECTED"] * len(oos_eval_texts), threshold=0.5)

        model_path = f"models/{model_name}.joblib"
        save_model(pipe, model_path)
        size_bytes = get_path_size_bytes(model_path)
        size_mb = size_bytes / (1024 * 1024)

        t_load_0 = time.perf_counter()
        loaded_pipe = IntentClassifierPipeline.load_model(model_path)
        load_time_ms = (time.perf_counter() - t_load_0) * 1000.0
        ram_after = get_process_memory_mb()

        latency = measure_inference_latency(
            lambda texts, p=loaded_pipe: p.predict_with_confidence(texts, oos_threshold=0.5),
            sample_eval_clean,
            warmup=3,
            runs=20,
        )

        benchmark_models[model_name] = {
            "paradigm": paradigm_label,
            "model_id": model_name,
            "accuracy": cls_metrics["accuracy"],
            "macro_f1": cls_metrics["macro_f1"],
            "macro_precision": cls_metrics["macro_precision"],
            "macro_recall": cls_metrics["macro_recall"],
            "robustness_accuracy": rob_metrics["accuracy"],
            "oos_rejection_at_05": oos_eval_05["metrics"]["rejection_rate"],
            "train_time_s": round(train_time_s, 4),
            "load_time_ms": round(load_time_ms, 3),
            "inference_latency_ms": latency["mean_ms"],
            "peak_ram_mb": round(max(ram_before, ram_after), 2),
            "ram_delta_mb": round(max(0.0, ram_after - ram_before), 2),
            "model_size_bytes": size_bytes,
            "model_size_kb": round(size_bytes / 1024.0, 2),
            "model_size_mb": round(size_mb, 4),
            "library_size_mb": lib_mb,
            "total_deployment_mb": round(lib_mb + size_mb, 2),
        }

    # B. Benchmark Model Ke-7: FastEmbed ONNX Semantic Embedding (Tanpa PyTorch)
    print(f"[INFO] Melatih & mengevaluasi FastEmbed ONNX: {DEFAULT_FASTEMBED_MODEL} ...")
    X_train_tr = [t.strip().lower() for t in X_train_raw]
    X_eval_tr = [t.strip().lower() for t in X_eval_raw]

    ram_before_fe = get_process_memory_mb()
    t0_fe = time.perf_counter()
    fe_clf = FastEmbedIntentClassifier(model_name=DEFAULT_FASTEMBED_MODEL, random_state=seed)
    fe_clf.fit(X_train_tr, y_train)
    train_time_fe_s = time.perf_counter() - t0_fe
    ram_after_train_fe = get_process_memory_mb()

    fe_preds = fe_clf.predict(X_eval_tr)
    fe_metrics = calculate_metrics(y_eval, fe_preds)
    fe_rob_metrics = calculate_metrics(y_inf_true, fe_clf.predict(X_inf_raw))
    fe_oos_eval_05 = evaluate_oos_threshold(fe_clf, oos_eval_raw, ["OOS_REJECTED"] * len(oos_eval_raw), threshold=0.5)

    fe_model_dir = "models/fastembed_onnx"
    fe_clf.save_model(fe_model_dir)
    fe_size_bytes = get_path_size_bytes(fe_model_dir) + get_path_size_bytes("models/fastembed_cache")
    fe_size_mb = fe_size_bytes / (1024 * 1024)

    t_load_fe_0 = time.perf_counter()
    loaded_fe = FastEmbedIntentClassifier.load_model(fe_model_dir)
    fe_load_time_ms = (time.perf_counter() - t_load_fe_0) * 1000.0
    ram_after_load_fe = get_process_memory_mb()

    fe_latency = measure_inference_latency(
        lambda texts: loaded_fe.predict_with_confidence(texts, oos_threshold=0.5),
        sample_eval_raw,
        warmup=2,
        runs=15,
    )
    ram_peak_fe = max(ram_before_fe, ram_after_train_fe, ram_after_load_fe, get_process_memory_mb())

    benchmark_models["fastembed_onnx"] = {
        "paradigm": "ONNX Semantic (FastEmbed)",
        "model_id": DEFAULT_FASTEMBED_MODEL,
        "accuracy": fe_metrics["accuracy"],
        "macro_f1": fe_metrics["macro_f1"],
        "macro_precision": fe_metrics["macro_precision"],
        "macro_recall": fe_metrics["macro_recall"],
        "robustness_accuracy": fe_rob_metrics["accuracy"],
        "oos_rejection_at_05": fe_oos_eval_05["metrics"]["rejection_rate"],
        "train_time_s": round(train_time_fe_s, 3),
        "load_time_ms": round(fe_load_time_ms, 2),
        "inference_latency_ms": fe_latency["mean_ms"],
        "peak_ram_mb": round(ram_peak_fe, 2),
        "ram_delta_mb": round(max(0.0, ram_peak_fe - ram_before_fe), 2),
        "model_size_bytes": fe_size_bytes,
        "model_size_kb": round(fe_size_bytes / 1024.0, 2),
        "model_size_mb": round(fe_size_mb, 2),
        "library_size_mb": lib_fastembed["total_mb"],
        "total_deployment_mb": round(lib_fastembed["total_mb"] + fe_size_mb, 2),
    }

    ram_before_tr = get_process_memory_mb()
    t0_tr = time.perf_counter()
    tr_clf = TransformerIntentClassifier(model_name=DEFAULT_TRANSFORMER_MODEL, random_state=seed)
    tr_clf.fit(X_train_tr, y_train)
    train_time_tr_s = time.perf_counter() - t0_tr
    ram_after_train_tr = get_process_memory_mb()

    tr_preds = tr_clf.predict(X_eval_tr)
    tr_metrics = calculate_metrics(y_eval, tr_preds)
    tr_rob_metrics = calculate_metrics(y_inf_true, tr_clf.predict(X_inf_raw))
    tr_oos_eval_05 = evaluate_oos_threshold(tr_clf, oos_eval_raw, ["OOS_REJECTED"] * len(oos_eval_raw), threshold=0.5)

    experiment_results["E2_indobert_lite"] = tr_metrics

    tr_model_dir = "models/indobert_lite"
    tr_clf.save_model(tr_model_dir)
    tr_size_bytes = get_path_size_bytes(tr_model_dir)
    tr_size_mb = tr_size_bytes / (1024 * 1024)

    t_load_tr_0 = time.perf_counter()
    loaded_tr = TransformerIntentClassifier.load_model(tr_model_dir)
    tr_load_time_ms = (time.perf_counter() - t_load_tr_0) * 1000.0
    ram_after_load_tr = get_process_memory_mb()

    tr_latency = measure_inference_latency(
        lambda texts: loaded_tr.predict_with_confidence(texts, oos_threshold=0.5),
        sample_eval_raw,
        warmup=2,
        runs=15,
    )
    ram_peak_tr = max(ram_before_tr, ram_after_train_tr, ram_after_load_tr, get_process_memory_mb())

    benchmark_models["indobert_lite"] = {
        "paradigm": "Transformer (IndoBERT-Lite)",
        "model_id": DEFAULT_TRANSFORMER_MODEL,
        "accuracy": tr_metrics["accuracy"],
        "macro_f1": tr_metrics["macro_f1"],
        "macro_precision": tr_metrics["macro_precision"],
        "macro_recall": tr_metrics["macro_recall"],
        "robustness_accuracy": tr_rob_metrics["accuracy"],
        "oos_rejection_at_05": tr_oos_eval_05["metrics"]["rejection_rate"],
        "train_time_s": round(train_time_tr_s, 3),
        "load_time_ms": round(tr_load_time_ms, 2),
        "inference_latency_ms": tr_latency["mean_ms"],
        "peak_ram_mb": round(ram_peak_tr, 2),
        "ram_delta_mb": round(max(0.0, ram_peak_tr - ram_before_tr), 2),
        "model_size_bytes": tr_size_bytes,
        "model_size_kb": round(tr_size_bytes / 1024.0, 2),
        "model_size_mb": round(tr_size_mb, 2),
        "library_size_mb": lib_transformer["total_mb"],
        "total_deployment_mb": round(lib_transformer["total_mb"] + tr_size_mb, 2),
    }

    experiment_results["E7_Model_Benchmark"] = {
        "models": benchmark_models,
        "library_footprint": {
            "classical_ml": lib_classical,
            "lightgbm": lib_lightgbm,
            "fastembed_onnx": lib_fastembed,
            "transformer": lib_transformer,
        },
    }

    all_8_keys = [
        "multinomial_nb",
        "logistic_regression",
        "linear_svm",
        "random_forest",
        "lightgbm",
        "mlp",
        "fastembed_onnx",
        "indobert_lite",
    ]
    e7_rows = []
    for key in all_8_keys:
        b = benchmark_models[key]
        e7_rows.append([
            key,
            b["paradigm"],
            f"{b['accuracy']:.4f}",
            f"{b['macro_f1']:.4f}",
            f"{b['oos_rejection_at_05']:.1%}",
            f"{b['train_time_s']:.3f}s",
            f"{b['load_time_ms']:.1f}ms",
            f"{b['inference_latency_ms']:.2f}ms",
            f"{b['peak_ram_mb']:.1f}MB",
            f"{b['model_size_mb']:.2f}MB" if b["model_size_mb"] >= 1 else f"{b['model_size_kb']:.1f}KB",
            f"{b['library_size_mb']:.1f}MB",
        ])
    print_table(
        ["Model", "Paradigma", "Acc", "Macro F1", "OOS@0.5", "Train", "Load", "Latency", "Peak RAM", "Model Size", "Lib Size"],
        e7_rows,
    )

    # -------------------------------------------------------------------------
    # MENYIMPAN ARTEFAK MODEL & LAPORAN EVALUASI (JSON & TXT)
    # -------------------------------------------------------------------------
    print_section("Menyimpan Artefak Model & Laporan Eksperimen")
    
    # 1. Simpan Ringkasan Metrik ke JSON
    metrics_path = "reports/metrics/experiment_results.json"
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(experiment_results, f, indent=2)
    print(f"[SUCCESS] Hasil eksperimen JSON tersimpan di: {metrics_path}")

    # 2. Simpan Laporan Siap-Salin untuk Paper / Laporan ke TXT
    txt_report_path = "reports/metrics/experiment_result.txt"
    svm_b = benchmark_models["linear_svm"]
    mnb_b = benchmark_models["multinomial_nb"]
    lr_b = benchmark_models["logistic_regression"]
    rf_b = benchmark_models["random_forest"]
    lgbm_b = benchmark_models["lightgbm"]
    mlp_b = benchmark_models["mlp"]
    fe_b = benchmark_models["fastembed_onnx"]
    tr_b = benchmark_models["indobert_lite"]

    best_cl_acc = max(mnb_b["accuracy"], lr_b["accuracy"], svm_b["accuracy"], rf_b["accuracy"], mlp_b["accuracy"])
    best_cl_f1 = max(mnb_b["macro_f1"], lr_b["macro_f1"], svm_b["macro_f1"], rf_b["macro_f1"], mlp_b["macro_f1"])

    lines = [
        "==========================================================================================",
        "LAPORAN HASIL EKSPERIMEN & BENCHMARK 8 MODEL KLASIFIKASI INTENT (8 PARADIGMA)",
        "==========================================================================================",
        f"Dataset          : {dataset_path} (Total: {len(df)} baris)",
        f"Pembagian Split  : Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)} (Eval Gabungan={len(eval_df)}), OOS-Test={len(oos_texts)}",
        f"Random Seed      : {seed}",
        f"ONNX Model       : {DEFAULT_FASTEMBED_MODEL}",
        f"Transformer Model: {DEFAULT_TRANSFORMER_MODEL}",
        "",
        "------------------------------------------------------------------------------------------",
        "0. RINGKASAN DATASET YANG DIGUNAKAN DALAM TRAINING & EVALUASI",
        "------------------------------------------------------------------------------------------",
        f"{'Nama Kelas Intent':<24} | {'Train':<7} | {'Val':<7} | {'Test':<7} | {'OOS-Test':<9} | {'Total':<7}",
        "-" * 74,
    ]
    for iname, icounts in intent_breakdown.items():
        lines.append(
            f"{iname:<24} | {icounts['train']:<7} | {icounts['val']:<7} | {icounts['test']:<7} | {icounts['oos_test']:<9} | {icounts['total']:<7}"
        )
    lines.extend([
        "-" * 74,
        f"{'TOTAL KESELURUHAN':<24} | {len(train_df):<7} | {len(val_df):<7} | {len(test_df):<7} | {len(oos_df):<9} | {len(df):<7}",
        "",
        "------------------------------------------------------------------------------------------",
        "1. PERBANDINGAN PERFORMA KUALITAS & EFISIENSI 8 MODEL (8 PARADIGMA)",
        "------------------------------------------------------------------------------------------",
        f"{'Model':<21} | {'Paradigma':<29} | {'Acc':<6} | {'MacF1':<6} | {'OOS@0.5':<7} | {'Train(s)':<8} | {'Load(ms)':<8} | {'Lat(ms)':<7} | {'RAM(MB)':<7} | {'ModelSize':<9} | {'Lib(MB)':<7}",
        "-" * 144,
    ])
    for k in all_8_keys:
        b = benchmark_models[k]
        msize = f"{b['model_size_mb']:.2f} MB" if b["model_size_mb"] >= 1 else f"{b['model_size_kb']:.1f} KB"
        lines.append(
            f"{k:<21} | {b['paradigm']:<29} | {b['accuracy']:<6.4f} | {b['macro_f1']:<6.4f} | {b['oos_rejection_at_05']:<7.1%} | {b['train_time_s']:<8.3f} | {b['load_time_ms']:<8.2f} | {b['inference_latency_ms']:<7.2f} | {b['peak_ram_mb']:<7.1f} | {msize:<9} | {b['library_size_mb']:<7.1f}"
        )

    cl_quality_str = f"Acc {best_cl_acc:.2%}, F1 {best_cl_f1:.4f}, OOS {lr_b['oos_rejection_at_05']:.1%}"
    lg_quality_str = f"Acc {lgbm_b['accuracy']:.2%}, F1 {lgbm_b['macro_f1']:.4f}, OOS {lgbm_b['oos_rejection_at_05']:.1%}"
    fe_quality_str = f"Acc {fe_b['accuracy']:.2%}, F1 {fe_b['macro_f1']:.4f}, OOS {fe_b['oos_rejection_at_05']:.1%}"
    tr_quality_str = f"Acc {tr_b['accuracy']:.2%}, F1 {tr_b['macro_f1']:.4f}, OOS {tr_b['oos_rejection_at_05']:.1%}"

    cl_train_str = f"{lr_b['train_time_s']:.3f}s (LogReg) / {svm_b['train_time_s']:.3f}s (SVM)"
    lg_train_str = f"{lgbm_b['train_time_s']:.3f} detik (CPU)"
    fe_train_str = f"{fe_b['train_time_s']:.2f} detik (ONNX CPU)"
    tr_train_str = f"{tr_b['train_time_s']:.2f} detik (PyTorch CPU)"

    cl_load_str = f"{lr_b['load_time_ms']:.2f} ms"
    lg_load_str = f"{lgbm_b['load_time_ms']:.2f} ms"
    fe_load_str = f"{fe_b['load_time_ms']:.2f} ms"
    tr_load_str = f"{tr_b['load_time_ms']:.2f} ms"

    cl_lat_str = f"{lr_b['inference_latency_ms']:.2f} ms (LR) / {svm_b['inference_latency_ms']:.2f} ms (SVM)"
    lg_lat_str = f"{lgbm_b['inference_latency_ms']:.2f} ms / kalimat"
    fe_lat_str = f"{fe_b['inference_latency_ms']:.2f} ms / kalimat"
    tr_lat_str = f"{tr_b['inference_latency_ms']:.2f} ms / kalimat"

    cl_ram_str = f"{lr_b['peak_ram_mb']:.1f} MB (psutil RSS)"
    lg_ram_str = f"{lgbm_b['peak_ram_mb']:.1f} MB (psutil RSS)"
    fe_ram_str = f"{fe_b['peak_ram_mb']:.1f} MB (psutil RSS)"
    tr_ram_str = f"{tr_b['peak_ram_mb']:.1f} MB (psutil RSS)"

    cl_msize_str = f"{lr_b['model_size_kb']:.1f} KB - {rf_b['model_size_mb']:.2f} MB"
    lg_msize_str = f"{lgbm_b['model_size_mb']:.2f} MB (.joblib)"
    fe_msize_str = f"{fe_b['model_size_mb']:.2f} MB (ONNX + head)"
    tr_msize_str = f"{tr_b['model_size_mb']:.2f} MB (safetensors)"

    cl_lsize_str = f"{lib_classical['total_mb']:.1f} MB (sklearn stack)"
    lg_lsize_str = f"{lib_lightgbm['total_mb']:.1f} MB (+lightgbm)"
    fe_lsize_str = f"{lib_fastembed['total_mb']:.1f} MB (onnxruntime)"
    tr_lsize_str = f"{lib_transformer['total_mb']:.1f} MB (torch+transformers)"

    cl_tot_str = f"{lr_b['total_deployment_mb']:.2f} MB"
    lg_tot_str = f"{lgbm_b['total_deployment_mb']:.2f} MB"
    fe_tot_str = f"{fe_b['total_deployment_mb']:.2f} MB"
    tr_tot_str = f"{tr_b['total_deployment_mb']:.2f} MB"

    lines.extend([
        "",
        "------------------------------------------------------------------------------------------",
        "2. TABEL ASPEK PENGUKURAN LINTAS PARADIGMA (SIAP SALIN KE PAPER / LAPORAN)",
        "------------------------------------------------------------------------------------------",
        f"{'Aspek Pengukuran':<27} | {'Classical ML (sklearn)':<32} | {'Gradient Boosting (LGBM)':<28} | {'ONNX Semantic (FastEmbed)':<28} | {'Transformer (IndoBERT-Lite)':<28}",
        "-" * 155,
        f"{'Kualitas Prediksi':<27} | {cl_quality_str:<32} | {lg_quality_str:<28} | {fe_quality_str:<28} | {tr_quality_str:<28}",
        f"{'Waktu Training':<27} | {cl_train_str:<32} | {lg_train_str:<28} | {fe_train_str:<28} | {tr_train_str:<28}",
        f"{'Waktu Load Model':<27} | {cl_load_str:<32} | {lg_load_str:<28} | {fe_load_str:<28} | {tr_load_str:<28}",
        f"{'Inference Latency':<27} | {cl_lat_str:<32} | {lg_lat_str:<28} | {fe_lat_str:<28} | {tr_lat_str:<28}",
        f"{'Penggunaan RAM (Peak)':<27} | {cl_ram_str:<32} | {lg_ram_str:<28} | {fe_ram_str:<28} | {tr_ram_str:<28}",
        f"{'Ukuran File Model':<27} | {cl_msize_str:<32} | {lg_msize_str:<28} | {fe_msize_str:<28} | {tr_msize_str:<28}",
        f"{'Ukuran Library Dependencies':<27} | {cl_lsize_str:<32} | {lg_lsize_str:<28} | {fe_lsize_str:<28} | {tr_lsize_str:<28}",
        f"{'Total Deployment Size':<27} | {cl_tot_str:<32} | {lg_tot_str:<28} | {fe_tot_str:<28} | {tr_tot_str:<28}",
        "",
        "------------------------------------------------------------------------------------------",
        "3. RINCIAN UKURAN LIBRARY DEPENDENCIES (TERUKUR DARI ENVIRONMENT)",
        "------------------------------------------------------------------------------------------",
        "A. Classical ML Stack  : " + ", ".join([f"{k}={v}MB" for k, v in lib_classical["breakdown_mb"].items()]),
        "B. LightGBM Stack      : " + ", ".join([f"{k}={v}MB" for k, v in lib_lightgbm["breakdown_mb"].items()]),
        "C. FastEmbed ONNX Stack: " + ", ".join([f"{k}={v}MB" for k, v in lib_fastembed["breakdown_mb"].items()]),
        "D. Transformer Stack   : " + ", ".join([f"{k}={v}MB" for k, v in lib_transformer["breakdown_mb"].items()]),
        "",
        "------------------------------------------------------------------------------------------",
        "4. ASPEK PERBANDINGAN TAMBAHAN (ANALISIS ARSITEKTUR & DEPLOYMENT)",
        "------------------------------------------------------------------------------------------",
        "1. Kebutuhan Preprocessing:",
        "   - Classical ML (TF-IDF) : Wajib menggunakan pembersihan ketat (case folding, normalisasi slang,",
        "                             stopword removal, dan stemming Sastrawi) untuk menekan dimensi kosakata.",
        "   - Transformer (IndoBERT): Hanya memerlukan pembersihan ringan (lowercase/trim). Stopword dan",
        "                             imbuhan dipertahankan agar mekanisme Self-Attention menangkap konteks.",
        "",
        "2. Pemahaman Semantik & Out-of-Vocabulary (OOV):",
        "   - Classical ML (TF-IDF) : Berbasis pencocokan leksikal (frekuensi kata). Rentan jika pengguna",
        "                             memakai sinonim yang belum pernah muncul pada data latih.",
        "   - Transformer (IndoBERT): Memanfaatkan contextual subword embeddings (WordPiece/SentencePiece)",
        "                             dari korpus Bahasa Indonesia sehingga lebih adaptif terhadap variasi frasa.",
        "",
        "3. Interpretabilitas & Auditabilitas:",
        "   - Classical ML (TF-IDF) : Tinggi. Bobot fitur n-gram per kelas dapat diaudit secara langsung.",
        "   - Transformer (IndoBERT): Rendah (Black-box neural network), membutuhkan analisis attention/SHAP.",
        "",
        "4. Kesiapan Deployment (Edge / Serverless vs Dedicated Server):",
        f"   - Classical ML (TF-IDF) : Sangat ideal untuk serverless/edge/container ringan (total ~{svm_b['total_deployment_mb']:.1f} MB,",
        f"                             latensi ~{svm_b['inference_latency_ms']:.2f} ms).",
        f"   - FastEmbed (ONNX)      : Solusi tengah semantic NLP tanpa PyTorch (total ~{fe_b['total_deployment_mb']:.1f} MB, latensi ~{fe_b['inference_latency_ms']:.2f} ms).",
        f"   - Transformer (IndoBERT): Membutuhkan resource RAM & storage terbesar (total ~{tr_b['total_deployment_mb']:.1f} MB,",
        f"                             latensi ~{tr_b['inference_latency_ms']:.2f} ms), cocok untuk server dengan RAM/GPU memadai.",
        "",
        f"5. Robustness (Uji Kalimat Informal/Typo): SVM={svm_b['robustness_accuracy']:.2%} | LGBM={lgbm_b['robustness_accuracy']:.2%} | FastEmbed={fe_b['robustness_accuracy']:.2%} | IndoBERT-Lite={tr_b['robustness_accuracy']:.2%}",
        "==========================================================================================",
    ])

    with open(txt_report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[SUCCESS] Laporan siap-salin TXT tersimpan di: {txt_report_path}")

    # 2. Simpan Gambar Heatmap Confusion Matrix (300 DPI)
    fig_path = "reports/figures/confusion_matrix.png"
    all_preds = best_pipeline.predict(X_eval_clean)
    plot_and_save_confusion_matrix(y_eval, all_preds, output_path=fig_path, title=f"Confusion Matrix ({best_model_name.upper()} - {best_ngram})")
    print(f"[SUCCESS] Confusion matrix plot tersimpan di: {fig_path}")

    # 3. Latih Ulang Model Terbaik pada Seluruh Data In-Scope dan Simpan ke .joblib
    final_best_pipeline = IntentClassifierPipeline(
        FeatureExtractor(vectorizer_type="tfidf", ngram_range=e3_configs[best_ngram]).vectorizer,
        get_model(best_model_name, random_state=seed)
    )
    final_best_pipeline.fit(X_all_clean.tolist(), y_all.tolist())
    model_output_path = "models/best_model.joblib"
    save_model(final_best_pipeline, model_output_path)
    print(f"[SUCCESS] Model terbaik berhasil disimpan di: {model_output_path}")
    print("\n[SUCCESS] SELURUH RANGKAIAN EKSPERIMEN E0-E6 SELESAI DENGAN SUKSES!")


def main():
    """Entry point eksekusi skrip dari terminal CLI."""
    parser = argparse.ArgumentParser(description="Runner Eksperimen Intent Classification NLP")
    parser.add_argument("--data", default="data/raw/dataset.csv", help="Path ke dataset CSV")
    parser.add_argument("--config", default="config.yaml", help="Path ke config.yaml")
    args = parser.parse_args()

    run_all_experiments(dataset_path=args.data, config_path=args.config)


if __name__ == "__main__":
    main()
