"""
================================================================================
MODUL: src/benchmark.py
DESKRIPSI: Pengukuran Efisiensi Komputasi, Memori, Ukuran Model & Library Stack
================================================================================
"""

import importlib.metadata as importlib_metadata
import os
import time
from typing import Any, Callable, Dict, List

import numpy as np
import psutil


CLASSICAL_ML_PACKAGES = [
    "scikit-learn",
    "scipy",
    "numpy",
    "joblib",
    "sastrawi",
    "nltk",
    "pandas",
]

LIGHTGBM_PACKAGES = [
    "lightgbm",
    "scikit-learn",
    "scipy",
    "numpy",
    "joblib",
    "sastrawi",
]

FASTEMBED_ONNX_PACKAGES = [
    "fastembed",
    "onnxruntime",
    "tokenizers",
    "scikit-learn",
    "numpy",
    "joblib",
]

TRANSFORMER_PACKAGES = [
    "torch",
    "transformers",
    "tokenizers",
    "huggingface-hub",
    "safetensors",
    "sentencepiece",
    "accelerate",
    "numpy",
]


def get_process_memory_mb() -> float:
    """Mengembalikan penggunaan RAM (RSS) proses saat ini dalam Megabyte (MB)."""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)


def get_path_size_bytes(path: str) -> int:
    """Menghitung total ukuran file atau direktori (rekursif) dalam byte."""
    if not os.path.exists(path):
        return 0
    if os.path.isfile(path):
        return os.path.getsize(path)
    total = 0
    for root, _dirs, files in os.walk(path):
        for fname in files:
            fpath = os.path.join(root, fname)
            if os.path.isfile(fpath):
                total += os.path.getsize(fpath)
    return total


def get_package_size_mb(package_name: str) -> float:
    """Mengukur ukuran terinstal sebuah paket Python di site-packages (MB)."""
    try:
        dist = importlib_metadata.distribution(package_name)
    except importlib_metadata.PackageNotFoundError:
        return 0.0

    total_bytes = 0
    files = dist.files or []
    for f in files:
        try:
            full_path = dist.locate_file(f)
            if os.path.isfile(full_path):
                total_bytes += os.path.getsize(full_path)
        except OSError:
            continue
    return total_bytes / (1024 * 1024)


def measure_library_stack_mb(packages: List[str]) -> Dict[str, Any]:
    """Mengukur total ukuran stack library beserta rincian per paket (MB)."""
    breakdown: Dict[str, float] = {}
    total_mb = 0.0
    for pkg in packages:
        sz = get_package_size_mb(pkg)
        breakdown[pkg] = round(sz, 2)
        total_mb += sz
    return {
        "total_mb": round(total_mb, 2),
        "breakdown_mb": breakdown,
    }


def measure_inference_latency(
    predict_fn: Callable[[List[str]], Any],
    sample_texts: List[str],
    warmup: int = 3,
    runs: int = 20,
) -> Dict[str, float]:
    """Mengukur latensi inferensi per kalimat (ms) setelah warm-up."""
    if not sample_texts:
        return {"mean_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}

    for i in range(warmup):
        predict_fn([sample_texts[i % len(sample_texts)]])

    latencies_ms = []
    for i in range(runs):
        text = sample_texts[i % len(sample_texts)]
        t0 = time.perf_counter()
        predict_fn([text])
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)

    return {
        "mean_ms": round(float(np.mean(latencies_ms)), 3),
        "min_ms": round(float(np.min(latencies_ms)), 3),
        "max_ms": round(float(np.max(latencies_ms)), 3),
    }
