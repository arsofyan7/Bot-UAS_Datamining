import os
import sys
sys.path.insert(0, os.path.abspath("."))

from src.preprocessing import TextPreprocessor
from src.utils import load_model, load_config

config = load_config('config.yaml')
model_pipeline = load_model('models/best_model.joblib')
preprocessor = TextPreprocessor()

queries = [
    "kamu kampus apa?",
    "kamu universitas apa?",
    "bagaimana saya pergi ke kampus?",
    "informasi pendaftaran?",
    "beri tahu saya tentang beasiswa dong",
    "lokasi kampus?",
    "kasih tau gua lu kampusnya dimana",
    "beri tahu saya nomor telepon kampus",
]

print("=== HASIL TRANSFORM & PREDIKSI MODEL ===")
for q in queries:
    cleaned = preprocessor.transform(q, full_pipeline=True)
    res_list = model_pipeline.predict_with_confidence([cleaned], oos_threshold=0.5)
    res = res_list[0]
    
    probs = model_pipeline.predict_proba([cleaned])[0]
    classes = model_pipeline.classes_
    sorted_idx = probs.argsort()[::-1]
    top3 = [(classes[i], round(probs[i]*100, 2)) for i in sorted_idx[:3]]
    
    print(f"Query: '{q}'")
    print(f"  Transform (Cleaned): '{cleaned}'")
    print(f"  Result Intent: {res['intent']} | Confidence: {res['confidence']*100:.2f}% | is_oos: {res['is_oos']}")
    print(f"  Top 3 Probs: {top3}")
    print("-" * 50)
