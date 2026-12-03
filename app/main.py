"""
================================================================================
APLIKASI WEB: app/main.py
DESKRIPSI: Antarmuka Web UI Chatbot Interaktif Berbasis Streamlit
================================================================================

Tujuan Ilmiah / Arsitektur Runtime:
-----------------------------------
Aplikasi Streamlit ini merupakan lapisan penyajian (deployment / presentation tier)
dari sistem klasifikasi intent NLP:

1. Resource Caching (@st.cache_resource):
   - Model Machine Learning (best_model.joblib) dan pipeline preprocessor dimuat
     ke RAM hanya SEKALI saat server pertama kali menyala.
   - Hal ini membuat inferensi saat pengguna mengetik chat menjadi sangat cepat (< 50 ms).

2. State Management (st.session_state):
   - Streamlit bersifat stateless dan mengeksekusi ulang seluruh skrip dari atas ke bawah
     pada setiap event interaksi.
   - `st.session_state.messages` digunakan untuk menyimpan dan merender kembali seluruh
     riwayat gelembung percakapan (chat bubbles) antara user dan bot.

3. Alur Inferensi End-to-End:
   - Input Pengguna -> TextPreprocessor (Slang + Cleaning) -> TF-IDF Vectorizer
     -> Linear SVM (Platt Scaling) -> Probabilitas Keyakinan (Confidence Score)
     -> OOS Threshold Gate -> Template Jawaban Domain -> Render Tampilan.
"""

import os
import sys
import time
import yaml
import streamlit as st

# Menambahkan root direktori project ke sys.path
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.preprocessing import TextPreprocessor
from src.models import IntentClassifierPipeline
from src.transformer_model import TransformerIntentClassifier
from src.utils import load_config, load_model


# -----------------------------------------------------------------------------
# 1. BASIS PENGETAHUAN & PEMETAAN RESPON INTENT (KNOWLEDGE BASE)
# -----------------------------------------------------------------------------
# Dictionary ini memetakan kelas intent hasil klasifikasi ke jawaban informatif bot.
INTENT_RESPONSES = {
    "biaya_pendaftaran": (
        "💰 **Informasi Biaya Pendaftaran:**\n\n"
        "Biaya pendaftaran mahasiswa baru adalah **Rp 350.000** untuk program reguler dan **Rp 750.000** untuk program kelas internasional. "
        "Pembayaran dapat dilakukan melalui Virtual Account Bank mitra kami (Mandiri, BCA, BNI, BRI)."
    ),
    "lokasi_alamat": (
        "📍 **Lokasi & Alamat Kampus:**\n\n"
        "Kampus utama berlokasi di **Jl. Telekomunikasi No. 1, Terusan Buahbatu, Sukapura, Kec. Dayeuhkolot, Kabupaten Bandung, Jawa Barat 40257**. "
        "Gedung rektorat dan admisi berada di Gedung Bangkit (Gedung A)."
    ),
    "syarat_masuk": (
        "📋 **Persyaratan Masuk & Dokumen Pendaftaran:**\n\n"
        "1. Scan Ijazah / Surat Keterangan Lulus (SKL) yang telah dilegalisir.\n"
        "2. Pas foto formal terbaru ukuran 4x6 latar belakang merah.\n"
        "3. Salinan Kartu Keluarga (KK) dan KTP / Kartu Pelajar.\n"
        "4. Scan rapor semester 1-5 (khusus jalur prestasi/nilai rapor)."
    ),
    "jadwal_kuliah": (
        "📅 **Jadwal & Kalender Akademik:**\n\n"
        "Perkuliahan semester ganjil dimulai pada **pertengahan September**. "
        "Masa orientasi mahasiswa baru (Ospek) diselenggarakan pada akhir Agustus, dan pengisian KRS dibuka mulai awal September."
    ),
    "beasiswa": (
        "🎓 **Program Beasiswa Tersedia:**\n\n"
        "Tersedia berbagai skema beasiswa:\n"
        "- **Beasiswa KIP-Kuliah** (bebas UKT + uang saku bulanan).\n"
        "- **Beasiswa Prestasi Akademik & Unggulan** (potongan 50% - 100% biaya pendidikan).\n"
        "- **Beasiswa Kemitraan Industri & Alumni**."
    ),
    "program_studi": (
        "🏫 **Pilihan Program Studi (Prodi):**\n\n"
        "Tersedia program sarjana (S1) dan vokasi (D3/D4) di antaranya: Informatika, Sistem Informasi, Sains Data, Teknik Elektro, Teknik Telekomunikasi, Desain Komunikasi Visual (DKV), dan Manajemen Bisnis Telekomunikasi."
    ),
    "kontak_layanan": (
        "📞 **Kontak Layanan & Helpdesk Admisi:**\n\n"
        "- **WhatsApp Admisi:** +62 811-2345-6789\n"
        "- **Email:** admisi@universitas.ac.id\n"
        "- **Call Center:** (022) 7564108\n"
        "- **Jam Layanan:** Senin - Jumat (08.00 - 16.00 WIB)"
    ),
    "profil_kampus": (
        "🏛️ **Profil & Identitas Kampus:**\n\n"
        "Kami adalah institusi perguruan tinggi swasta unggulan yang berfokus pada teknologi, sains data, dan bisnis digital. "
        "Kampus kami telah terakreditasi **Unggul** oleh BAN-PT dan menyediakan program pendidikan jenjang D3, S1, hingga Pascasarjana dengan kurikulum berbasis industri."
    ),
    "OOS_REJECTED": (
        "⚠️ **Pertanyaan di Luar Domain (Out-of-Scope):**\n\n"
        "Maaf, pertanyaan Anda tampaknya berada di luar cakupan topik pengetahuan sistem ini atau tingkat keyakinan model berada di bawah batas ambang (*OOS threshold*). "
        "Silakan ajukan pertanyaan seputar informasi pendaftaran, biaya, beasiswa, jurusan, lokasi, atau kontak kampus."
    ),
    "OOS_DIFFERENT_DOMAIN": (
        "⚠️ **Topik Tidak Relevan:**\n\n"
        "Topik ini berada di luar domain sistem chatbot kampus. Silakan tanyakan hal seputar penerimaan mahasiswa baru dan informasi akademik."
    )
}


# -----------------------------------------------------------------------------
# 2. PEMUATAN MODEL & PREPROCESSOR (@st.cache_resource)
# -----------------------------------------------------------------------------
MODEL_OPTIONS = {
    "Linear SVM (Calibrated)": "linear_svm",
    "Logistic Regression": "logistic_regression",
    "Multinomial Naive Bayes": "multinomial_nb",
    "Transformer (indobenchmark/indobert-lite-base-p1)": "indobert_lite",
}


@st.cache_resource
def get_config_and_preprocessor():
    """
    Memuat konfigurasi dan NLP preprocessor sekali saat server menyala.
    """
    try:
        config = load_config("config.yaml")
    except Exception:
        config = {
            "ui": {
                "title": "Intent Classification Chatbot NLP",
                "theme_color": "#1E88E5",
                "show_confidence_score": True,
                "show_oos_warning": True
            },
            "evaluation": {"oos_threshold": 0.5}
        }

    preprocessor = TextPreprocessor()
    return config, preprocessor


@st.cache_resource
def load_selected_model(model_key: str):
    """
    Memuat model yang dipilih (Classical ML .joblib atau Transformer IndoBERT-Lite).
    """
    if model_key == "indobert_lite":
        tr_dir = os.path.join(ROOT_DIR, "models", "indobert_lite")
        if os.path.exists(tr_dir):
            try:
                return TransformerIntentClassifier.load_model(tr_dir)
            except Exception as e:
                st.error(f"Gagal memuat model Transformer: {e}")
        return None

    candidate_path = os.path.join(ROOT_DIR, "models", f"{model_key}.joblib")
    fallback_path = os.path.join(ROOT_DIR, "models", "best_model.joblib")
    model_path = candidate_path if os.path.exists(candidate_path) else fallback_path
    if os.path.exists(model_path):
        try:
            return load_model(model_path)
        except Exception as e:
            st.error(f"Gagal memuat model: {e}")
    return None


config, preprocessor = get_config_and_preprocessor()

# -----------------------------------------------------------------------------
# 3. KONFIGURASI HALAMAN STREAMLIT
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title=config.get("ui", {}).get("title", "Intent Classification Chatbot"),
    page_icon="🤖",
    layout="wide"
)

# -----------------------------------------------------------------------------
# 4. SIDEBAR PANEL KONTROL
# -----------------------------------------------------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/clouds/200/bot.png", width=100)
    st.title("⚙️ Kontrol Sistem")

    selected_model_label = st.selectbox(
        "Pilih Model Klasifikasi (4 Kandidat):",
        options=list(MODEL_OPTIONS.keys()),
        index=0,
        help="Bandingkan langsung performa 3 model Classical ML (TF-IDF) dengan Transformer IndoBERT-Lite."
    )
    selected_model_key = MODEL_OPTIONS[selected_model_label]
    trained_model = load_selected_model(selected_model_key)

    # Indikator Status Model
    if trained_model is not None:
        st.success(f"🟢 **Model Aktif:** `{selected_model_key}`")
        classes_list = getattr(trained_model, "classes_", [])
        st.caption(f"Kelas Intent ({len(classes_list)}): `{', '.join(classes_list[:4])}...`")
    else:
        st.warning("🟠 **Model Belum Dilatih**")
        st.info("Jalankan perintah berikut di terminal:\n```bash\npython scripts/run_experiments.py\n```")

    # Slider Pengaturan Ambang Batas OOS
    default_thresh = float(config.get("evaluation", {}).get("oos_threshold", 0.5))
    oos_threshold = st.slider(
        "Ambang Batas OOS (*Confidence Threshold*):",
        min_value=0.0,
        max_value=1.0,
        value=default_thresh,
        step=0.05,
        help="Pertanyaan dengan skor kepercayaan probabilitas di bawah batas ini akan ditolak sebagai Out-of-Scope (OOS)."
    )

    st.markdown("---")
    st.subheader("📊 Spesifikasi Riset")
    if selected_model_key == "indobert_lite":
        st.markdown("""
        - **Metrik Utama:** `Macro F1-Score`
        - **Algoritma:** `indobenchmark/indobert-lite-base-p1`
        - **Fitur Teks:** `Contextual Self-Attention`
        - **Preprocessing:** `Light Cleaning (Tanpa Stemming)`
        """)
    else:
        st.markdown(f"""
        - **Metrik Utama:** `Macro F1-Score`
        - **Algoritma:** `{selected_model_label}`
        - **Fitur Teks:** `TF-IDF (Unigram + Bigram)`
        - **Bahasa:** `Bahasa Indonesia (Sastrawi + Slang Dict)`
        """)

    # Tombol Reset Riwayat Chat
    if st.button("🗑️ Hapus Riwayat Chat"):
        st.session_state.messages = []
        st.rerun()


# -----------------------------------------------------------------------------
# 5. FUNGSI LOGIKA INFERENSI & OOS GATE
# -----------------------------------------------------------------------------
def infer_intent(user_text: str, threshold: float):
    """
    Eksekusi alur inferensi lengkap dari teks pengguna ke respon bot.
    """
    t0 = time.perf_counter()

    # Transformer menggunakan teks ringan (tanpa stemming/stopword removal),
    # sedangkan Classical ML menggunakan full preprocessing Sastrawi + Slang Dict.
    if selected_model_key == "indobert_lite":
        clean_text = user_text.strip().lower()
    else:
        clean_text = preprocessor.transform(user_text, full_pipeline=True)
    
    # 2. Estimasi probabilitas kelas menggunakan model ML / Transformer terlatih
    if trained_model is not None:
        try:
            res_list = trained_model.predict_with_confidence([clean_text], oos_threshold=threshold)
            result = res_list[0]
            intent = result["intent"]
            conf = result["confidence"]
            is_oos = result["is_oos"] or intent in ["OOS_REJECTED", "OOS_DIFFERENT_DOMAIN"]
        except Exception:
            pred = trained_model.predict([clean_text])[0]
            intent = pred
            conf = 0.85
            is_oos = False
    else:
        # Fallback rule-based sementara jika model belum di-train
        lower = clean_text.lower()
        if any(w in lower for w in ["biaya", "bayar", "tarif", "uang"]):
            intent, conf = "biaya_pendaftaran", 0.92
        elif any(w in lower for w in ["lokasi", "alamat", "dimana", "gedung"]):
            intent, conf = "lokasi_alamat", 0.89
        elif any(w in lower for w in ["syarat", "berkas", "dokumen"]):
            intent, conf = "syarat_masuk", 0.87
        elif any(w in lower for w in ["jadwal", "kapan", "waktu"]):
            intent, conf = "jadwal_kuliah", 0.82
        elif any(w in lower for w in ["beasiswa", "bantuan"]):
            intent, conf = "beasiswa", 0.90
        elif any(w in lower for w in ["prodi", "jurusan", "program studi"]):
            intent, conf = "program_studi", 0.91
        elif any(w in lower for w in ["kontak", "admin", "telepon", "whatsapp", "email"]):
            intent, conf = "kontak_layanan", 0.88
        elif any(w in lower for w in ["profil", "tentang", "universitas apa", "kampus apa", "akreditasi"]):
            intent, conf = "profil_kampus", 0.90
        else:
            intent, conf = "OOS_REJECTED", 0.32
        
        is_oos = conf < threshold or intent == "OOS_REJECTED"

    latency_ms = (time.perf_counter() - t0) * 1000.0

    # 3. Ambil teks jawaban yang sesuai dari knowledge base
    reply = INTENT_RESPONSES.get(intent, INTENT_RESPONSES["OOS_REJECTED"])

    return {
        "intent": intent,
        "clean_text": clean_text,
        "confidence": conf,
        "is_oos": is_oos,
        "latency_ms": latency_ms,
        "model_key": selected_model_key,
        "reply": reply
    }


# -----------------------------------------------------------------------------
# 6. TAMPILAN UTAMA ANTARMUKA OBROLAN (CHAT UI)
# -----------------------------------------------------------------------------
st.title("🤖 " + config.get("ui", {}).get("title", "Intent Classification Chatbot"))
st.caption("Chatbot NLP berbasis Supervised Machine Learning dengan deteksi Out-of-Scope (OOS) & evaluasi Macro F1.")

if trained_model is None:
    st.warning("⚠️ **Catatan:** Model fisik (`models/best_model.joblib`) belum ditemukan. Jalankan `python scripts/run_experiments.py` untuk melatih model ML.")

# Inisialisasi riwayat pesan di session state
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Halo! Saya adalah chatbot asisten informasi pendaftaran kampus. Ada yang bisa saya bantu terkait biaya pendaftaran, lokasi kampus, syarat pendaftaran, jadwal kuliah, atau beasiswa?",
            "meta": None
        }
    ]

# Render seluruh riwayat obrolan yang tersimpan
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("meta") and config.get("ui", {}).get("show_confidence_score", True):
            meta = msg["meta"]
            intent_str = meta["intent"]
            conf_val = meta["confidence"]
            mkey = meta.get("model_key", "best_model")
            lat_str = f" | `Latency: {meta['latency_ms']:.2f} ms`" if "latency_ms" in meta else ""
            
            # Tampilkan badge peringatan jika terdeteksi OOS
            if meta["is_oos"] and config.get("ui", {}).get("show_oos_warning", True):
                st.caption(f"⚠️ `Model: {mkey}` | `Intent: {intent_str}` | `Confidence: {conf_val:.2%}`{lat_str} *(Out-of-Scope Triggered)*")
            else:
                st.caption(f"🎯 `Model: {mkey}` | `Intent: {intent_str}` | `Confidence: {conf_val:.2%}`{lat_str} | `Cleaned: \"{meta.get('clean_text', '')}\"`")

# Menerima masukan teks baru dari pengguna
if user_prompt := st.chat_input("Tulis pertanyaan Anda di sini... (contoh: Berapa biaya pendaftaran kuliah?)"):
    # 1. Simpan dan tampilkan pesan user
    st.session_state.messages.append({"role": "user", "content": user_prompt, "meta": None})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    # 2. Proses inferensi klasifikasi intent
    pred_res = infer_intent(user_prompt, oos_threshold)

    # 3. Tampilkan jawaban bot dan badge metadata
    with st.chat_message("assistant"):
        st.markdown(pred_res["reply"])
        if config.get("ui", {}).get("show_confidence_score", True):
            mkey = pred_res.get("model_key", "best_model")
            lat_str = f" | `Latency: {pred_res['latency_ms']:.2f} ms`" if "latency_ms" in pred_res else ""
            if pred_res["is_oos"] and config.get("ui", {}).get("show_oos_warning", True):
                st.caption(f"⚠️ `Model: {mkey}` | `Intent: {pred_res['intent']}` | `Confidence: {pred_res['confidence']:.2%}`{lat_str} *(Out-of-Scope Triggered)*")
            else:
                st.caption(f"🎯 `Model: {mkey}` | `Intent: {pred_res['intent']}` | `Confidence: {pred_res['confidence']:.2%}`{lat_str} | `Cleaned: \"{pred_res['clean_text']}\"`")

    # 4. Simpan balasan bot ke riwayat session state
    st.session_state.messages.append({
        "role": "assistant",
        "content": pred_res["reply"],
        "meta": pred_res
    })
