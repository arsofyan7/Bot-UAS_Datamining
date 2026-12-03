# 🖥️ 01. Arsitektur Runtime Web UI Chatbot (Streamlit)

Dokumen ini menjelaskan alur kerja aplikasi antarmuka pengguna di [app/main.py](file:///d:/Kuliah/1_Data%20Mining/Chatbot%20UAS/Bot-UAS_Datamining/app/main.py).

---

## 1. Siklus Hidup Eksekusi (*Execution Lifecycle*)

Aplikasi Streamlit berjalan secara reaktif. Setiap kali ada interaksi pengguna (mengirim pesan chat, menggeser slider, atau menekan tombol), Streamlit mengeksekusi skrip dari atas ke bawah.

```text
[ Browser Client Membuka http://localhost:8501 ]
                       │
                       ▼
    ┌──────────────────────────────────────┐
    │ 1. get_config_and_preprocessor() &   │
    │    load_intent_responses()           │
    │    - Load config.yaml & JSON KB      │
    │    - Load model terpilih via         │
    │      @st.cache_resource              │
    └──────────────────┬───────────────────┘
                       │
                       ▼
    ┌──────────────────────────────────────┐
    │ 2. Inisialisasi Session State        │
    │    - st.session_state.messages       │
    │    - Mempertahankan riwayat obrolan  │
    └──────────────────┬───────────────────┘
                       │
                       ▼
    ┌──────────────────────────────────────┐
    │ 3. Render Sidebar Controls           │
    │    - Dropdown Pemilih 8 Model (Stg 1)│
    │    - Slider OOS Threshold            │
    │    - Radio Mode Stage 2 NLG:         │
    │      * Qwen2.5-0.5B-Instruct         │
    │      * JSON Terstruktur (Tanpa LLM)  │
    │    - Tombol Reset Chat               │
    └──────────────────┬───────────────────┘
                       │
                       ▼
    ┌──────────────────────────────────────┐
    │ 4. Render Riwayat Pesan Chat         │
    │    - Menampilkan bubble User/Bot     │
    │    - Badge Router ms & NLG ms        │
    └──────────────────┬───────────────────┘
                       │
                       ▼
    ┌──────────────────────────────────────┐
    │ 5. Event: Input Baru Pengguna        │
    │    - Stage 1: Multi-Intent Splitter, │
    │      Registration-Opener Router,     │
    │      & OOS Gate (< 50 ms)            │
    │    - Jika OOS: Tolak (LLM dilewati)  │
    │    - Jika In-Scope: Ambil Fakta JSON │
    │      -> Stage 2 (Qwen2.5-0.5B / JSON)│
    └──────────────────────────────────────┘
```

---

## 2. Optimasi Kinerja: `@st.cache_resource`

Pemuatan model Machine Learning (`load_selected_model`), kamus pra-pemrosesan, maupun bobot `Qwen/Qwen2.5-0.5B-Instruct` (`load_qwen_responder`) membutuhkan waktu komputasi. Dengan decorator `@st.cache_resource`, seluruh model hanya dimuat satu kali ke memori saat aplikasi menyala sehingga interaksi chat berikutnya tetap responsif.
