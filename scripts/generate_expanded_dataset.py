"""
================================================================================
SKRIP: scripts/generate_expanded_dataset.py
DESKRIPSI: Generator Dataset Skala Besar (10.000+ Baris) Domain-Agnostic Intent NLP
================================================================================

Menghasilkan dataset percakapan Bahasa Indonesia berukuran besar (~10.800 baris unik)
untuk melatih dan menguji ketahanan model Classical ML (MNB, LogReg, Linear SVM)
maupun Transformer (IndoBERT-Lite) tanpa kebocoran data (Zero Data Leakage).
"""

import os
import random
import re
import string
import pandas as pd

SEED = 42
TARGET_PER_INTENT = 1200  # 8 intent * 1200 = 9.600 in-scope + 1.200 oos-test = 10.800 baris

PREFIXES = [
    "",
    "Permisi admin, ",
    "Halo kak, ",
    "Selamat pagi, ",
    "Selamat siang, ",
    "Mau tanya dong, ",
    "Izin bertanya, ",
    "Min, ",
    "Kak, ",
    "Tolong infoin ",
    "Bisa dibantu info ",
    "Mohon penjelasannya terkait ",
    "Saya mau menanyakan ",
    "Kira-kira ",
    "Maaf mengganggu, ",
    "Ada yang tahu ",
    "Boleh tanya soal ",
    "Info dong min ",
    "Spill dong ",
    "Mau nanya nih, ",
]

SUFFIXES = [
    "",
    "?",
    " ya?",
    " dong",
    " nih?",
    " kak?",
    " min?",
    " ya min?",
    " buat mahasiswa baru?",
    " untuk pendaftar baru?",
    " tahun ini?",
    " tahun ajaran baru?",
    " secara detail?",
    " secara lengkap?",
    " kira-kira bagaimana?",
    " tolong infonya ya",
    " mohon pencerahannya",
    " makasih",
]

INTENT_BLUEPRINTS = {
    "biaya_pendaftaran": {
        "verbs": ["berapa", "cek", "minta rincian", "tanya nominal", "berapa kisaran", "apakah mahal"],
        "nouns": [
            "biaya pendaftaran",
            "tarif registrasi",
            "uang formulir",
            "harga formulir masuk",
            "biaya administrasi pendaftaran",
            "nominal daftar ulang",
            "biaya seleksi masuk",
            "uang pendaftaran awal",
            "tarif pembelian pin pendaftaran",
            "biaya registrasi mahasiswa baru",
        ],
        "contexts": [
            "jalur reguler",
            "jalur mandiri",
            "jalur prestasi rapor",
            "program sarjana S1",
            "program vokasi D3",
            "kelas internasional",
            "kelas karyawan",
            "gelombang pertama",
            "gelombang kedua",
            "program pascasarjana",
            "jalur UTBK",
            "calon mahasiswa baru",
        ],
    },
    "lokasi_alamat": {
        "verbs": ["dimana letak", "minta alamat lengkap", "bagaimana rute ke", "sebelah mana posisi", "cek lokasi", "arah jalan menuju"],
        "nouns": [
            "kampus utama",
            "gedung rektorat",
            "kantor admisi dan pendaftaran",
            "gedung perkuliahan pusat",
            "area kampus terpadu",
            "kampus cabang",
            "lokasi universitas",
            "gedung fakultas teknik",
            "pusat layanan mahasiswa",
            "gerbang utama kampus",
        ],
        "contexts": [
            "dari stasiun terdekat",
            "naik transportasi umum",
            "naik kereta atau bus",
            "di kota Bandung",
            "patokan jalannya",
            "akses kendaraan pribadi",
            "yang ada di google maps",
            "untuk menyerahkan berkas",
            "saat daftar ulang nanti",
            "beserta kode posnya",
            "untuk ujian offline",
            "gedung A dan B",
        ],
    },
    "syarat_masuk": {
        "verbs": ["apa saja", "sebutkan", "cek kelengkapan", "bagaimana ketentuan", "wajib tidak membawa", "tolong rincikan"],
        "nouns": [
            "syarat pendaftaran",
            "persyaratan dokumen masuk",
            "berkas administrasi registrasi",
            "dokumen wajib upload",
            "ketentuan ijazah dan SKL",
            "syarat nilai rapor",
            "persyaratan pas foto dan KTP",
            "kelengkapan berkas daftar ulang",
            "prosedur dan alur pendaftaran",
            "syarat batas usia dan tahun lulus",
        ],
        "contexts": [
            "jalur prestasi akademik",
            "jalur tes tulis",
            "jalur reguler S1",
            "pendaftar lulusan SMK",
            "pendaftar lulusan SMA sederajat",
            "mahasiswa pindahan atau transfer",
            "program kelas karyawan",
            "saat registrasi online",
            "yang harus dilegalisir",
            "beserta surat keterangan sehat",
            "untuk gelombang awal",
            "sebelum verifikasi berkas",
        ],
    },
    "jadwal_kuliah": {
        "verbs": ["kapan dimulai", "tanggal berapa", "cek jadwal", "kapan batas akhir", "bulan apa dibuka", "info timeline"],
        "nouns": [
            "pendaftaran mahasiswa baru",
            "penutupan gelombang satu",
            "pendaftaran gelombang dua",
            "tes seleksi ujian masuk",
            "pengumuman hasil kelulusan",
            "masa orientasi ospek mahasiswa",
            "perkuliahan perdana semester ganjil",
            "pengisian KRS awal semester",
            "batas akhir daftar ulang",
            "kalender akademik tahun ini",
        ],
        "contexts": [
            "untuk semester baru",
            "jalur mandiri dan reguler",
            "program sarjana dan diploma",
            "bulan September nanti",
            "bulan Agustus mendatang",
            "tahap verifikasi dokumen",
            "secara tatap muka",
            "untuk angkatan terbaru",
            "periode ganjil",
            "sesuai kalender resmi",
            "gelombang terakhir",
            "setelah dinyatakan diterima",
        ],
    },
    "beasiswa": {
        "verbs": ["apakah tersedia", "bagaimana cara daftar", "apa syarat", "cek kuota", "info lengkap", "berapa potongan"],
        "nouns": [
            "program beasiswa KIP Kuliah",
            "beasiswa prestasi akademik",
            "beasiswa unggulan penuh",
            "potongan biaya UKT",
            "beasiswa jalur tahfidz",
            "beasiswa prestasi olahraga dan seni",
            "bantuan pendidikan kurang mampu",
            "beasiswa kemitraan industri",
            "beasiswa anak guru dan alumni",
            "skema keringanan biaya kuliah",
        ],
        "contexts": [
            "sampai lulus kuliah",
            "untuk mahasiswa baru",
            "syarat minimal IPK-nya",
            "jalur nilai rapor semester 1-5",
            "potongan 50 sampai 100 persen",
            "bebas uang gedung dan SPP",
            "dengan surat keterangan tidak mampu",
            "untuk peraih juara olimpiade",
            "periode pendaftaran awal",
            "setelah diterima kuliah",
            "di semester pertama",
            "beserta uang saku bulanan",
        ],
    },
    "program_studi": {
        "verbs": ["apa saja daftar", "sebutkan pilihan", "apakah ada", "cek akreditasi", "tersedia jenjang apa untuk", "bagaimana prospek"],
        "nouns": [
            "program studi unggulan",
            "pilihan jurusan kuliah",
            "jurusan informatika dan sains data",
            "prodi sistem informasi",
            "jurusan teknik elektro dan telekomunikasi",
            "prodi desain komunikasi visual DKV",
            "jurusan manajemen bisnis digital",
            "program vokasi D3 dan D4",
            "program sarjana S1",
            "fakultas teknologi dan bisnis",
        ],
        "contexts": [
            "yang sudah akreditasi unggul",
            "untuk lulusan IPA maupun IPS",
            "yang paling banyak peminatnya",
            "dengan kurikulum berbasis industri",
            "beserta gelar lulusannya",
            "untuk kelas reguler pagi",
            "yang ada peminatan AI",
            "di fakultas informatika",
            "beserta daya tampungnya",
            "untuk penerimaan tahun ini",
            "yang tersedia di kampus utama",
            "program studi teknik dan manajemen",
        ],
    },
    "kontak_layanan": {
        "verbs": ["berapa nomor", "minta alamat", "bagaimana menghubungi", "apa kontak resmi", "jam berapa buka", "cek layanan"],
        "nouns": [
            "WhatsApp resmi admisi",
            "call center penerimaan mahasiswa",
            "email helpdesk pendaftaran",
            "nomor telepon layanan kampus",
            "customer service PMB",
            "admin pendaftaran mahasiswa baru",
            "layanan pengaduan dan konsultasi",
            "kontak bagian keuangan dan admisi",
            "akun resmi layanan informasi",
            "pusat bantuan calon mahasiswa",
        ],
        "contexts": [
            "yang aktif dan fast response",
            "pada hari Senin sampai Jumat",
            "di jam kerja 08.00 sampai 16.00",
            "untuk kendala login akun",
            "saat mengalami error pembayaran",
            "jika ingin konsultasi jurusan",
            "untuk konfirmasi bukti transfer",
            "di luar jam operasional",
            "bagian sekretariat admisi",
            "yang bisa dihubungi lewat WA",
            "untuk verifikasi berkas manual",
            "secara online maupun telepon",
        ],
    },
    "profil_kampus": {
        "verbs": ["ceritakan tentang", "apa status", "seperti apa", "jelaskan profil", "apa keunggulan", "bagaimana reputasi"],
        "nouns": [
            "profil lengkap universitas ini",
            "identitas dan sejarah kampus",
            "status akreditasi BAN-PT kampus",
            "visi misi perguruan tinggi",
            "fasilitas dan laboratorium kampus",
            "keunggulan kurikulum industri",
            "peringkat dan prestasi universitas",
            "jenjang pendidikan D3 S1 dan S2",
            "lingkungan akademik dan kemahasiswaan",
            "kerja sama industri dan alumni kampus",
        ],
        "contexts": [
            "di bidang teknologi dan sains data",
            "sebagai kampus swasta unggulan",
            "secara nasional maupun internasional",
            "untuk menunjang karier lulusan",
            "dengan akreditasi institusi Unggul",
            "di era transformasi digital",
            "beserta unit kegiatan mahasiswa",
            "dan fasilitas asrama atau perpustakaan",
            "untuk calon mahasiswa baru",
            "menurut penilaian kementerian",
            "dalam riset dan inovasi teknologi",
            "dibanding perguruan tinggi lain",
        ],
    },
}

OOS_TOPICS = {
    "verbs": ["bagaimana cara", "siapa nama", "berapa harga", "ceritakan soal", "prediksi", "apa resep", "dimana beli", "kapan jadwal"],
    "subjects": [
        "masak nasi goreng spesial kampung",
        "perkiraan cuaca hujan hari ini di Jakarta",
        "klasemen liga inggris dan skor bola semalam",
        "harga bitcoin dan saham teknologi hari ini",
        "presiden dan menteri kabinet indonesia saat ini",
        "ganti oli mesin motor matic yang bagus",
        "film bioskop action terbaru minggu ini",
        "cara mengatasi sakit kepala dan demam tinggi",
        "tiket pesawat murah liburan ke Bali",
        "resep rendang daging sapi empuk padang",
        "aturan offside dalam permainan sepak bola",
        "spesifikasi iphone terbaru dan kamera hp",
        "sejarah perang dunia kedua di Eropa",
        "cara membuat kue bolu kukus tanpa oven",
        "kurs nilai tukar dollar amerika ke rupiah",
        "tutorial install windows 11 di laptop baru",
        "cara merawat tanaman hias monstera di rumah",
        "jadwal pertandingan timnas basket dan badminton",
        "lirik lagu pop indonesia yang lagi viral",
        "siapa gibran dan tokoh politik indonesia",
    ],
    "tails": [
        "yang enak",
        "secara lengkap",
        "hari ini",
        "menurut berita terbaru",
        "untuk pemula",
        "di tahun ini",
        "yang paling direkomendasikan",
        "secara cepat dan mudah",
        "menurut para ahli",
        "di sekitar sini",
    ],
}


def normalize_text(text: str) -> str:
    t = text.lower().strip()
    t = t.translate(str.maketrans("", "", string.punctuation))
    t = re.sub(r"\s+", " ", t).strip()
    return t


def generate_dataset(output_path: str = "data/raw/dataset.csv") -> None:
    rng = random.Random(SEED)
    seen_norm = set()
    rows = []
    idx_counter = 1

    # 1. Generate In-Scope Intent Rows
    for intent, bp in INTENT_BLUEPRINTS.items():
        candidates = []
        for verb in bp["verbs"]:
            for noun in bp["nouns"]:
                for ctx in bp["contexts"]:
                    for pref in PREFIXES:
                        for suff in SUFFIXES:
                            text = f"{pref}{verb} {noun} {ctx}{suff}".strip()
                            # Rapikan spasi ganda
                            text = re.sub(r"\s+", " ", text)
                            candidates.append(text)

        rng.shuffle(candidates)
        selected = []
        for cand in candidates:
            norm = normalize_text(cand)
            if norm and norm not in seen_norm:
                seen_norm.add(norm)
                selected.append((cand, norm))
                if len(selected) >= TARGET_PER_INTENT:
                    break

        if len(selected) < TARGET_PER_INTENT:
            raise RuntimeError(f"Intent '{intent}' hanya menghasilkan {len(selected)} baris unik (< {TARGET_PER_INTENT}).")

        # Split 80% train (960), 10% val (120), 10% test (120)
        n_train = int(0.8 * len(selected))
        n_val = int(0.1 * len(selected))
        for i, (utt, norm) in enumerate(selected):
            if i < n_train:
                split = "train"
            elif i < n_train + n_val:
                split = "val"
            else:
                split = "test"
            rows.append({
                "id": f"DS_{idx_counter:05d}",
                "utterance": utt,
                "normalized_utterance": norm,
                "intent": intent,
                "domain": "layanan_kampus",
                "source": "synthetic_template_v2",
                "split": split,
                "boundary_case_notes": "",
            })
            idx_counter += 1

    # 2. Generate Out-of-Scope (oos-test) Rows
    oos_candidates = []
    for verb in OOS_TOPICS["verbs"]:
        for subj in OOS_TOPICS["subjects"]:
            for tail in OOS_TOPICS["tails"]:
                for pref in PREFIXES[:8]:
                    for suff in SUFFIXES[:6]:
                        text = f"{pref}{verb} {subj} {tail}{suff}".strip()
                        text = re.sub(r"\s+", " ", text)
                        oos_candidates.append(text)

    rng.shuffle(oos_candidates)
    oos_selected = []
    for cand in oos_candidates:
        norm = normalize_text(cand)
        if norm and norm not in seen_norm:
            seen_norm.add(norm)
            oos_selected.append((cand, norm))
            if len(oos_selected) >= TARGET_PER_INTENT:
                break

    for utt, norm in oos_selected:
        rows.append({
            "id": f"DS_{idx_counter:05d}",
            "utterance": utt,
            "normalized_utterance": norm,
            "intent": "OOS_REJECTED",
            "domain": "out_of_domain",
            "source": "synthetic_oos_v2",
            "split": "oos-test",
            "boundary_case_notes": "Out of domain test",
        })
        idx_counter += 1

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False, encoding="utf-8")
    print(f"[SUCCESS] Generated {len(df)} unique rows into {output_path}")
    print(df["split"].value_counts().to_string())


if __name__ == "__main__":
    generate_dataset()
