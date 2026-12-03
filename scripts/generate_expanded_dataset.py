import pandas as pd
import string
import re

# Dataset Blueprint
raw_dataset = [
    # -------------------------------------------------------------------------
    # 1. BIAYA PENDAFTARAN (16 data: 12 train, 2 val, 2 test)
    # -------------------------------------------------------------------------
    ("Berapa biaya pendaftaran untuk mahasiswa baru?", "biaya_pendaftaran", "train"),
    ("Biaya pendaftaran kuliah tahun ini berapa ya?", "biaya_pendaftaran", "train"),
    ("Rincian tarif registrasi dan biaya formulir masuk", "biaya_pendaftaran", "train"),
    ("Apakah ada biaya tambahan saat mendaftar?", "biaya_pendaftaran", "train"),
    ("Berapa tarif pendaftaran jalur mandiri?", "biaya_pendaftaran", "train"),
    ("Biaya registrasi awal kampus berapa?", "biaya_pendaftaran", "train"),
    ("Berapa uang yang harus dibayar saat beli formulir?", "biaya_pendaftaran", "train"),
    ("Spill biaya formulir pendaftaran mahasiswa baru dong", "biaya_pendaftaran", "train"),
    ("Berapa harga formulir masuk universitas ini?", "biaya_pendaftaran", "train"),
    ("Tarif pendaftaran kuliah untuk jenjang sarjana", "biaya_pendaftaran", "train"),
    ("Uang pendaftaran kuliah reguler berapa nominalnya?", "biaya_pendaftaran", "train"),
    ("Biaya admin pendaftaran jalur rapor berapa ya?", "biaya_pendaftaran", "train"),
    ("Berapa biaya daftar ulang mahasiswa baru?", "biaya_pendaftaran", "val"),
    ("Rincian uang pendaftaran masuk kampus", "biaya_pendaftaran", "val"),
    ("Tolong rincian biaya uang pendaftaran", "biaya_pendaftaran", "test"),
    ("Berapa nominal pembayaran formulir seleksi masuk?", "biaya_pendaftaran", "test"),

    # -------------------------------------------------------------------------
    # 2. LOKASI ALAMAT (16 data: 12 train, 2 val, 2 test)
    # -------------------------------------------------------------------------
    ("Dimana alamat kampus utama?", "lokasi_alamat", "train"),
    ("Lokasi kampusnya di daerah mana ya?", "lokasi_alamat", "train"),
    ("Bisa beritahu letak gedung rektorat?", "lokasi_alamat", "train"),
    ("Alamat lengkap universitas dan petunjuk arah", "lokasi_alamat", "train"),
    ("Kampus cabang ada di kota mana saja?", "lokasi_alamat", "train"),
    ("Gedung perkuliahan fakultas teknik sebelah mana?", "lokasi_alamat", "train"),
    ("Kasih tau gua lu kampusnya dimana", "lokasi_alamat", "train"),
    ("Bagaimana saya pergi ke kampus?", "lokasi_alamat", "train"),
    ("Rute dan akses transportasi umum menuju kampus", "lokasi_alamat", "train"),
    ("Alamat lokasi kampus pusat dimana sih?", "lokasi_alamat", "train"),
    ("Patokan jalan dan letak gedung admisi kampus", "lokasi_alamat", "train"),
    ("Spill dong letak lokasi kampusnya ada dimana", "lokasi_alamat", "train"),
    ("Dimanakah letak kampus pusat berada?", "lokasi_alamat", "val"),
    ("Cara menuju ke gedung kampus naik angkutan umum", "lokasi_alamat", "val"),
    ("Lokasi persis universitas ini dimana?", "lokasi_alamat", "test"),
    ("Petunjuk arah jalan menuju ke kampus utama", "lokasi_alamat", "test"),

    # -------------------------------------------------------------------------
    # 3. SYARAT MASUK / PENDAFTARAN (16 data: 12 train, 2 val, 2 test)
    # -------------------------------------------------------------------------
    ("Apa saja syarat dokumen untuk mendaftar?", "syarat_masuk", "train"),
    ("Persyaratan berkas apa yang harus disiapkan?", "syarat_masuk", "train"),
    ("Apakah butuh surat kelakuan baik dan ijazah legalisir?", "syarat_masuk", "train"),
    ("Dokumen apa yang wajib diunggah saat registrasi?", "syarat_masuk", "train"),
    ("Syarat nilai rapor untuk jalur prestasi apa saja?", "syarat_masuk", "train"),
    ("Persyaratan masuk program sarjana apa saja ya?", "syarat_masuk", "train"),
    ("Informasi pendaftaran dan alur seleksi mahasiswa baru", "syarat_masuk", "train"),
    ("Bagaimana cara dan prosedur mendaftar kuliah disini?", "syarat_masuk", "train"),
    ("Syarat berkas pendaftaran calon mahasiswa baru", "syarat_masuk", "train"),
    ("Info pendaftaran dan berkas administrasi masuk", "syarat_masuk", "train"),
    ("Panduan dan tahapan pendaftaran mahasiswa baru", "syarat_masuk", "train"),
    ("Syarat umur dan batas tahun kelulusan ijazah", "syarat_masuk", "train"),
    ("Dokumen wajib yang harus dilengkapi calon mahasiswa", "syarat_masuk", "val"),
    ("Tata cara dan persyaratan lengkap pendaftaran kuliah", "syarat_masuk", "val"),
    ("Ketentuan berkas persyaratan pendaftaran mahasiswa baru", "syarat_masuk", "test"),
    ("Alur pendaftaran dan kelengkapan dokumen calon mahasiswa", "syarat_masuk", "test"),

    # -------------------------------------------------------------------------
    # 4. JADWAL KULIAH / PENERIMAAN (16 data: 12 train, 2 val, 2 test)
    # -------------------------------------------------------------------------
    ("Kapan pendaftaran mahasiswa baru mulai dibuka?", "jadwal_kuliah", "train"),
    ("Jadwal batas akhir pendaftaran gelombang satu kapan?", "jadwal_kuliah", "train"),
    ("Kapan masa orientasi mahasiswa baru ospek dilaksanakan?", "jadwal_kuliah", "train"),
    ("Kalender akademik semester ganjil dimulai bulan apa?", "jadwal_kuliah", "train"),
    ("Tanggal berapa tes seleksi masuk diadakan?", "jadwal_kuliah", "train"),
    ("Kapan pengumuman kelulusan hasil ujian seleksi?", "jadwal_kuliah", "train"),
    ("Jadwal pengisian krs dan perkuliahan perdana kapan?", "jadwal_kuliah", "train"),
    ("Kapan batas terakhir daftar ulang mahasiswa baru?", "jadwal_kuliah", "train"),
    ("Jadwal pendaftaran gelombang kedua dibuka tanggal berapa?", "jadwal_kuliah", "train"),
    ("Timeline lengkap seleksi penerimaan mahasiswa baru", "jadwal_kuliah", "train"),
    ("Batas waktu pengumpulan berkas registrasi kapan ya?", "jadwal_kuliah", "train"),
    ("Kapan perkuliahan tatap muka semester baru dimulai?", "jadwal_kuliah", "train"),
    ("Batas waktu penutupan pendaftaran gelombang dua kapan?", "jadwal_kuliah", "val"),
    ("Kapan jadwal ujian masuk mahasiswa baru diselenggarakan?", "jadwal_kuliah", "val"),
    ("Jadwal resmi masuk kuliah semester baru kapan dimulai?", "jadwal_kuliah", "test"),
    ("Tanggal penting batas akhir pendaftaran dan registrasi", "jadwal_kuliah", "test"),

    # -------------------------------------------------------------------------
    # 5. BEASISWA (16 data: 12 train, 2 val, 2 test)
    # -------------------------------------------------------------------------
    ("Apakah ada program beasiswa untuk mahasiswa berprestasi?", "beasiswa", "train"),
    ("Bagaimana cara mendaftar beasiswa KIP Kuliah?", "beasiswa", "train"),
    ("Beri tahu saya tentang beasiswa dong", "beasiswa", "train"),
    ("Syarat pendaftaran beasiswa prestasi akademik apa saja?", "beasiswa", "train"),
    ("Apakah ada potongan ukt bagi siswa berprestasi?", "beasiswa", "train"),
    ("Info beasiswa jalur tahfidz dan olahraga ada tidak?", "beasiswa", "train"),
    ("Bantuan biaya kuliah untuk mahasiswa kurang mampu", "beasiswa", "train"),
    ("Bagaimana cara mendapatkan beasiswa penuh sampai lulus?", "beasiswa", "train"),
    ("Syarat IPK minimal untuk perpanjangan beasiswa berapa?", "beasiswa", "train"),
    ("Spill info beasiswa kemitraan industri dan alumni", "beasiswa", "train"),
    ("Apakah ada beasiswa anak guru atau keluarga tidak mampu?", "beasiswa", "train"),
    ("Bisa minta rincian syarat pengajuan beasiswa kampus?", "beasiswa", "train"),
    ("Apakah tersedia beasiswa penuh dari mitra yayasan?", "beasiswa", "val"),
    ("Syarat dan cara mengajukan beasiswa pemotongan uang kuliah", "beasiswa", "val"),
    ("Info lengkap skema beasiswa bagi calon mahasiswa baru", "beasiswa", "test"),
    ("Bagaimana prosedur pengajuan beasiswa kuliah gratis?", "beasiswa", "test"),

    # -------------------------------------------------------------------------
    # 6. PROGRAM STUDI / JURUSAN (16 data: 12 train, 2 val, 2 test)
    # -------------------------------------------------------------------------
    ("Jurusan apa saja yang tersedia di universitas ini?", "program_studi", "train"),
    ("Daftar program studi fakultas teknik apa saja ya?", "program_studi", "train"),
    ("Apakah ada jurusan teknik informatika dan sistem informasi?", "program_studi", "train"),
    ("Pilihan program studi fakultas komunikasi dan bisnis", "program_studi", "train"),
    ("Jurusan apa yang memiliki akreditasi Unggul?", "program_studi", "train"),
    ("Apakah ada kelas internasional untuk jurusan bisnis?", "program_studi", "train"),
    ("Daftar prodi sarjana S1 dan vokasi D3 yang ada apa saja?", "program_studi", "train"),
    ("Pilihan jurusan teknik komputer dan data science", "program_studi", "train"),
    ("Apakah ada program studi desain komunikasi visual dkv?", "program_studi", "train"),
    ("Jurusan apa yang paling favorit dan banyak peminatnya?", "program_studi", "train"),
    ("Apakah kampus ini membuka program magister pascasarjana?", "program_studi", "train"),
    ("Daftar fakultas dan prodi yang terakreditasi internasional", "program_studi", "train"),
    ("List fakultas dan program studi di kampus ini", "program_studi", "val"),
    ("Pilihan jurusan jenjang sarjana dan diploma apa saja?", "program_studi", "val"),
    ("Daftar prodi sarjana yang ada apa saja di universitas ini?", "program_studi", "test"),
    ("Apa saja program studi terakreditasi unggul di kampus ini?", "program_studi", "test"),

    # -------------------------------------------------------------------------
    # 7. KONTAK LAYANAN / HELPDESK (16 data: 12 train, 2 val, 2 test)
    # -------------------------------------------------------------------------
    ("Nomor whatsapp customer service kampus berapa?", "kontak_layanan", "train"),
    ("Bisa minta kontak admin pendaftaran kampus?", "kontak_layanan", "train"),
    ("Beri tahu saya nomor telepon kampus", "kontak_layanan", "train"),
    ("Email resmi dan call center helpdesk universitas", "kontak_layanan", "train"),
    ("Hubungi bagian admisi lewat kontak mana ya?", "kontak_layanan", "train"),
    ("Nomor telepon sekretariat dan rektorat kampus berapa?", "kontak_layanan", "train"),
    ("Dimana saya bisa menghubungi admin layanan mahasiswa?", "kontak_layanan", "train"),
    ("Bisa minta nomor wa humas dan pusat admisi?", "kontak_layanan", "train"),
    ("Jam operasional layanan call center helpdesk kapan saja?", "kontak_layanan", "train"),
    ("Kontak person panitia penerimaan mahasiswa baru", "kontak_layanan", "train"),
    ("Ada kontak telepon yang bisa dihubungi sekarang?", "kontak_layanan", "train"),
    ("Nomor telepon cs pendaftaran mahasiswa baru berapa ya?", "kontak_layanan", "train"),
    ("Berapa kontak telepon pusat informasi pendaftaran?", "kontak_layanan", "val"),
    ("Alamat email resmi untuk konsultasi pendaftaran kuliah", "kontak_layanan", "val"),
    ("Nomor hotline dan whatsapp resmi admisi kampus", "kontak_layanan", "test"),
    ("Dimana nomor kontak helpdesk bagian admisi mahasiswa baru?", "kontak_layanan", "test"),

    # -------------------------------------------------------------------------
    # 8. PROFIL KAMPUS / IDENTITAS (16 data: 12 train, 2 val, 2 test)
    # -------------------------------------------------------------------------
    ("Kamu kampus apa?", "profil_kampus", "train"),
    ("Kamu universitas apa?", "profil_kampus", "train"),
    ("Ini kampus apa ya namanya?", "profil_kampus", "train"),
    ("Bisa ceritakan tentang kampus ini?", "profil_kampus", "train"),
    ("Profil singkat universitas ini bagaimana?", "profil_kampus", "train"),
    ("Apakah kampus ini perguruan tinggi negeri atau swasta?", "profil_kampus", "train"),
    ("Universitas ini berfokus di bidang apa saja?", "profil_kampus", "train"),
    ("Akreditasi institusi kampus ini apa ya?", "profil_kampus", "train"),
    ("Sejarah singkat berdirinya universitas ini", "profil_kampus", "train"),
    ("Kenalan dong ini sebenarnya kampus apa?", "profil_kampus", "train"),
    ("Nama resmi perguruan tinggi ini apa?", "profil_kampus", "train"),
    ("Informasi umum mengenai profil perguruan tinggi ini", "profil_kampus", "train"),
    ("Kampus ini sudah terakreditasi apa secara nasional?", "profil_kampus", "val"),
    ("Boleh tahu reputasi dan profil umum universitas ini?", "profil_kampus", "val"),
    ("Apa nama universitas ini dan status akreditasinya?", "profil_kampus", "test"),
    ("Penjelasan mengenai profil dan latar belakang kampus ini", "profil_kampus", "test"),

    # -------------------------------------------------------------------------
    # 9. OUT OF SCOPE (16 data: all oos-test)
    # -------------------------------------------------------------------------
    ("Siapa presiden Indonesia saat ini?", "OOS_DIFFERENT_DOMAIN", "oos-test"),
    ("Bagaimana resep membuat nasi goreng spesial enak?", "OOS_DIFFERENT_DOMAIN", "oos-test"),
    ("Berapa harga tiket pesawat ke Tokyo Jepang hari ini?", "OOS_DIFFERENT_DOMAIN", "oos-test"),
    ("Siapa yang menang pertandingan sepakbola Liga Champions semalam?", "OOS_DIFFERENT_DOMAIN", "oos-test"),
    ("Cuaca di Jakarta hari ini hujan atau cerah ya?", "OOS_DIFFERENT_DOMAIN", "oos-test"),
    ("Berapa harga bitcoin saat ini dalam rupiah?", "OOS_DIFFERENT_DOMAIN", "oos-test"),
    ("Rekomendasi film bioskop yang sedang tayang minggu ini", "OOS_DIFFERENT_DOMAIN", "oos-test"),
    ("Cara memperbaiki laptop layar hitam tidak mau menyala", "OOS_DIFFERENT_DOMAIN", "oos-test"),
    ("Rekomendasi hotel murah dekat pantai Kuta Bali", "OOS_DIFFERENT_DOMAIN", "oos-test"),
    ("Cara merawat kucing persia agar bulunya tetap lebat", "OOS_DIFFERENT_DOMAIN", "oos-test"),
    ("Rumus fisika untuk menghitung hukum gravitasi newton", "OOS_DIFFERENT_DOMAIN", "oos-test"),
    ("Siapa pemenang penghargaan Ballon d'Or tahun ini?", "OOS_DIFFERENT_DOMAIN", "oos-test"),
    ("Cara memasak rendang daging sapi empuk khas Padang", "OOS_DIFFERENT_DOMAIN", "oos-test"),
    ("Berapa kurs dollar Amerika terhadap rupiah hari ini?", "OOS_DIFFERENT_DOMAIN", "oos-test"),
    ("Tips menurunkan berat badan secara sehat dan alami", "OOS_DIFFERENT_DOMAIN", "oos-test"),
    ("Bagaimana cara mengatasi insomnia dan susah tidur malam?", "OOS_DIFFERENT_DOMAIN", "oos-test"),
]

records = []
for idx, (utt, intent, split) in enumerate(raw_dataset, start=1):
    # Buat normalized utterance: lowercase, hapus tanda baca
    norm = utt.lower()
    norm = norm.translate(str.maketrans(string.punctuation, ' ' * len(string.punctuation)))
    norm = re.sub(r'\s+', ' ', norm).strip()
    
    domain = "OUT_OF_SCOPE" if intent == "OOS_DIFFERENT_DOMAIN" else "PENDIDIKAN"
    notes = "Out of domain test" if intent == "OOS_DIFFERENT_DOMAIN" else ""
    
    records.append({
        "id": f"UTT-{idx:03d}",
        "utterance": utt,
        "normalized_utterance": norm,
        "intent": intent,
        "domain": domain,
        "source": "synthetic",
        "split": split,
        "boundary_case_notes": notes
    })

df = pd.DataFrame(records)
output_path = "data/raw/dataset.csv"
df.to_csv(output_path, index=False)
print(f"Berhasil membuat dataset baru: {output_path}")
print(f"Total baris: {len(df)}")
print("\nDistribusi Split:")
print(df['split'].value_counts())
print("\nDistribusi Intent:")
print(df['intent'].value_counts())

