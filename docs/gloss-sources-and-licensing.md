# Perbandingan Sumber Gloss dan Lisensi (Fase 1)

Dokumen ini membandingkan opsi sumber *gloss* (definisi makna) dan relasi leksikal bahasa Indonesia untuk inventaris makna **BERTual**, agar keputusan di Milestone M1 aman secara ilmiah maupun hukum/lisensi.

## 1. Perbandingan Sumber Gloss

| Sumber | Cakupan Bahasa Indonesia | Kualitas & Granularitas | Status Lisensi / Kebijakan Penggunaan | Risiko Redistribusi Dataset | Rekomendasi |
|---|---|---|---|---|---|
| **KBBI Daring (Badan Bahasa / Kemendikbud)** | Sangat luas, rujukan standar bahasa Indonesia baku | Sangat tinggi, tetapi sering terlalu halus (*fine-grained*) untuk WSD | Hak cipta milik Badan Pengembangan dan Pembinaan Bahasa; **tidak** memperbolehkan *scraping* massal atau redistribusi teks definisi mentah tanpa izin | **Tinggi** jika menyalin definisi mentah | Gunakan **hanya sebagai rujukan verifikasi makna**; jangan salin mentah teks KBBI ke dataset publik |
| **WordNet Bahasa / IndoWordNet (NTU)** | Sedang–luas untuk lema umum, tidak semua kata punya gloss bahasa Indonesia | Sedang; beberapa synset masih memakai gloss bahasa Inggris atau terjemahan mesin | Lisensi terbuka (MIT / Princeton WordNet-style license) | **Rendah** (aman dengan atribusi) | Sangat cocok untuk **sumber sinonim/kandidat (B1)** dan pemetaan synset awal |
| **Wiktionary Bahasa Indonesia** | Luas untuk kata umum, format antar entri tidak selalu seragam | Baik, perlu pembersihan manual | **CC BY-SA 4.0** (bebas pakai & redistribusi dengan atribusi dan lisensi serupa) | **Rendah** (selama dataset memakai CC BY-SA & mencantumkan atribusi) | Baik sebagai referensi pelengkap dan kandidat sinonim terbuka |
| **Kateglo** | Sedang–luas | Cukup baik, namun berbasis data lama dan pemeliharaan tidak aktif | Lisensi data campuran (sebagian merujuk KBBI lama) | **Sedang–Tinggi** (ambiguitas asal definisi) | Hindari sebagai sumber utama gloss; cukup referensi sekunder |
| **Definisi Ringkas Orisinal (Ditulis Tim Peneliti)** | 100% sesuai 30–50 kata target | Terkontrol: **2–4 makna kasar (*coarse-grained*)** per kata, konsisten dengan UPOS | Karya orisinal peneliti (bisa dirilis di bawah **CC BY 4.0** atau **CC BY-SA 4.0**) | **Sangat Rendah** | **Direkomendasikan sebagai gloss utama** pada model bi-encoder WSD |

## 2. Rekomendasi Strategi Hibrida untuk BERTual

Agar inventaris makna memiliki **agreement anotator tinggi** dan **bebas masalah hak cipta** saat dataset dipublikasikan:

1. **Gloss utama (untuk WSD bi-encoder & pedoman anotasi):** tulis **definisi ringkas orisinal** (1 kalimat, 8–20 kata) untuk setiap makna pada 30–50 kata target, dengan granularitas kasar (2–4 makna per kata) dan label kelas kata **UPOS** (`NOUN`, `VERB`, `ADJ`, `ADV`, `AUX`, dll.).
2. **Validasi linguistik:** periksa kesesuaian batasan makna terhadap KBBI Daring secara manual tanpa menyalin redaksi definisinya.
3. **Sumber kandidat kamus (Baseline B1 & Candidate Generator):** gunakan gabungan **WordNet Bahasa (MIT)** + daftar sinonim kurasi terbuka (disimpan di `research/dataset/lexicon_seed.json`) dengan dokumentasi sumber yang jelas.
4. **Sumber kalimat dataset:** gunakan korpus/teks terbuka berlisensi jelas (mis. Wikipedia Bahasa Indonesia CC BY-SA 4.0, korpus berita terbuka dengan atribusi, atau kalimat kurasi orisinal) dan catat kolom `source` serta `license` pada setiap baris JSONL.

## 3. Daftar Periksa Keputusan (Milestone M1)

- [ ] Pembimbing menyetujui pendekatan *gloss* ringkas orisinal + validasi linguistik KBBI.
- [ ] Lisensi rilis dataset BERTual ditetapkan (disarankan `CC BY-SA 4.0` jika memakai kalimat Wikipedia ID).
- [ ] Daftar 30 kata target awal di `research/dataset/target_words_v0.1.json` disetujui dan dikunci.
