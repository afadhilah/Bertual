# Analisis Kesalahan (Error Analysis) BERTual — Fase 9

Dokumen ini merangkum 5 kategori kesalahan utama yang ditemukan secara empiris selama eksperimen Fase 1–8 sebagai bahan pembahasan kritis Bab IV & Bab V skripsi.

---

## 1. Bias Frekuensi POS Tagger (Stanza UPOS)
- **Bukti empiris:** pada [stanza_pos_check.json](../research/experiments/results/stanza_pos_check.json), Stanza benar 4/4 untuk *bisa/mampu/dapat* (`AUX`), tetapi salah 2/2 pada *bisa* (`NOUN`, racun) — menandai keduanya sebagai `AUX`.
- **Akar masalah:** di korpus latih UD Indonesian GSD, frekuensi *bisa* sebagai `AUX` sangat dominan dibanding `NOUN`.
- **Implikasi:** *hard filter* POS berbasis Stanza mentah berisiko membuang kandidat benar (`racun`, `NOUN`) jika dijalankan sebelum WSD. Solusinya adalah mengutamakan UPOS yang diturunkan dari makna hasil WSD IndoBERT pada Jalur B.

## 2. Polusi Kandidat Non-Sinonim dari MLM
- **Bukti empiris:** pada [baselines_b1_b3_silver.json](../research/experiments/results/baselines_b1_b3_silver.json), **B3 (Jalur A, LS murni tanpa WSD)** hanya mencapai `P@1 = 18,11%` (jauh di bawah B1 `49,79%` dan P `66,67%`).
- **Contoh nyata:** pada *"Saya **[MASK]** menyelesaikan pekerjaan ini"*, top-3 MLM adalah `akan`, `harus`, `ingin` (cocok secara sintaksis, tetapi mengubah makna). Pada *"Ular kobra itu memiliki **[MASK]** yang mematikan"*, top-5 MLM adalah `kemampuan`, `ular`, `kekuatan`, `sihir`, `penyakit`.
- **Implikasi:** MLM tidak boleh diperlakukan sebagai penghasil sinonim tanpa kendali makna. Saat dikendalikan oleh `S_wsd` pada Jalur B (`P`), MLM justru memberikan kontribusi positif pada *recall* (`oot` naik dari `0,6941` → `0,7541`).

## 3. Batas Makna Polisemi & Domain Shift Kata Tak Terlihat (*Unseen Words*)
- **Bukti empiris:**
  - Probing RQ1 ([rq1_probing_full.json](../research/experiments/results/rq1_probing_full.json)): polisemi memiliki *inter-sense cosine* lebih tinggi (`0,4102` vs `0,3633`) dan margin lebih sempit (`+0,1877` vs `+0,2394`) dibanding homonim.
  - WSD *unseen words* ([wsd_phase5_report.json](../research/experiments/results/wsd_phase5_report.json)): `Gloss Bi-Encoder` turun dari `96,54%` (seen) ke `80,63%` (unseen), sedangkan `Zero-Shot Gloss` langsung di ruang IndoBERT mencapai `92,53%` — menunjukkan *projection head* cenderung mengalami sedikit *overfitting* terhadap 24 kata latih saat diuji pada 6 kata baru.

## 4. Keterbatasan Morfologi (*Re-inflection*) Bahasa Indonesia
- **Bukti empiris:**
  - Pada evaluasi agregat ([path_b_and_ablation.json](../research/experiments/results/path_b_and_ablation.json)), ablation `P - Morph` identik dengan `P` (`P@1 = 66,67%`) karena 29 dari 30 kata target di `senses.jsonl` berbentuk lemma dasar (hanya `membaca` yang berimbuhan).
  - Pada uji demo kata umum (*memiliki*), transfer otomatis sufiks `-i` sempat menghasilkan bentuk tidak gramatikal (*mengambili*, *membawai*) karena sufiks `-i` bersifat terbatas secara leksikal di bahasa Indonesia. Aturan `-i` otomatis kemudian dinonaktifkan dan dicatat sebagai keterbatasan pendekatan berbasis aturan.

## 5. Substitusi Frasa Multikata (*Multiword Expressions / MWE*)
- **Contoh nyata:** *memiliki bisa* → *berbisa*, *memberi tahu* → *memberitahu / mengabarkan*, *tertutup rapat* → *kedap*.
- **Penanganan:** metrik utama LS07 tetap dibatasi pada kata tunggal sesuai standar evaluasi, sementara ekstensi MWE bergerbang WSD diimplementasikan terpisah di `nlp_engine/morphology/mwe_substitutor.py` untuk demonstrasi dan rekomendasi pengembangan lanjutan di Bab V.
