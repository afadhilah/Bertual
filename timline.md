# Timeline Operasional Pengerjaan Skripsi BERTual (24 Minggu)

Dokumen ini adalah rincian eksekusi **minggu per minggu** (Minggu 1–24) berdasarkan [first.md](first.md) dan [roadmap.md](roadmap.md), dilengkapi status progres aktual, artefak file di repositori, target penulisan skripsi paralel, lingkungan eksekusi (**Lokal Windows `.venv` Python 3.10, CPU 8-core**), serta protokol mitigasi risiko.

---

## 1. Status Progres Terkini & Keputusan Teknis Terkunci

| Komponen | Status | Catatan / Bukti Aktual |
|---|---|---|
| Scaffolding repo & lingkungan lokal | **Selesai** | `nlp_engine/`, `research/`, `tests/`, `docs/`, `.venv` Python 3.10 (CPU 8-core) + repo GitHub |
| Draf 30 kata target awal | **Selesai (M1 Terkunci)** | `research/dataset/wsd/senses.jsonl` (20 homonim, 10 polisemi, format `word_01`/`word_02`) |
| Analisis sumber gloss & lisensi | **Selesai (M1 Terkunci)** | `docs/gloss-sources-and-licensing.md` & `research/dataset/DATASHEET.md` |
| Pedoman anotasi & skrip agreement | **Selesai (v0.1)** | `research/dataset/annotation/guideline_v0.1.md` & `research/annotation/compute_agreement.py` |
| Cek Stanza UPOS (bias homonim) | **Terkonfirmasi** | `stanza_pos_check.json`: `AUX` 4/4 benar, tapi `bisa` (`NOUN`) 0/2 (salah dilabeli `AUX`) → bukti empiris batas atas POS filter |
| Verifikasi checkpoint IndoBERT | **Terkonfirmasi** | `indobenchmark/indobert-base-p1`: **tanpa head MLM** (`has_trained_mlm_head=False`) → dipakai untuk **encoder & WSD**. `indolem/indobert-base-uncased`: **ada head MLM** (`has_trained_mlm_head=True`) → dipakai untuk **MLM candidate generator & `S_ctx`** |
| Probing cepat RQ1 (kata *bisa*) | **Terbukti layak** | `last`: intra `0,5659` vs inter `0,3164` (margin `+0,2495`, LOO Acc `100%`). `last4_avg`: intra `0,5740` vs inter `0,2904` (margin `+0,2837`, LOO Acc `100%`) |
| Uji awal B1 vs B3 (pilot *bisa*) | **Celah terlihat** | B1 campur semua makna; B3 (LS murni) masih memunculkan non-sinonim MLM (`akan, harus, ingin` / `kemampuan, ular, kekuatan`) → validasi awal kebutuhan WSD (RQ2) |
| Unit test pondasi | **Lulus** | 15/15 unit test lokal lulus (`python -m unittest discover -s tests -v`) |

---

## 2. Peta Besar 24 Minggu & 10 Milestone

```text
Minggu          01 02 03 04 05 06 07 08 09 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24
F1 Foundation   ██ ██
F2 Design             ██ ██
F3 Dataset               ██ ██ ██ ██ ██ ██ ██ ██
F4 Baseline                          ██ ██ ██ ██ ██
F5 Core Model                                 ██ ██ ██ ██ ██
F6 LS Engine                                        ██ ██ ██ ██ ██
F7 Evaluation                                                 ██ ██ ██ ██
F8 Demo                                                          ██ ██
F9 Validation                                                          ██
F10 Thesis      ░░ ░░ ░░ ░░ ░░ ░░ ░░ ░░ ░░ ░░ ░░ ░░ ░░ ░░ ░░ ░░ ░░ ░░ ░░ ░░ ██ ██ ██ ██
Milestone          M1    M2                M3 M4       M5       M6    M7 M8 M9    M10
```

| Milestone | Target Minggu | Kriteria Lulus (Gate Review) |
|---|---:|---|
| **M1** | Akhir M2 | Rumusan masalah, lingkup 30–50 kata, sumber gloss & lisensi disetujui pembimbing; annotator kedua direkrut |
| **M2** | Akhir M4 | Metodologi, RQ1–RQ3, desain eksperimen disetujui; pilot 100 kalimat selesai & Cohen's κ awal terlapor |
| **M3** | Akhir M11 | Dataset WSD & LS final selesai dianotasi, diadjudikasi, agreement terlapor, dan split A/B dikunci |
| **M4** | Akhir M12 | Baseline B1–B5 berjalan di validation set dengan angka pembanding terdokumentasi |
| **M5** | Akhir M15 | Probing RQ1 penuh, WSD gloss-based (+ pembanding), dan POS Stanza terukur di validation set |
| **M6** | Akhir M18 | Pipeline Jalur A dan Jalur B (kandidat, POS filter, morfologi, ranking CV, 2 jenis abstention) berjalan end-to-end |
| **M7** | Akhir M21 | Test set dibuka **sekali**; eksperimen utama, ablation, human evaluation, dan analisis kesalahan selesai |
| **M8** | Akhir M21 | Aplikasi demo Streamlit/Gradio berjalan stabil di lokal dengan 4 panel lengkap |
| **M9** | Akhir M22 | Seluruh test (unit, integration, regression) lulus dan skrip reproduksi tabel utama terverifikasi |
| **M10** | Akhir M24 | Naskah skripsi final, datasheet dataset, slide presentasi, dan latihan demo siap sidang |

---

## 3. Rincian Operasional Minggu per Minggu

---

### FASE 1 — Research Foundation & Scoping (Minggu 1–2)

#### Minggu 1: Pondasi Teknis, Verifikasi Awal, & Daftar Kata v0.1
- **Lingkungan:** Lokal Windows (`.venv`) + Colab (CPU/T4 untuk verifikasi checkpoint)
- **Tugas Teknis & Riset:**
  - [x] Scaffold repositori `bertual/` (`nlp_engine/`, `research/`, `tests/`, `docs/`).
  - [x] Susun draf 30 kata target awal (20 homonim, 10 polisemi) di `research/dataset/target_words_v0.1.json`.
  - [x] Susun analisis perbandingan sumber gloss & lisensi di `docs/gloss-sources-and-licensing.md`.
  - [x] Tulis pedoman anotasi v0.1 (`research/annotation/guidelines.md`) dan skrip agreement (`research/annotation/compute_agreement.py`).
  - [x] Jalankan verifikasi checkpoint (`verify_checkpoints.py`) untuk `indobert-base-p1` dan `indolem/indobert-base-uncased`.
  - [x] Jalankan probing cepat RQ1 pada kata *bisa* (`probing_rq1.py`) dan uji awal B1 vs B3.
  - [ ] Simpan file JSON hasil Colab (`checkpoint_verification.json` & `probing_rq1_bisa.json`) ke `research/experiments/results/` dan commit ke GitHub.
  - [ ] Mulai rekrut **annotator kedua** (minimal 1 orang untuk WSD, idealnya 2–3 orang untuk LS07).
- **Penulisan Skripsi (Paralel):**
  - [ ] Mulai draf **Bab I** (Latar belakang ambiguitas leksikal bahasa Indonesia, kelemahan sinonim kamus & MLM murni, rumusan masalah, batasan).
- **Kriteria Selesai Minggu 1:** Bukti teknis awal (verifikasi MLM + probing RQ1 + contoh B1 vs B3) tersimpan di repo dan siap dibawa bimbingan.

#### Minggu 2: Finalisasi Inventaris Makna, Studi Literatur Awal, & Konsultasi M1
- **Lingkungan:** Lokal + bimbingan dosen
- **Tugas Teknis & Riset:**
  - [ ] Studi literatur 5 topik utama (Transformer, IndoBERT Koto/Wilie, Gloss-based WSD Huang/Blevins & WSD ID Mahendra, LS07 McCarthy & Navigli / Zhou / Arefyev, Kalibrasi & Selective Prediction).
  - [ ] Periksa dan rapikan draf 30 kata target (cek apakah ada kata yang maknanya terlalu jarang dipakai di teks tertulis; siapkan 10–20 kata cadangan bila nanti ingin ekspansi ke 40–50 kata).
  - [ ] Tentukan sumber korpus kalimat terbuka beserta lisensinya (mis. Wikipedia ID CC BY-SA 4.0 + teks berita terbuka).
  - [ ] Bimbingan dengan pembimbing: presentasikan hasil minggu 1 dan **kunci Milestone M1** (dataset sebagai kontribusi utama, lingkup 30–50 kata, strategi gloss orisinal + validasi KBBI).
  - [ ] Konfirmasi kesediaan annotator kedua dan jadwalkan sesi briefing pilot.
- **Target Artefak:** `research/dataset/target_words_v1.0.json` (terkunci), `docs/literature-notes.md`.
- **Penulisan Skripsi (Paralel):**
  - [ ] Selesaikan draf awal **Bab I** dan kerangka **Bab II** (daftar referensi terverifikasi).
- **Kriteria Selesai Minggu 2 (Milestone M1):** Inventaris makna, lisensi, dan lingkup disetujui pembimbing; annotator kedua siap.

---

### FASE 2 — Research Design & Pilot Anotasi (Minggu 3–4)

#### Minggu 3: Desain Metodologi, Eksperimen, & Pengumpulan Kalimat Pilot
- **Lingkungan:** Lokal
- **Tugas Teknis & Riset:**
  - [ ] Tulis dokumen metodologi formal (`docs/methodology.md`) dan desain eksperimen (`docs/experiment-design.md`) mencakup B1–B5, P, ablation, dan metrik evaluasi.
  - [ ] Buat skrip pengambilan & pembersihan kandidat kalimat dari korpus sumber (`research/dataset/collect_sentences.py`) dengan deduplikasi (hampir identik) dan pencatatan `source` + `license`.
  - [ ] Kumpulkan **100 kalimat pilot** (mis. 10 kata × 10 kalimat: 7 homonim + 3 polisemi) lengkap dengan `target_index` yang sudah terverifikasi.
  - [ ] Siapkan lembar kerja anotasi sederhana (Google Sheets / CSV / JSONL converter) agar annotator mudah mengisi label WSD dan usulan bebas LS07.
- **Target Artefak:** `docs/methodology.md`, `docs/experiment-design.md`, `research/dataset/wsd/pilot_100_unlabeled.jsonl`.
- **Penulisan Skripsi (Paralel):**
  - [ ] Tulis sub-bab **Bab II** (WSD, Lexical Substitution, IndoBERT) dan mulai kerangka **Bab III** (Arsitektur Jalur A vs B, RQ1–RQ3).
- **Kriteria Selesai Minggu 3:** 100 kalimat pilot siap dibagikan ke 2 annotator beserta pedoman v0.1.

#### Minggu 4: Eksekusi Pilot 100 Kalimat, Hitung Agreement, & Kunci Pedoman Final (M2)
- **Lingkungan:** Lokal
- **Tugas Teknis & Riset:**
  - [ ] Briefing singkat 30 menit ke annotator kedua menggunakan `research/annotation/guidelines.md`.
  - [ ] Kedua annotator melabeli **100 kalimat pilot** secara independen (WSD + sampel usulan bebas LS07).
  - [ ] Hitung Cohen's κ (keseluruhan, per kata, homonim vs polisemi) dan *pairwise Jaccard overlap* LS menggunakan `compute_agreement.py`.
  - [ ] Lakukan sesi adjudikasi untuk semua item yang tidak sepakat; catat akar penyebab ambiguitas.
  - [ ] Revisi pedoman anotasi menjadi **v1.0** berdasarkan temuan pilot.
  - [ ] Konsultasi pembimbing untuk **Milestone M2** (persetujuan metodologi, RQ, desain eksperimen, dan hasil κ pilot).
- **Target Artefak:** `research/annotation/guidelines_v1.0.md`, `research/annotation/pilot_agreement_report.json`.
- **Penulisan Skripsi (Paralel):**
  - [ ] Lengkapi **Bab III** (bagian pedoman anotasi, metrik agreement, dan hasil uji pilot).
- **Kriteria Selesai Minggu 4 (Milestone M2):** κ pilot terdokumentasi (target ≥ 0,70 homonim, ≥ 0,60 polisemi); pedoman v1.0 dikunci; disetujui pembimbing.

---

### FASE 3 — Dataset Development (Minggu 4–11)

> **Catatan:** Fase 3 adalah kontribusi utama skripsi sekaligus titik paling rawan molor. Target realistis: **30–50 kata × 30–50 kalimat** (~1.000–1.500 kalimat WSD; subset representatif 300–500 kalimat untuk LS07 dengan 3–5 annotator bila memungkinkan, minimal 2 annotator pada subset agreement).

#### Minggu 5: Pengumpulan Korpus Gelombang 1 (Kata 1–15, Homonim)
- **Lingkungan:** Lokal
- **Tugas Teknis & Riset:**
  - [ ] Ekstrak & saring kalimat untuk 15 kata homonim pertama (target 35–40 kalimat/kata, seimbang antar makna — hindari satu makna 95% dan makna lain 5%).
  - [ ] Jalankan skrip deduplikasi & validasi `target_index` (pastikan tidak ada nama diri / `PROPER_NOUN`).
  - [ ] Distribusikan batch 1 ke annotator untuk pelabelan WSD.
- **Target Artefak:** `research/dataset/wsd/batch1_raw.jsonl`.
- **Penulisan Skripsi (Paralel):**
  - [ ] Tulis bagian **Bab II** (Kalibrasi, Selective Prediction, dan Penelitian Terdahulu).

#### Minggu 6: Anotasi WSD Batch 1 & Pengumpulan Korpus Gelombang 2 (Kata 16–30)
- **Lingkungan:** Lokal
- **Tugas Teknis & Riset:**
  - [ ] Pantau progres anotasi WSD batch 1; cek konsistensi mingguan (spot check 10% item).
  - [ ] Ekstrak & saring kalimat untuk 5 homonim sisa + 10 polisemi (kata 16–30).
  - [ ] Distribusikan batch 2 ke annotator.
- **Target Artefak:** `research/dataset/wsd/batch2_raw.jsonl`, progres WSD batch 1.
- **Penulisan Skripsi (Paralel):**
  - [ ] Selesaikan draf lengkap **Bab II** untuk direview pembimbing.

#### Minggu 7: Anotasi WSD Batch 2 & Mulai Anotasi LS07 (Batch 1)
- **Lingkungan:** Lokal
- **Tugas Teknis & Riset:**
  - [ ] Selesaikan anotasi WSD batch 1 (dua annotator); hitung κ sementara per kata untuk deteksi dini kata bermasalah.
  - [ ] Mulai pengumpulan anotasi **Dataset B (Lexical Substitution skema bebas LS07)** pada subset batch 1 (target 3–5 annotator mengusulkan 1–5 pengganti bebas per kalimat).
  - [ ] Jika masih punya kapasitas waktu & annotator, siapkan opsional batch 3 (kata 31–40).
- **Target Artefak:** `research/dataset/wsd/batch1_annotated.jsonl`, `research/dataset/substitution/batch1_ls_inprogress.jsonl`.
- **Penulisan Skripsi (Paralel):**
  - [ ] Perbarui **Bab III** (tabel statistik awal komposisi homonim vs polisemi).

#### Minggu 8: Anotasi WSD Batch 2 + LS07 Batch 2 *(Overlap dengan Fase 4)*
- **Lingkungan:** Lokal + Colab
- **Tugas Teknis & Riset:**
  - [ ] Lanjutkan anotasi WSD batch 2 (termasuk 10 kata polisemi).
  - [ ] Lanjutkan anotasi LS07 batch 1 & mulai batch 2.
  - [ ] *(Mulai Fase 4)* Jalankan baseline B1–B3 pada data pilot 100 kalimat untuk verifikasi awal metrik LS07 (`best`, `oot`, `P@1`, `P@3`, `MRR`).
- **Target Artefak:** `research/evaluation/ls_metrics.py` (implementasi metrik LS07 `best`, `oot`, `P@k`, `MRR`), log evaluasi pilot B1–B3.
- **Penulisan Skripsi (Paralel):**
  - [ ] Tulis formulasi matematis metrik evaluasi di **Bab III**.

#### Minggu 9: Penyelesaian Anotasi Utama (WSD & LS07)
- **Lingkungan:** Lokal
- **Tugas Teknis & Riset:**
  - [ ] Tutup seluruh anotasi independen WSD (minimal 30 kata × ~35–40 kalimat = ~1.050–1.200 kalimat).
  - [ ] Tutup seluruh anotasi independen LS07 (agregasi suara `votes` per kata pengganti).
  - [ ] Hitung laporan agreement menyeluruh: Cohen's κ / Krippendorff's α (keseluruhan, per kata, homonim vs polisemi) + *pairwise overlap* LS.
- **Target Artefak:** `research/annotation/full_agreement_report.json`.
- **Penulisan Skripsi (Paralel):**
  - [ ] Mulai draf **Datasheet Dataset BERTual** (`docs/datasheet.md`).

#### Minggu 10: Adjudikasi, Pembersihan Data, & Validasi Silang
- **Lingkungan:** Lokal
- **Tugas Teknis & Riset:**
  - [ ] Sesi adjudikasi untuk seluruh perbedaan label WSD; dokumentasikan alasan keputusan di `adjudication_note`.
  - [ ] Normalisasi penulisan usulan LS07 (lowercase, trim, cek typo jelas tanpa mengubah pilihan kata annotator), pisahkan kasus frasa multikata ke catatan analisis kesalahan.
  - [ ] Jalankan skrip pengecekan integritas data (`tests/test_dataset_integrity.py`): pastikan semua `target_index`, `sense_id`, `source`, dan `license` valid serta bebas duplikat lintas kalimat.
- **Target Artefak:** `research/dataset/wsd/dataset_wsd_v1.0.jsonl`, `research/dataset/substitution/dataset_ls_v1.0.jsonl`.
- **Penulisan Skripsi (Paralel):**
  - [ ] Masukkan tabel statistik final dataset dan nilai agreement ke **Bab III**.

#### Minggu 11: Pembuatan Split Final & Penguncian Test Set (M3) *(Overlap dengan Fase 4 & 5)*
- **Lingkungan:** Lokal
- **Tugas Teknis & Riset:**
  - [ ] Buat **Split A (per kalimat):** stratified train / validation / test (mis. 70% / 15% / 15%) dengan pencegahan kebocoran (kalimat hampir identik atau satu artikel sumber tidak boleh terpisah lintas split).
  - [ ] Buat **Split B (per kata target):** sisihkan 20% kata (mis. 6 kata: 4 homonim + 2 polisemi) sepenuhnya untuk uji generalisasi *unseen words*.
  - [ ] **Kunci file `test.jsonl`** (hanya dibuka sekali pada Fase 7 Minggu 19–20; simpan checksum SHA-256).
  - [ ] Konsultasi pembimbing untuk **Milestone M3**.
- **Target Artefak:** `research/dataset/splits/split_a_{train,val,test}.jsonl`, `research/dataset/splits/split_b_{train,val,test}.jsonl`, `docs/datasheet.md`.
- **Penulisan Skripsi (Paralel):**
  - [ ] Finalisasi bagian desain split & pencegahan kebocoran data di **Bab III**.
- **Kriteria Selesai Minggu 11 (Milestone M3):** Dataset WSD & LS final, agreement terlapor, dan split A/B terkunci.

---

### FASE 4 — Baseline Development (Minggu 8–12)

> Minggu 8–11 berjalan paralel dengan akhir Fase 3 (menggunakan data pilot lalu berpindah ke `val` Split A setelah M3 dikunci).

#### Minggu 12: Penyelesaian Baseline B1–B5 di Validation Set (M4)
- **Lingkungan:** Lokal (`.venv` CPU 8-core; B4 via API LLM)
- **Tugas Teknis & Riset:**
  - [ ] Finalisasi **B1** (kamus/WordNet Bahasa tanpa konteks) — perluas `lexicon_seed.json` mencakup seluruh 30–50 kata target dari WordNet Bahasa/kurasi terbuka.
  - [ ] Finalisasi **B2** (*static embedding* fastText `cc.id.300.vec`) pada validation set.
  - [ ] Finalisasi **B3** (LS kontekstual murni / Jalur A awal dengan `indolem/indobert-base-uncased` MLM + `S_ctx` + `S_sem`).
  - [ ] Implementasi **B4** (1 LLM *zero-shot* dengan prompt tetap; catat nama model, versi, suhu=0, dan teks prompt persis di `research/baselines/b4_llm_zeroshot.py`).
  - [ ] Implementasi **B5** (adaptasi metode LS terdahulu: BERT-LS Zhou et al. / dropout embedding atau Arefyev et al. pada `indolem/indobert-base-uncased`).
  - [ ] Evaluasi seluruh B1–B5 pada **validation set** (jangan sentuh test set!) menggunakan `best`, `oot`, `P@1`, `P@3`, `MRR`.
- **Target Artefak:** `research/baselines/b4_llm_zeroshot.py`, `research/baselines/b5_bert_ls.py`, `research/experiments/results/baselines_val_summary.json`.
- **Penulisan Skripsi (Paralel):**
  - [ ] Tulis deskripsi implementasi B1–B5 di **Bab III** dan siapkan kerangka tabel perbandingan **Bab IV**.
- **Kriteria Selesai Minggu 12 (Milestone M4):** Semua baseline B1–B5 berjalan reproduksibel di validation set.

---

### FASE 5 — Core Model Development (Minggu 11–15)

#### Minggu 13: Probing Penuh RQ1 & Perbandingan Dua Checkpoint IndoBERT
- **Lingkungan:** Lokal (`.venv` CPU 8-core; cache embedding ke `.npy` agar tidak dihitung ulang)
- **Tugas Teknis & Riset:**
  - [ ] Jalankan probing penuh RQ1 pada seluruh dataset latih+validasi untuk **`indobenchmark/indobert-base-p1`** vs **`indolem/indobert-base-uncased`**.
  - [ ] Bandingkan strategi pooling layer: `last` vs `last4_avg`.
  - [ ] Analisis terpisah **homonim vs polisemi**: cosine similarity intra-makna vs antar-makna, akurasi *linear probe*, dan visualisasi PCA / UMAP 2D (simpan grafik resolusi tinggi untuk Bab IV).
- **Target Artefak:** `research/experiments/probing_rq1_full.py`, `research/experiments/results/rq1_probing_report.json`, grafik PCA/UMAP.
- **Penulisan Skripsi (Paralel):**
  - [ ] Tulis bagian hasil awal **RQ1** di **Bab IV**.

#### Minggu 14: Implementasi & Pelatihan WSD Gloss-Based Bi-Encoder + Pembanding
- **Lingkungan:** Lokal (`.venv` CPU 8-core; gunakan `max_length=128`, shared encoder, dan opsi freeze layer bawah / LoRA agar training cepat di CPU)
- **Tugas Teknis & Riset:**
  - [ ] Implementasi **WSD utama (`nlp_engine/understanding/wsd_gloss.py`)**: bi-encoder bergaya BEM (context encoder `h_target` + gloss encoder `g_k`, skor dot-product/cosine, cross-entropy loss atas kandidat gloss).
  - [ ] Implementasi **WSD pembanding (`nlp_engine/understanding/wsd_baselines.py`)**: (a) Prototype/kNN di atas embedding kontekstual, (b) Classification head tetap per kata.
  - [ ] Latih & tuning hyperparameter (learning rate, epoch, batch size) pada `train` Split A, evaluasi pada `val` Split A (multi-seed: 3–5 seed).
  - [ ] Uji generalisasi pada **Split B (unseen words)** untuk membuktikan keunggulan gloss-based dibanding classification head tetap.
- **Target Artefak:** `nlp_engine/understanding/wsd_gloss.py`, `nlp_engine/understanding/wsd_baselines.py`, notebook training Colab `research/notebooks/02_train_wsd_biencoder.ipynb`.
- **Penulisan Skripsi (Paralel):**
  - [ ] Tulis detail arsitektur & pelatihan bi-encoder WSD di **Bab III**.

#### Minggu 15: Kalibrasi WSD (Temperature Scaling) & Evaluasi POS Stanza (M5)
- **Lingkungan:** Lokal (`.venv` CPU 8-core)
- **Tugas Teknis & Riset:**
  - [ ] Implementasi **temperature scaling** & perhitungan **ECE (Expected Calibration Error)** di `nlp_engine/decision/calibration.py` untuk mengkalibrasi confidence WSD pada validation set.
  - [ ] Implementasi `nlp_engine/understanding/pos_analyzer.py` menggunakan **Stanza Indonesian (UPOS)**.
  - [ ] Ukur akurasi UPOS Stanza pada kalimat dataset BERTual (bandingkan dengan label UPOS makna ground truth) untuk melaporkan **batas atas (upper bound) hard filter POS**.
  - [ ] Konsultasi pembimbing untuk **Milestone M5**.
- **Target Artefak:** `nlp_engine/decision/calibration.py`, `nlp_engine/understanding/pos_analyzer.py`, `research/experiments/results/wsd_pos_val_report.json`.
- **Penulisan Skripsi (Paralel):**
  - [ ] Tulis hasil evaluasi WSD (seen vs unseen, homonim vs polisemi) dan batas atas POS Stanza di **Bab IV**.
- **Kriteria Selesai Minggu 15 (Milestone M5):** WSD gloss-based terkalibrasi (ECE terlapor) dan POS Stanza terukur di validation set.

---

### FASE 6 — Lexical Substitution Engine (Minggu 14–18)

#### Minggu 16: Modul Morfologi (*Re-inflection*) & Integrasi Hard Filter
- **Lingkungan:** Lokal (`.venv`)
- **Tugas Teknis & Riset:**
  - [ ] Implementasi modul morfologi bahasa Indonesia (`nlp_engine/morphology/inflector.py`) menggunakan stemmer (`PySastrawi`) + aturan afiksasi utama: prefiks `meN-` (termasuk aturan peluluhan K-T-S-P), `di-`, `ber-`, `ter-`, sufiks `-kan`, `-i`, `-an`, konfiks `meN-...-kan`/`meN-...-i`, dan reduplikasi penuh.
  - [ ] Tulis unit test komprehensif untuk morfologi (`tests/test_morphology.py`) termasuk contoh seperti *menyelesaikan* + *tuntas* → *menuntaskan*, dan catat pola kegagalan infleksi sebagai kategori kesalahan tersendiri.
  - [ ] Integrasikan **hard filter POS** (buang kandidat dengan UPOS tidak cocok) dan **filter makna** (Jalur B saja).
- **Target Artefak:** `nlp_engine/morphology/inflector.py`, `tests/test_morphology.py`.
- **Penulisan Skripsi (Paralel):**
  - [ ] Tulis rancangan aturan morfologi dan keterbatasannya di **Bab III**.

#### Minggu 17: Contextual Ranker (Jalur A vs Jalur B) & Cross-Validation Bobot
- **Lingkungan:** Lokal (`.venv` CPU 8-core; pre-compute & cache skor `S_ctx`, `S_sem`, `S_wsd` sebelum CV bobot)
- **Tugas Teknis & Riset:**
  - [ ] Lengkapi `nlp_engine/ranking/contextual_ranker.py` untuk menghitung `S_ctx` (perubahan pseudo-log-likelihood dari `indolem/indobert-base-uncased`), `S_sem` (cosine similarity kontekstual dari `indobert-base-p1`), dan `S_wsd` (kecocokan kandidat dengan gloss makna terprediksi pada Jalur B).
  - [ ] Lakukan **K-fold cross-validation** (pada data train+val) untuk memilih bobot $(\alpha, \beta)$ Jalur A dan $(\alpha, \beta, \gamma)$ Jalur B.
  - [ ] Bandingkan hasil bobot hasil CV dengan **bobot seragam** (uniform weights) untuk mengecek risiko overfitting.
- **Target Artefak:** `research/experiments/tune_ranker_cv.py`, `research/experiments/results/ranker_cv_weights.json`.
- **Penulisan Skripsi (Paralel):**
  - [ ] Dokumentasikan prosedur pemilihan bobot CV vs uniform di **Bab III**.

#### Minggu 18: Decision Engine (2 Jenis Abstention) & End-to-End Pipeline (M6)
- **Lingkungan:** Lokal (`.venv` CPU 8-core)
- **Tugas Teknis & Riset:**
  - [ ] Finalisasi `nlp_engine/decision/abstention.py` dengan dua jenis penolakan: **abstain-makna** ($\tau_{\text{sense}}$) dan **abstain-substitusi** ($\tau_{\text{sub}}$).
  - [ ] Sapu beberapa pasangan ambang pada validation set; plot **risk–coverage curve** (coverage vs selective risk) dan hitung AURC/ECE.
  - [ ] Integrasikan seluruh komponen ke `nlp_engine/pipeline.py` sehingga **Jalur A** dan **Jalur B** berjalan penuh end-to-end dengan format `PipelineOutput` yang seragam.
  - [ ] Jalankan integration test Jalur A vs Jalur B di notebook.
- **Target Artefak:** `nlp_engine/pipeline.py`, `research/experiments/tune_abstention.py`, grafik *risk–coverage* validation.
- **Penulisan Skripsi (Paralel):**
  - [ ] Mulai tulis implementasi sistem & arsitektur akhir di **Bab IV**.
- **Kriteria Selesai Minggu 18 (Milestone M6):** Jalur A dan Jalur B + abstention berjalan end-to-end di validation set.

---

### FASE 7 — Model Evaluation (Minggu 18–21)

> **ATURAN KETAT:** **Test set (`split_a_test.jsonl` & `split_b_test.jsonl`) hanya dibuka SEKALI di fase ini.** Tidak ada perubahan hyperparameter, bobot, atau ambang berdasarkan hasil test set.

#### Minggu 19: Pembukaan Test Set — Eksperimen Utama (B1–B5 vs P) & Multi-Seed
- **Lingkungan:** Lokal (`.venv` CPU 8-core)
- **Tugas Teknis & Riset:**
  - [ ] Kunci seluruh konfigurasi final (bobot CV, temperature scaling, ambang abstention) sebelum test set dibuka.
  - [ ] Jalankan evaluasi **WSD** pada test set Split A (seen) dan Split B (unseen): Accuracy, Macro-F1, homonim vs polisemi, per kata (rata-rata ± simpangan baku lintas 3–5 seed).
  - [ ] Jalankan evaluasi **Lexical Substitution** pada test set yang sama untuk **B1, B2, B3 (Jalur A), B4 (LLM), B5 (BERT-LS), dan P (Jalur B)**: `best`, `oot`, `P@1`, `P@3`, `MRR` + uji signifikansi statistik (mis. paired bootstrap / Wilcoxon).
  - [ ] Jalankan evaluasi **Abstention**: coverage, selective risk, kurva risk–coverage, ECE pada test set.
- **Target Artefak:** `research/evaluation/run_final_eval.py`, `research/experiments/results/final_test_tables.json`.
- **Penulisan Skripsi (Paralel):**
  - [ ] Masukkan seluruh tabel utama hasil eksperimen ke **Bab IV**.

#### Minggu 20: Ablation Study & Human Evaluation *(Overlap dengan Fase 8)*
- **Lingkungan:** Lokal (`.venv` CPU 8-core) + Evaluator Manusia
- **Tugas Teknis & Riset:**
  - [ ] Jalankan **Ablation Study** pada metode usulan **P** (hilangkan satu per satu: `-WSD`, `-POS filter`, `-Morfologi`, `-Abstention/Kalibrasi`) pada test set yang sama.
  - [ ] Siapkan **Human Evaluation** (blind evaluation, tanpa label nama metode): pilih subset 60–100 kalimat dari test set, minta evaluator manusia (idealnya berbeda dari annotator dataset) menilai keluaran B3 vs P pada dua dimensi (skala Likert 1–5): **Kesetaraan Makna** dan **Kealamian Bahasa**.
  - [ ] *(Mulai Fase 8)* Bangun kerangka aplikasi demo Streamlit/Gradio di `demo/app.py`.
- **Target Artefak:** `research/experiments/results/ablation_results.json`, `research/evaluation/human_eval_results.csv`.
- **Penulisan Skripsi (Paralel):**
  - [ ] Tulis sub-bab **Ablation Study** dan **Human Evaluation** di **Bab IV**.

#### Minggu 21: Analisis Kesalahan Mendalam & Penyelesaian Demo (M7 & M8)
- **Lingkungan:** Lokal (`.venv`)
- **Tugas Teknis & Riset:**
  - [ ] Lakukan **Analisis Kesalahan (Error Analysis)** kuantitatif & kualitatif atas kegagalan Jalur B dan Jalur A, dikelompokkan ke 5 kategori:
    1. Kegagalan POS tagger (Stanza)
    2. Kegagalan morfologi (*re-inflection*)
    3. Kandidat MLM non-sinonim yang lolos ranking
    4. Ambiguitas batas makna / polisemi
    5. Kebutuhan frasa multikata (di luar lingkup kata tunggal)
  - [ ] Selesaikan **Aplikasi Demo (`demo/app.py`)** dengan Streamlit/Gradio — 1 halaman, 4 panel:
    1. **Analyzer:** input kalimat + pilih kata target berdasarkan **posisi** (tombol/indeks kata).
    2. **Context Inspector:** makna terprediksi, gloss, UPOS, confidence terkalibrasi.
    3. **Candidate Comparison:** bandingkan B1, B3 (Jalur A), dan P (Jalur B) berdampingan lengkap dengan skor dan alasan penolakan/abstain.
    4. **Evaluation:** tabel hasil eksperimen final dan kurva *risk–coverage* (data statis dari `research/experiments/results/`).
  - [ ] Beri label eksplisit *"Ilustrasi"* pada contoh statis yang bukan keluaran langsung model.
- **Target Artefak:** `docs/error-analysis.md`, `demo/app.py`, `demo/README.md`.
- **Penulisan Skripsi (Paralel):**
  - [ ] Selesaikan **Bab IV** secara utuh (termasuk jawaban eksplisit atas **RQ1, RQ2, dan RQ3**).
- **Kriteria Selesai Minggu 21 (Milestone M7 & M8):** Evaluasi utama, ablation, human eval, error analysis selesai; demo berjalan stabil di lokal.

---

### FASE 9 — Final Validation & Reproducibility (Minggu 22)

#### Minggu 22: Pengujian Menyeluruh, Paket Reproduksi, & Draf Bab V (M9)
- **Lingkungan:** Lokal (`.venv` CPU 8-core)
- **Tugas Teknis & Riset:**
  - [ ] Jalankan seluruh **unit test** (`preprocessing`, `alignment`, `morphology`, `ranking`, `agreement`).
  - [ ] Jalankan **integration test** alur penuh Jalur A dan Jalur B.
  - [ ] Jalankan **regression test** pada contoh kunci (dua makna *bisa*, *bulan*, *rapat*, *kepala*, dan kasus abstain).
  - [ ] Verifikasi **skrip reproduksi (`research/evaluation/reproduce_tables.py`)** dapat menghasilkan ulang angka tabel utama dari seed dan file hasil tersimpan.
  - [ ] Ukur **waktu inferensi rata-rata & penggunaan memori** (CPU lokal vs GPU Colab) untuk catatan teknis Bab IV.
  - [ ] Simulasikan skenario demo sidang (5–7 kalimat uji, termasuk 1 kasus abstain dan 1 kalimat kata ganda).
- **Target Artefak:** `tests/test_integration_and_regression.py`, `research/evaluation/reproduce_tables.py`, laporan benchmark inferensi.
- **Penulisan Skripsi (Paralel):**
  - [ ] Tulis **Bab V** (Kesimpulan menjawab RQ1–RQ3, keterbatasan penelitian, dan saran pengembangan).
  - [ ] Serahkan draf lengkap **Bab I–V** ke dosen pembimbing.
- **Kriteria Selesai Minggu 22 (Milestone M9):** Semua pengujian lulus, hasil reproduksibel, demo bebas bug.

---

### FASE 10 — Thesis Finalization & Sidang (Minggu 23–24)

#### Minggu 23: Revisi Pembimbing, Lampiran, & Polish Naskah
- **Lingkungan:** Lokal
- **Tugas Riset & Penulisan:**
  - [ ] Terapkan seluruh revisi substansi dan tata tulis dari pembimbing.
  - [ ] Periksa ulang semua sitasi, daftar pustaka (venue, tahun, nomor halaman), penomoran tabel/gambar, dan konsistensi angka antara teks, tabel, dan JSON hasil eksperimen.
  - [ ] Lengkapi lampiran skripsi: daftar 30–50 kata target + gloss, ringkasan pedoman anotasi, datasheet dataset, dan contoh kasus error analysis.
  - [ ] Rapikan repositori GitHub (tag rilis `v1.0-thesis`, pastikan `README.md` jelas dan tidak ada file sampah).

#### Minggu 24: Persiapan Sidang, Slide Presentasi, & Gladi Resik Demo (M10)
- **Lingkungan:** Lokal
- **Tugas Akhir:**
  - [ ] Susun slide presentasi sidang (maks. 15–20 slide: masalah → kontribusi dataset → arsitektur Jalur A vs B → hasil RQ1–RQ3 → ablation & error analysis → demo singkat).
  - [ ] Siapkan **backup demo offline** (rekaman video pendek + screenshot) untuk berjaga-jaga jika koneksi/laptop bermasalah saat sidang.
  - [ ] Latihan tanya-jawab sidang (fokus antisipasi pertanyaan penguji: *mengapa dataset 30–50 kata? bagaimana jika WSD tidak selalu menang? mengapa pakai IndoLEM untuk MLM dan IndoBenchmark untuk encoder? bagaimana validitas agreement?*).
  - [ ] **Final submission & Sidang Skripsi (Milestone M10).**

---

## 4. Matriks Kontingensi (Jika Risiko Terjadi)

| Sinyal Peringatan Dini | Minggu Deteksi | Tindakan Korektif Segera |
|---|---:|---|
| κ pilot WSD < 0,60 | Minggu 4 | Revisi definisi gloss, kurangi granularitas (maks. 2–3 makna), pisahkan/kurangi kata polisemi yang terlalu kabur |
| Annotator kedua belum ada | Minggu 3 | Hubungi rekan seangkatan/lab NLP segera; jika tetap terbatas, fokus 30 kata × 30 kalimat (900 kalimat) dengan 2 annotator penuh daripada 50 kata tapi kualitas rendah |
| Fase 3 melewati Minggu 11 | Minggu 10–11 | **Potong jumlah kata target** (tahan di 30 kata), **jangan** potong kontrol kualitas / adjudikasi / agreement |
| Jalur B (WSD) tidak mengungguli B3 (Jalur A) secara signifikan | Minggu 17–19 | **Tetap temuan ilmiah valid!** Perkuat analisis *mengapa* (mis. error propagation WSD/POS, kasus di mana WSD menang vs kalah, analisis homonim vs polisemi). Kontribusi dataset & studi terkontrol tetap kuat |
| Training WSD terlalu lama di CPU lokal | Minggu 14 | Gunakan `max_length=128`, shared encoder, freeze 8–10 layer bawah IndoBERT (fine-tune 2–4 layer teratas + projection head), atau pakai LoRA; cache embedding fitur untuk eksperimen cepat |
| Waktu sempit di Minggu 20–21 | Minggu 20 | Prioritaskan: (1) dataset + agreement, (2) evaluasi B1–B3 vs P + ablation, (3) demo Streamlit minimal. Tunda B4/B5 tambahan dan fitur kosmetik UI |

---

## 5. Log Bimbingan & Perubahan Jadwal

| Tanggal | Minggu ke- | Topik Bimbingan | Keputusan / Masukan Pembimbing | Tindak Lanjut |
|---|---:|---|---|---|
| *YYYY-MM-DD* | 1–2 | Milestone M1 (Lingkup, 30 kata, lisensi gloss, bukti awal Colab) | *(isi setelah bimbingan)* | *(isi setelah bimbingan)* |
| *YYYY-MM-DD* | 4 | Milestone M2 (Metodologi, RQ, hasil κ pilot 100 kalimat) | | |
| *YYYY-MM-DD* | 11 | Milestone M3 (Dataset final, agreement, split A/B) | | |
| *YYYY-MM-DD* | 15 | Milestone M5 (Probing RQ1, WSD bi-encoder, POS Stanza) | | |
| *YYYY-MM-DD* | 21 | Milestone M7–M8 (Hasil test set, ablation, error analysis, demo) | | |
