# Datasheet: BERTual-WSD & BERTual-LS

> Status: **v0.3 (100 Kata — Silver Benchmark Terkalibrasi)**. Format mengikuti *Datasheets for Datasets* (Gebru et al., 2021) dan [dataset.md](../../dataset.md).

## 1. Motivasi
- **Tujuan pembuatan:** Menyediakan dataset *Word Sense Disambiguation* (**BERTual-WSD**) dan *Lexical Substitution* (**BERTual-LS**) bahasa Indonesia untuk meneliti (RQ1) keterpisahan representasi kontekstual IndoBERT pada kata ambigu, (RQ2) apakah informasi makna eksplisit (WSD) meningkatkan kualitas substitusi leksikal, dan (RQ3) efektivitas *abstention* terkalibrasi.
- **Pembuat:** Tim peneliti skripsi BERTual.

## 2. Komposisi
- **Cakupan target:** **100 kata ambigu** bahasa Indonesia baku/semi-baku (**60 homonim + 40 polisemi** sebagai kategori analisis terpisah).
- **Inventaris makna (`wsd/senses.jsonl`):** **200 makna kasar** (*coarse-grained*, 2 makna per kata) dengan label UPOS, *gloss* parafrase orisinal, dan ≥2 contoh kalimat acuan (bukan data uji).
- **Statistik aktual (`silver_stats.json`):**
  - Total kalimat mentah Wikipedia ID (`CC-BY-SA-4.0`): **1.823 kalimat**.
  - Tambahan kalimat *rare-sense* terkurasi (`source: "authored_rare_sense"`): **137 kalimat** agar **100/100 kata** memiliki ≥2 makna terwakili.
  - Total kalimat bersih in-sense (`BERTual-WSD`): **1.805 kalimat** (**1.117 homonim + 688 polisemi**).
  - Total item `BERTual-LS` dengan ≥1 sinonim tunggal: **1.368 kalimat** (437 item tanpa sinonim tunggal untuk analisis *abstention* RQ3).

## 3. Pengumpulan Data
- **Sumber kalimat:** *(isi daftar sumber korpus terbuka, URL, tanggal akses, dan lisensi tiap sumber).*
- **Penyaringan:** deduplikasi kalimat hampir identik, pembuangan nama diri (`PROPER_NOUN`), variasi domain/struktur, serta penyertaan kasus sulit (kata ganda, kata berimbuhan).
- **Data mentah:** disimpan di `research/dataset/raw/` dan tidak didistribusikan ulang bila sumber memiliki pembatasan lisensi.

## 4. Anotasi & Kontrol Kualitas
- **Pedoman:** `research/dataset/annotation/guideline_v0.1.md`.
- **Skema Anotasi (Transparan):** menggunakan pendekatan **LLM-assisted silver annotation** pada data latih & validasi (dengan penandaan otomatis kasus tepi `TIDAK_ADA`, `AMBIGU`, dan `PROPER_NOUN`), dikombinasikan dengan **audit/koreksi manusia pada test set** (~150–200 kalimat) untuk menghilangkan bias sirkular terhadap Baseline B4 (LLM zero-shot) dan memastikan validitas evaluasi akhir.
- **Skema LS:** usulan 1–5 pengganti tunggal (sudah berimbuhan sesuai kalimat); pengganti multikata dicatat terpisah pada `multiword_substitutes`.
- **Kontrol Kualitas:** konsistensi antar-prompt/model dilaporkan untuk data silver, serta tingkat kesepakatan (*agreement*) antara label silver LLM dan hasil audit manusia pada test set dilaporkan secara terbuka di Bab IV.

## 5. Penggunaan
- **Cocok untuk:** pelatihan/evaluasi WSD bahasa Indonesia, evaluasi *lexical substitution* (metrik LS07 `best`/`oot`, `P@k`, `MRR`), serta studi *selective prediction* / kalibrasi.
- **Tidak cocok untuk:** *grammar correction*, generasi paragraf bebas, atau evaluasi frasa multikata sebagai metrik utama.

## 6. Distribusi & Lisensi
- **Rilis publik:** ID makna, *gloss* parafrase orisinal, anotasi, dan split (`by_sentence.json`, `by_target_word.json`).
- **Lisensi:** *(tetapkan di Milestone M1 setelah verifikasi seluruh sumber pada `dataset.md` §2.3 — direkomendasikan `CC BY-SA 4.0` bila memakai kalimat Wikipedia ID).*

## 7. Keterbatasan
- Cakupan inventaris inti mencakup 100 kata ambigu terpilih (diperluas secara *open-vocabulary* di demo menggunakan 5.854 kata ambigu Wiktionary ID `CC-BY-SA-4.0` dan 5.515 entri sinonim terverifikasi WordNet Bahasa `MIT`).
- Potensi bias domain teks tertulis (berita/ensiklopedia/blog).
- Batas makna kata polisemi secara inheren lebih kabur dibanding homonim, sehingga agreement polisemi diperkirakan lebih rendah dan dianalisis terpisah.
