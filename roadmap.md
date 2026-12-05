# Roadmap Pengerjaan BERTual (Revisi)

**BERTual** adalah sistem *Context-Aware Lexical Understanding and Substitution* bahasa Indonesia berbasis IndoBERT. Roadmap ini mengikuti blueprint revisi (`first.md`): **dataset adalah kontribusi utama**, metode diuji lewat perbandingan terkontrol (LS murni vs LS + WSD), dan aplikasi hanya demo.

## Prinsip pengerjaan

1. Validasi penelitian dan data lebih dulu; aplikasi paling akhir.
2. Inventaris makna dan pedoman anotasi dikunci **sebelum** mengumpulkan data.
3. Penulisan skripsi berjalan **paralel sejak minggu 1**, tidak menunggu sistem selesai.
4. Test set dibuka sekali di akhir; konfigurasi hanya dipilih pada data latih/validasi.
5. Setiap fase punya keluaran yang bisa diperiksa pembimbing.

---

## Peta fase

| Fase | Nama | Minggu | Fokus |
|---|---|---|---|
| 1 | Research Foundation & Scoping | 1–2 | Masalah, lingkup, literatur, inventaris makna, lisensi, rekrut annotator |
| 2 | Research Design | 3–4 | Metodologi, RQ, pedoman anotasi, skenario eksperimen, pilot |
| 3 | Dataset Development | 4–11 | Pengumpulan, anotasi WSD dan LS, agreement, split |
| 4 | Baseline Development | 8–12 | B1–B5, tumpang tindih dengan akhir fase 3 |
| 5 | Core Model Development | 11–15 | Encoder, probing, WSD gloss-based, POS |
| 6 | Lexical Substitution Engine | 14–18 | Kandidat, morfologi, ranking, abstention |
| 7 | Model Evaluation | 18–21 | Eksperimen utama, ablation, analisis kesalahan |
| 8 | Demo Application | 20–21 | Streamlit/Gradio |
| 9 | Final Validation | 22 | Pengujian, evaluasi manusia final, reproduksi hasil |
| 10 | Thesis Finalization | 1–24 (final 21–24) | Penulisan berkelanjutan, revisi, sidang |

---

## Fase 1: Research Foundation & Scoping (minggu 1–2)

**Tujuan:** masalah, lingkup, dan dasar data jelas sebelum apa pun dibangun.

### 1.1 Identifikasi masalah
- Satu kata bisa bermakna lebih dari satu; makna bergantung pada konteks.
- Sinonim kamus sering tidak cocok dalam konteks tertentu.
- Substitusi di bahasa Indonesia melibatkan afiksasi, sehingga kandidat berbentuk lemma tidak bisa langsung dipakai.
- Sistem yang selalu memberi jawaban berbahaya bila tidak mampu menolak.

### 1.2 Lingkup (ditetapkan)
| Aspek | Batasan |
|---|---|
| Kata target | 30–50 kata ambigu; mayoritas homonim, 10–15 polisemi (kategori terpisah) |
| Input | Satu kalimat + satu kata target (berdasarkan posisi) |
| Model utama | IndoBERT |
| Tugas | WSD, POS, lexical substitution, abstention |
| Di luar lingkup | Koreksi otomatis, generasi teks, frasa multikata (hanya analisis kesalahan) |

### 1.3 Keputusan yang wajib selesai di fase ini
- **Inventaris makna:** sumber gloss (KBBI daring/Kateglo/IndoWordNet), granularitas (2–4 makna per kata), dan **pemeriksaan lisensi/kebijakan penggunaan**.
- **Daftar 30 kata target awal** dengan makna dan contoh.
- **Rekrut annotator kedua** (dan idealnya annotator tambahan untuk LS).
- **Verifikasi teknis:** apakah `indobenchmark/indobert-base-p1` memiliki head MLM terlatih; bandingkan sekilas dengan `indolem/indobert-base-uncased`.

### 1.4 Studi literatur (lima topik)
1. Transformer dan representasi kontekstual.
2. IndoBERT dan NLP bahasa Indonesia (Koto et al., 2020; Wilie et al., 2020).
3. Word Sense Disambiguation, termasuk pendekatan gloss-based (Huang et al., 2019; Blevins & Zettlemoyer, 2020) dan WSD bahasa Indonesia (Mahendra et al., 2018).
4. Lexical substitution: LS07 (McCarthy & Navigli, 2007), Zhou et al. (2019), Arefyev et al. (2020).
5. Kalibrasi dan selective prediction (temperature scaling, risk–coverage).

> Periksa kembali setiap referensi dan nomor halaman/venue sebelum dikutip di naskah.

**Keluaran:** rumusan masalah, tujuan, batasan, RQ, kajian pustaka awal, research gap sementara, daftar 30 kata target, keputusan inventaris makna + lisensi, hasil verifikasi checkpoint.

**Milestone M1:** masalah, lingkup, dan inventaris makna disepakati pembimbing.

---

## Fase 2: Research Design (minggu 3–4)

**Tujuan:** menentukan metode dan cara pembuktiannya.

### 2.1 Pertanyaan penelitian
| Kode | Pertanyaan |
|---|---|
| RQ1 | Seberapa baik representasi kontekstual IndoBERT membedakan makna kata ambigu bahasa Indonesia, dan apakah ada perbedaan homonim vs polisemi? |
| RQ2 | Apakah informasi makna eksplisit (WSD) meningkatkan kualitas lexical substitution dibanding LS murni? |
| RQ3 | Seberapa efektif abstention terkalibrasi menurunkan kesalahan rekomendasi, pada tingkat cakupan berapa? |

### 2.2 Arsitektur konseptual
```
Kalimat + target → Preprocessing → IndoBERT
   ├─ POS (hard filter)
   ├─ WSD gloss-based
   └─ Kandidat (MLM + kamus) → Filter → Re-inflection → Ranking → Keputusan (2 jenis abstain)
Jalur A: tanpa WSD   |   Jalur B: dengan WSD   → perbandingan menjawab RQ2
```

### 2.3 Skenario eksperimen
| Kode | Metode |
|---|---|
| B1 | Kamus/IndoWordNet |
| B2 | Static embedding |
| B3 | LS kontekstual murni (Jalur A) |
| B4 | LLM zero-shot (satu model) |
| B5 | Metode LS terdahulu (BERT-LS / Arefyev et al.) |
| P | Jalur B: LS + WSD + POS + morfologi + abstention |

Ablation: hilangkan WSD, POS filter, morfologi, abstention satu per satu.

### 2.4 Pedoman anotasi v0.1 dan pilot
- Tulis pedoman untuk dua tugas: pelabelan makna (WSD) dan usulan pengganti bebas (LS07).
- **Pilot 100 kalimat** dianotasi oleh dua orang; hitung Cohen's κ awal; revisi pedoman.

### 2.5 Rencana evaluasi
- WSD: Accuracy, Macro-F1; seen vs unseen word; homonim vs polisemi.
- LS: best/oot, P@1, P@3, MRR, human evaluation.
- Abstention: coverage, selective risk, risk–coverage, ECE.
- Statistik: beberapa seed, simpangan baku, uji signifikansi bila memungkinkan.

**Keluaran:** dokumen metodologi, desain eksperimen, pedoman anotasi v0.1, hasil pilot + κ awal.

**Milestone M2:** metodologi, RQ, dan rancangan eksperimen disetujui.

---

## Fase 3: Dataset Development (minggu 4–11)

**Tujuan:** dataset tervalidasi sebagai kontribusi utama.

### 3.1 Dataset A (WSD)
- 30–50 kata × ~30–50 kalimat per kata.
- Sumber kalimat dari korpus/teks terbuka yang dapat dipertanggungjawabkan; catat sumber dan lisensi.
- Label makna mengacu pada inventaris yang dikunci di Fase 1.

### 3.2 Dataset B (Lexical Substitution)
- Annotator **mengusulkan pengganti bebas**, bukan menilai kandidat dari sistem.
- Target 3–5 annotator per item bila memungkinkan; minimal 2 pada subset untuk menghitung agreement.
- Simpan suara per substitusi:

```json
{
  "sentence": "Saya bisa menyelesaikan pekerjaan ini.",
  "target": "bisa",
  "target_sense": "mampu",
  "substitutes": [
    {"word": "mampu", "votes": 4},
    {"word": "sanggup", "votes": 3}
  ]
}
```

### 3.3 Kontrol kualitas
- Agreement WSD: Cohen's κ / Krippendorff's α, dilaporkan **per kata** dan **per kategori** (homonim/polisemi).
- Agreement LS: ukuran kesepakatan himpunan pengganti (mis. pairwise overlap/ κ pada item biner).
- Adjudikasi untuk perbedaan; catat alasan.
- Jadwal: minggu 4–5 pilot dan revisi pedoman; minggu 5–9 anotasi utama; minggu 10–11 adjudikasi dan pembersihan.

### 3.4 Pembagian dataset
- **Split A (per kalimat):** train/validation/test.
- **Split B (per kata target):** sebagian kata sepenuhnya disisihkan untuk menguji generalisasi.
- Hindari kebocoran: kalimat hampir identik atau satu sumber tidak boleh tersebar lintas split.

**Keluaran:** dataset WSD dan LS, pedoman anotasi final, laporan kualitas anotasi, split final.

**Milestone M3:** dataset tervalidasi (agreement terlapor) dan split dikunci.

---

## Fase 4: Baseline Development (minggu 8–12)

**Tujuan:** pembanding agar peningkatan terukur.

| Baseline | Implementasi |
|---|---|
| B1 | Substitusi kamus/IndoWordNet tanpa konteks |
| B2 | Kandidat berdasarkan kedekatan static embedding |
| B3 | LS kontekstual murni dengan IndoBERT MLM + ranking |
| B4 | LLM zero-shot dengan prompt tetap; catat model, versi, dan prompt |
| B5 | Metode LS terdahulu (BERT-LS atau Arefyev et al.) yang diadaptasi ke bahasa Indonesia seadanya |

- Mulai B1–B3 pada pilot sejak minggu 8 untuk deteksi dini apakah ada celah yang bisa ditutup oleh WSD.
- Evaluasi baseline hanya di validation set sampai test dibuka.

**Keluaran:** kode baseline, tabel hasil awal, catatan konfigurasi.

**Milestone M4:** baseline berjalan dan menghasilkan angka pembanding.

---

## Fase 5: Core Model Development (minggu 11–15)

**Tujuan:** komponen pemahaman bahasa.

### 5.1 Encoder dan probing (RQ1)
- Muat IndoBERT; implementasikan alignment target→subtoken dan mean pooling.
- Probing: cosine intra vs antar makna, PCA/UMAP, klasifier linear; bandingkan layer akhir vs rata-rata 4 layer terakhir; bandingkan dua checkpoint IndoBERT.

### 5.2 WSD
- **Gloss-based bi-encoder** (utama), fine-tuning pada data latih.
- **Pembanding:** prototype/kNN dan classification head tetap.
- Uji pada kata yang belum terlihat (split per kata target).
- Kalibrasi confidence dengan temperature scaling.

### 5.3 POS
- Stanza (UPOS). Ukur akurasi POS pada kalimat dataset sendiri; batas atas filter POS dilaporkan.

**Keluaran:** encoder, hasil probing, WSD, analyzer POS, evaluasi awal.

**Milestone M5:** WSD dan POS menghasilkan keluaran dan evaluasi awal.

---

## Fase 6: Lexical Substitution Engine (minggu 14–18)

**Tujuan:** substitusi kontekstual dengan Jalur A dan Jalur B.

### 6.1 Candidate generation
- Kamus/IndoWordNet + top-K MLM; tandai sumber setiap kandidat.
- Kandidat MLM tidak dianggap sinonim.

### 6.2 Filtering dan morfologi
- **POS hard filter.**
- **Filter makna** (Jalur B saja).
- **Re-inflection:** modul aturan untuk meN-, di-, -kan, -i, dan reduplikasi; kegagalan infleksi dicatat.

### 6.3 Contextual ranking
```
S(c) = α·S_ctx + β·S_sem (+ γ·S_wsd pada Jalur B)
```
- `S_ctx`: perubahan pseudo-log-likelihood setelah substitusi.
- `S_sem`: kedekatan embedding target asli vs kandidat dalam konteks.
- `S_wsd`: kecocokan dengan gloss makna terprediksi.
- Bobot via cross-validation; bandingkan dengan bobot seragam.

### 6.4 Abstention
- Dua jenis: **abstain-makna** dan **abstain-substitusi**.
- Ambang dipilih di validation; laporkan beberapa ambang.

**Keluaran:** pipeline Jalur A dan B yang berjalan end-to-end di notebook.

**Milestone M6:** substitusi dan abstention berjalan; Jalur A dan B dapat dibandingkan.

---

## Fase 7: Model Evaluation (minggu 18–21)

**Tujuan:** bukti terukur untuk RQ1–RQ3.

1. **Evaluasi WSD:** Accuracy, Macro-F1; seen/unseen; homonim vs polisemi; per kata.
2. **Evaluasi LS:** best/oot, P@1, P@3, MRR; perbandingan B1–B5 dan P pada test set yang sama.
3. **Evaluasi abstention:** coverage, selective risk, risk–coverage, ECE.
4. **Ablation:** hilangkan WSD, POS, morfologi, abstention.
5. **Human evaluation:** subset keluaran sistem dinilai manusia (kesetaraan makna, kealamian), idealnya oleh annotator berbeda dari penyusun dataset.
6. **Analisis kesalahan:** kegagalan POS, morfologi, kandidat MLM non-sinonim, ambiguitas anotasi, frasa multikata.

Jalankan dengan beberapa seed dan laporkan simpangan. **Test set dibuka sekali.**

**Keluaran:** tabel eksperimen, grafik, hasil ablation, analisis kesalahan, jawaban RQ1–RQ3.

**Milestone M7:** eksperimen utama dan ablation selesai.

---

## Fase 8: Demo Application (minggu 20–21)

**Tujuan:** sarana demonstrasi, bukan kontribusi ilmiah.

- **Streamlit atau Gradio** yang memanggil `nlp_engine` langsung.
- Panel: Analyzer, Context Inspector, Candidate Comparison, Evaluation (data statis).
- Tampilkan POS, makna, confidence, kandidat dengan skor, alasan penolakan, dan pratinjau kalimat.
- Hanya bila waktu tersisa setelah semua evaluasi: pertimbangkan FastAPI + frontend terpisah.

**Keluaran:** aplikasi demo dan petunjuk penggunaan.

**Milestone M8:** demo berjalan di mesin lokal.

---

## Fase 9: Final Validation (minggu 22)

| Pengujian | Fokus |
|---|---|
| Unit test | Modul preprocessing, alignment, morfologi, ranking |
| Integration test | Alur penuh Jalur A dan B |
| Regression test | Contoh kunci (mis. dua *bisa*) tetap benar |
| Reproduksi | Skrip yang menghasilkan ulang tabel utama dari data dan seed |
| Performance | Waktu inferensi dan memori |
| Demo check | Skenario sidang dijalankan ulang |

Jangan mengubah konfigurasi berdasarkan test set.

**Keluaran:** laporan pengujian, daftar bug, paket reproduksi.

**Milestone M9:** hasil dapat direproduksi dan demo stabil.

---

## Fase 10: Thesis Finalization (berkelanjutan, final minggu 21–24)

| Bab | Isi | Kapan mulai |
|---|---|---|
| Bab I | Latar belakang, rumusan masalah, tujuan, batasan | Minggu 1–2 |
| Bab II | Landasan teori dan penelitian terdahulu | Minggu 2–6 |
| Bab III | Metodologi, dataset, arsitektur, eksperimen | Minggu 3–8 (diperbarui saat data final) |
| Bab IV | Implementasi, hasil, analisis, ablation | Minggu 15–22 (dikerjakan seiring hasil keluar) |
| Bab V | Kesimpulan dan saran | Minggu 22–23 |

- Setiap akhir fase: tulis ringkasan hasil ke bab terkait (jangan ditumpuk di akhir).
- Dokumentasi dataset (datasheet): sumber, lisensi, proses anotasi, agreement, keterbatasan.
- Minggu 23–24: revisi pembimbing, persiapan sidang, latihan demo.

**Milestone M10:** naskah siap sidang.

---

## Timeline 24 minggu

```
Minggu          1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24
F1 Foundation   ██ ██
F2 Design             ██ ██
F3 Dataset               ██ ██ ██ ██ ██ ██ ██ ██
F4 Baseline                          ██ ██ ██ ██ ██
F5 Core model                                 ██ ██ ██ ██ ██
F6 LS engine                                        ██ ██ ██ ██ ██
F7 Evaluation                                                 ██ ██ ██ ██
F8 Demo                                                          ██ ██
F9 Validation                                                          ██
F10 Thesis      ░░ ░░ ░░ ░░ ░░ ░░ ░░ ░░ ░░ ░░ ░░ ░░ ░░ ░░ ░░ ░░ ░░ ░░ ░░ ░░ ██ ██ ██ ██
```

`░` = penulisan berjalan paralel; `█` = fokus utama fase.

Jadwal ini estimasi awal. Anotasi dan agreement adalah komponen paling berisiko molor, sehingga fase 3 diberi 8 minggu dan fase 8 sengaja pendek.

## Milestone dan kriteria selesai

| Milestone | Kriteria |
|---|---|
| M1 | Masalah, lingkup, inventaris makna, lisensi, dan daftar kata disetujui pembimbing |
| M2 | Metodologi, RQ, desain eksperimen disetujui; pilot dan κ awal tersedia |
| M3 | Dataset tervalidasi, agreement terlapor, split dikunci |
| M4 | Baseline B1–B5 berjalan di validation set |
| M5 | WSD, POS, dan probing menghasilkan keluaran dan evaluasi awal |
| M6 | Jalur A dan B berjalan end-to-end dengan abstention |
| M7 | Eksperimen utama, ablation, human evaluation, dan analisis kesalahan selesai |
| M8 | Demo berjalan |
| M9 | Hasil reproduksibel; pengujian akhir selesai |
| M10 | Naskah siap sidang |

## Risiko utama dan tindakan

| Risiko | Tanda dini | Tindakan |
|---|---|---|
| Agreement rendah | κ pilot < 0,6 | Revisi pedoman, kurangi granularitas makna, mulai dari homonim |
| Annotator tidak tersedia | Belum ada annotator di minggu 3 | Rekrut sejak minggu 1; kurangi jumlah kata |
| Head MLM tidak tersedia | Verifikasi minggu 1 gagal | Gunakan model MLM lain atau jalur kamus |
| WSD tidak membantu LS | B3 ≈ P pada pilot | Tetap valid sebagai temuan; fokus analisis dan dataset |
| Lisensi sumber bermasalah | Pemeriksaan fase 1 | Ganti sumber gloss/kalimat, dokumentasikan |
| Jadwal molor | Fase 3 melewati minggu 11 | Kurangi jumlah kata target, bukan kualitas anotasi |

## Prioritas bila waktu terbatas

1. **Kritis:** inventaris makna, pedoman anotasi, dataset dengan agreement terlapor.
2. **Kritis:** baseline dan evaluasi terkontrol (Jalur A vs B).
3. **Tinggi:** WSD gloss-based, morfologi, abstention terkalibrasi.
4. **Opsional:** B4/B5 yang lengkap, polisemi dalam jumlah besar, aplikasi di luar demo sederhana.

## Deliverables akhir

1. **Research Dataset:** WSD + lexical substitution bahasa Indonesia, dengan datasheet dan laporan agreement.
2. **BERTual NLP Engine:** pipeline Jalur A dan B, morfologi, abstention.
3. **Demo Application:** Streamlit/Gradio.
4. **Research Report:** naskah skripsi dengan hasil perbandingan baseline, ablation, dan analisis kesalahan.

**Langkah berikutnya:** selesaikan Fase 1 (30 kata target, inventaris makna, lisensi, verifikasi checkpoint, rekrut annotator), lalu konfirmasi ke pembimbing bahwa dataset diterima sebagai kontribusi utama.