# BERTual: Blueprint (Revisi)

**BERTual** adalah sistem *Context-Aware Lexical Understanding and Substitution* untuk bahasa Indonesia. Sistem menerima kalimat dan satu kata target, lalu (1) menentukan makna kata tersebut dari konteks, dan (2) mengusulkan kata pengganti yang mempertahankan makna kalimat, atau menolak bila tidak ada pengganti yang cukup baik.

> Catatan revisi: nama proyek tunggal **BERTual** (sebelumnya LexiContext). Kontribusi utama digeser ke **dataset** dan **studi apakah WSD membantu substitusi**. Aplikasi hanya sarana demonstrasi.

---

## 1. Gambaran produk

**Contoh ilustratif** (bukan keluaran model terlatih):

```
Kalimat : Saya bisa menyelesaikan pekerjaan ini.
Target  : bisa
Makna   : mampu (kata kerja bantu)
POS     : AUX
Saran   : 1. mampu   2. sanggup
Preview : Saya mampu menyelesaikan pekerjaan ini.
```

```
Kalimat : Ular itu memiliki bisa yang mematikan.
Target  : bisa
Makna   : racun (nomina)
Saran   : (tidak ada pengganti yang cukup meyakinkan, kata asli dipertahankan)
```

Kemampuan inti:

1. **Pemahaman makna**: membedakan makna kata ambigu berdasarkan konteks kalimat.
2. **Substitusi kontekstual**: mengusulkan pengganti yang tepat secara makna, kelas kata, dan bentuk morfologis.
3. **Abstention**: menolak memberi rekomendasi ketika keyakinan rendah.

---

## 2. Posisi penelitian dan kontribusi

| Kontribusi | Jenis | Prioritas |
|---|---|---|
| Dataset WSD bahasa Indonesia untuk kata ambigu terpilih, dengan agreement terlapor | Data | Utama |
| Dataset lexical substitution bahasa Indonesia (skema usulan bebas ala LS07) | Data | Utama |
| Studi: apakah informasi makna eksplisit (WSD) meningkatkan kualitas substitusi dibanding LS murni | Empiris | Utama |
| Modul morfologi untuk infleksi ulang kandidat | Metode | Pendukung |
| Abstention terkalibrasi dengan dua jenis penolakan | Metode | Pendukung |
| Aplikasi demo | Artefak | Pendukung |

Hal yang sengaja **tidak** diklaim: bahwa kombinasi IndoBERT + POS filter + threshold adalah terobosan metode. Nilai ilmiahnya ada pada data, perbandingan terkontrol, dan analisis.

### Pertanyaan penelitian

| Kode | Pertanyaan |
|---|---|
| RQ1 | Seberapa baik representasi kontekstual IndoBERT membedakan makna kata ambigu bahasa Indonesia, dan apakah ada perbedaan antara homonim dan polisemi? |
| RQ2 | Apakah informasi makna eksplisit (hasil WSD) meningkatkan kualitas lexical substitution dibanding pendekatan LS murni? |
| RQ3 | Seberapa efektif abstention terkalibrasi dalam menurunkan kesalahan rekomendasi, dan pada tingkat cakupan berapa? |

### Ruang lingkup

| Aspek | Batasan |
|---|---|
| Bahasa | Indonesia baku dan semi-baku (teks tertulis) |
| Kata target | 30–50 kata ambigu: mayoritas homonim, 10–15 polisemi sebagai kategori analisis terpisah |
| Input | Satu kalimat dan satu kata target |
| Kata target bukan nama diri | Ya |
| Unit substitusi | Kata tunggal; frasa multikata hanya dicatat sebagai analisis kesalahan |
| Koreksi otomatis / generatif | Di luar lingkup |

---

## 3. Arsitektur sistem

Dua jalur dijalankan berdampingan agar RQ2 dapat dijawab.

```
Kalimat + target
      │
 Preprocessing (normalisasi, tokenisasi, alignment target→subtoken)
      │
 IndoBERT Encoder ───────────────┬────────────────────────┐
      │                          │                        │
 POS (Stanza, UPOS)         WSD (gloss-based)       Candidate Generator
      │                          │                  (MLM + kamus/WordNet)
      │                          │                        │
      └──────── Hard filter ─────┴── Filter makna (Jalur B saja)
                         │
               Morphological Re-inflection
                         │
                Contextual Ranker
                         │
            Decision Engine (2 jenis abstain)
                         │
     Output: makna, POS, kandidat, skor, rekomendasi / abstain
```

- **Jalur A (LS murni):** kandidat → filter POS → infleksi → ranking kontekstual.
- **Jalur B (LS + WSD):** sama dengan A, ditambah filter dan skor kesesuaian makna dari WSD.
- Setiap modul berdiri sendiri dan diuji terpisah. Perbandingan A vs B menjawab RQ2.

---

## 4. Model dan komponen

| Komponen | Pilihan | Catatan |
|---|---|---|
| Encoder utama | `indobenchmark/indobert-base-p1` | Bandingkan dengan `indolem/indobert-base-uncased` pada tugas probing dan WSD |
| POS | Stanza Indonesian (UPOS) | Gunakan label UPOS (AUX, VERB, NOUN, ADV), bukan label buatan seperti "MODAL". Ukur akurasi POS pada kalimat dataset sendiri |
| WSD utama | Gloss-based: cocokkan embedding konteks dengan embedding definisi tiap makna | Tidak terikat kata tertentu, sehingga mampu menangani kata baru yang punya gloss |
| WSD pembanding | Prototype/kNN di atas embedding kontekstual; classification head tetap | Hanya sebagai baseline |
| Kandidat | MLM IndoBERT + kamus sinonim/IndoWordNet | **Verifikasi** apakah checkpoint yang dipakai memiliki head MLM terlatih; jika tidak, pakai model MLM lain atau jalur kamus saja |
| Morfologi | Aturan afiksasi (meN-, di-, -kan, -i, reduplikasi) + lemma/stem | Mengubah kandidat bentuk lemma menjadi bentuk yang cocok dengan kalimat |
| Ranker | Skor kontekstual (lihat §5.F) | Bobot dipilih dengan cross-validation, bukan satu validation set kecil |
| Kalibrasi | Temperature scaling | Laporkan ECE |
| Pembanding eksternal | 1 LLM (zero-shot) + 1 metode LS yang sudah ada (BERT-LS atau Arefyev et al.) | Diperlukan agar klaim peningkatan kredibel |

**Prinsip:** WSD dan substitusi adalah dua tugas berbeda dan dievaluasi terpisah. Penggabungan keduanya (Jalur B) diperlakukan sebagai hipotesis yang diuji, bukan asumsi.

---

## 5. Mekanisme NLP

### A. Preprocessing

- Normalisasi yang tidak mengubah makna (spasi, tanda baca, huruf besar awal kalimat).
- Tokenisasi tingkat kata dan tingkat subtoken.
- **Alignment target:** catat indeks kata target dan rentang subtoken IndoBERT-nya. Jika kata muncul lebih dari sekali (contoh: *bisa* ×2), pengguna memilih kemunculan mana yang dianalisis berdasarkan posisi, bukan string.

```json
{
  "sentence": "Saya bisa lari cepat karena ular itu memiliki bisa.",
  "tokens": ["Saya","bisa","lari","cepat","karena","ular","itu","memiliki","bisa"],
  "target_index": 1,
  "subtoken_span": [2, 3]
}
```

### B. Representasi kontekstual

```
H = IndoBERT(X)
h_target = mean(H[span subtoken target])
```

Gunakan strategi pooling yang konsisten. Uji juga pengambilan dari beberapa layer (layer akhir vs rata-rata 4 layer terakhir) sebagai bagian analisis RQ1.

**Probing (RQ1):** ekstrak embedding target pada kalimat dengan makna berbeda; ukur cosine similarity intra-makna vs antar-makna, visualisasikan dengan PCA/UMAP, dan laporkan separabilitas dengan klasifier linear sederhana.

### C. Word Sense Disambiguation (gloss-based)

1. Setiap makna kata punya **gloss** (definisi singkat) dari inventaris makna.
2. Encode konteks target → `h_target`. Encode tiap gloss → `g_k`.
3. Skor makna: `s_k = sim(h_target, g_k)`, dilatih dengan fine-tuning bi-encoder (gaya BEM) pada data berlabel.
4. Pilih `argmax_k`, hitung confidence terkalibrasi.

Inventaris makna dan pedoman anotasi **dikunci di Fase 1–2**, sebelum pengumpulan kalimat. Granularitas kasar (2–4 makna per kata) agar agreement anotator terjaga.

### D. Candidate generation

Sumber kandidat:

1. Kamus sinonim / IndoWordNet (lemma).
2. MLM IndoBERT: ganti target dengan `[MASK]`, ambil top-K.
3. Gabungan keduanya, dengan penanda sumber untuk analisis.

Kandidat MLM **tidak** dianggap sinonim. Kata yang cocok secara statistik belum tentu mempertahankan makna; kandidat tetap melewati ranking dan filter.

### E. Filter dan morfologi

1. **Hard filter POS:** buang kandidat dengan UPOS tidak kompatibel (bukan skor berbobot). Akurasi tagger menjadi batas atas filter ini, dan dilaporkan.
2. **Filter makna (Jalur B):** buang kandidat yang bukan pengganti untuk makna terprediksi.
3. **Re-inflection:** ubah lemma kandidat ke bentuk yang sesuai kalimat. Contoh: target *menyelesaikan* → kandidat lemma *tuntas* → *menuntaskan*. Kegagalan infleksi dicatat sebagai kategori kesalahan tersendiri.

### F. Contextual ranking

Setiap kandidat disubstitusikan ke kalimat, lalu dinilai. Definisi komponen skor:

- `S_ctx`: perubahan pseudo-log-likelihood kalimat setelah substitusi (kealamian), dinormalkan.
- `S_sem`: cosine antara `h_target` kalimat asli dan `h_cand` pada kalimat tersubstitusi (kedekatan makna kontekstual).
- `S_wsd` (Jalur B saja): kecocokan kandidat dengan gloss makna terprediksi.

```
S(c) = α·S_ctx + β·S_sem + (γ·S_wsd pada Jalur B)
```

Bobot dipilih dengan **cross-validation** pada data latih+validasi (bukan satu validation set kecil). Laporkan juga hasil dengan bobot seragam sebagai pembanding agar overfitting terlihat.

### G. Decision engine: dua jenis abstain

| Jenis | Pemicu | Tindakan |
|---|---|---|
| **Abstain-makna** | Confidence WSD rendah atau kata tidak punya inventaris makna | Tampilkan "makna tidak dikenali", tidak ada rekomendasi |
| **Abstain-substitusi** | Skor kandidat terbaik di bawah ambang | Pertahankan kata asli |

- Confidence dikalibrasi (temperature scaling), bukan softmax mentah.
- Ambang dipilih di validation set; laporkan **risk–coverage curve** dan ECE.
- Bandingkan beberapa ambang, jangan satu ambang global tanpa pengujian.

---

## 6. Dataset

### Dataset A: WSD

| Kalimat | Target | Makna |
|---|---|---|
| Saya bisa berlari cepat. | bisa | mampu |
| Ular itu memiliki bisa. | bisa | racun |
| Bulan terlihat terang malam ini. | bulan | satelit alami |
| Mereka bertemu bulan depan. | bulan | satuan waktu |

- 30–50 kata × sekitar 30–50 kalimat per kata.
- Kategori kata: **homonim** (batas makna jelas) dan **polisemi** (batas kabur); dianalisis terpisah.
- Dua pembagian: **per kalimat** (uji standar) dan **per kata target** (uji generalisasi ke kata tak terlihat).

### Dataset B: Lexical Substitution (skema LS07)

Annotator **mengusulkan pengganti secara bebas** untuk tiap kalimat-target (3–5 annotator idealnya), bukan menilai kandidat yang sudah disediakan sistem.

```json
{
  "sentence": "Saya bisa menyelesaikan pekerjaan ini.",
  "target": "bisa",
  "target_sense": "mampu",
  "substitutes": [
    {"word": "mampu", "votes": 4},
    {"word": "sanggup", "votes": 3},
    {"word": "dapat", "votes": 3}
  ]
}
```

Metrik mengikuti LS07: **best** dan **oot (out-of-ten)**, ditambah P@1/P@3 dan MRR terhadap himpunan substitusi annotator. Penilaian kandidat sistem oleh manusia dipakai sebagai evaluasi tambahan.

### Kontrol kualitas

- Pedoman anotasi tertulis, diuji pada **pilot 100 kalimat**.
- Minimal 2 annotator untuk WSD; laporkan **Cohen's κ** (atau Krippendorff's α bila >2 annotator).
- Perbedaan label diselesaikan lewat adjudikasi dan dicatat.
- Cegah kebocoran: kalimat hampir identik atau dari sumber yang sama tidak boleh tersebar lintas split.
- Sumber kalimat dan lisensinya dicatat; sumber gloss (mis. KBBI/Kateglo/IndoWordNet) diperiksa kebijakan penggunaannya sebelum dipakai.

---

## 7. Desain eksperimen

| Kode | Metode | Tujuan |
|---|---|---|
| B1 | Substitusi berbasis kamus/IndoWordNet | Dasar relasi leksikal |
| B2 | Static embedding (mis. fastText) | Tanpa konteks |
| B3 | LS kontekstual murni: IndoBERT MLM + ranking (Jalur A) | Pengaruh konteks |
| B4 | LLM zero-shot (satu model) | Pembanding modern |
| B5 | Metode LS terdahulu (BERT-LS / Arefyev et al.) | Pembanding langsung |
| **P** | **Jalur B:** LS + WSD + POS + morfologi + abstention | Metode usulan |

**Ablation** (menghilangkan satu per satu dari P): WSD, POS filter, morfologi, kalibrasi/abstention.

**Metrik:**

- WSD: Accuracy, Macro-F1, per kategori (homonim/polisemi), per kata (seen/unseen).
- Substitusi: best/oot, P@1, P@3, MRR, human evaluation (kesetaraan makna, kealamian).
- Abstention: coverage, selective risk, risk–coverage curve, ECE.
- Analisis kesalahan: kegagalan POS, kegagalan morfologi, kandidat MLM non-sinonim, ambiguitas anotasi.

**Aturan evaluasi:** semua metode diuji pada test set yang sama; konfigurasi dan ambang dipilih hanya pada data latih/validasi; test set dibuka sekali di akhir. Laporkan rata-rata dan simpangan dari beberapa seed.

---

## 8. Teknologi

| Lapisan | Pilihan |
|---|---|
| Bahasa & ML | Python 3.10–3.11, PyTorch, Hugging Face Transformers |
| POS | Stanza |
| Morfologi | Stemmer Indonesia (mis. Sastrawi atau setara) + aturan infleksi |
| Eksperimen | Jupyter Notebook; pelacakan hasil dengan CSV/JSON atau W&B |
| Training | Google Colab / Kaggle |
| Demo | **Streamlit atau Gradio** memanggil `nlp_engine` langsung |
| Penyimpanan | Berkas JSONL/CSV untuk dataset; SQLite hanya jika benar-benar dibutuhkan |

Stack Vue 3 + TypeScript + FastAPI + Docker **ditunda**: dikerjakan hanya bila waktu tersisa setelah evaluasi selesai.

---

## 9. Struktur folder

```
bertual/
├── nlp_engine/
│   ├── preprocessing/        # normalizer, tokenizer, alignment
│   ├── encoders/             # indobert_encoder.py
│   ├── understanding/        # wsd_gloss.py, wsd_baselines.py, pos_analyzer.py
│   ├── candidates/           # lexical_dictionary.py, mlm_generator.py
│   ├── morphology/           # inflector.py
│   ├── ranking/              # contextual_ranker.py, scoring.py
│   ├── decision/             # calibration.py, abstention.py
│   └── pipeline.py           # Jalur A dan Jalur B
├── research/
│   ├── dataset/              # wsd/, substitution/, splits/
│   ├── annotation/           # guidelines.md, agreement.ipynb
│   ├── baselines/
│   ├── experiments/
│   ├── evaluation/
│   └── notebooks/
├── demo/                     # app Streamlit/Gradio
├── model_artifacts/
├── tests/
├── docs/                     # methodology.md, experiment-design.md, annotation-guideline.md
└── README.md
```

---

## 10. Aplikasi demo

Satu halaman dengan empat panel:

1. **Analyzer:** input kalimat, pilih kata target (berdasarkan posisi).
2. **Context Inspector:** makna terprediksi, POS, confidence.
3. **Candidate Comparison:** kandidat dari B1, B3, dan P berdampingan, dengan skor dan alasan penolakan.
4. **Evaluation:** tabel hasil eksperimen dan risk–coverage curve (data statis dari folder `research/`).

Tampilan contoh harus selalu diberi label "ilustrasi" bila bukan keluaran model terlatih.

---

## 11. Risiko dan mitigasi

| Risiko | Dampak | Mitigasi |
|---|---|---|
| Inventaris makna tidak konsisten | Anotasi dan evaluasi tidak bermakna | Kunci inventaris dan gloss di Fase 1–2; uji pilot |
| Agreement anotator rendah (terutama polisemi) | Dataset diragukan | Mulai dari homonim; polisemi sebagai kategori terpisah; pedoman iteratif |
| Anotator sulit didapat | Dataset tertunda | Rekrut sejak minggu 1; mulai pilot kecil |
| Checkpoint tidak punya head MLM | Jalur kandidat MLM gagal | Verifikasi di minggu pertama; siapkan model MLM alternatif |
| WSD tidak meningkatkan substitusi | Hipotesis utama tidak terbukti | Tetap valid sebagai temuan; dataset dan analisis tetap menjadi kontribusi |
| Kualitas morfologi rendah | Kandidat salah bentuk | Batasi pola afiks utama; laporkan sebagai kategori kesalahan |
| Lisensi sumber gloss/kalimat | Masalah legal/etik | Cek lisensi di Fase 1; dokumentasikan sumber |
| Penjadwalan ketat | Skripsi molor | Aplikasi diperkecil; penulisan paralel sejak awal |

---

## 12. Keputusan teknis (ringkas)

| Aspek | Keputusan |
|---|---|
| Nama | BERTual |
| Kontribusi utama | Dataset WSD + LS bahasa Indonesia, studi pengaruh WSD pada LS |
| Encoder | IndoBERT Base P1 (dibandingkan dengan IndoLEM IndoBERT) |
| WSD | Gloss-based (utama); prototype/kNN dan classification head (pembanding) |
| POS | Stanza UPOS, sebagai hard filter |
| Kandidat | MLM + kamus/IndoWordNet |
| Morfologi | Modul re-inflection berbasis aturan |
| Ranking | S_ctx + S_sem (+ S_wsd), bobot via cross-validation |
| Abstention | Dua jenis, terkalibrasi, dilaporkan dengan ECE dan risk–coverage |
| Dataset LS | Skema usulan bebas ala LS07, metrik best/oot |
| Pembanding | Kamus, static embedding, LS murni, LLM, metode LS terdahulu |
| Demo | Streamlit/Gradio |
| Pelatihan | Colab / Kaggle |

---

## 13. Langkah pertama (dua minggu awal)

1. Pilih **30 kata target** awal (mayoritas homonim) dan tetapkan sumber gloss serta cek lisensinya.
2. Verifikasi checkpoint: apakah `indobert-base-p1` memuat head MLM; bandingkan sekilas dengan `indolem/indobert-base-uncased`.
3. Tulis pedoman anotasi versi 0.1 dan rekrut annotator kedua.
4. Kumpulkan dan anotasi **pilot 100 kalimat**; hitung agreement awal.
5. Probing cepat: ekstrak embedding dua *bisa* dan tunjukkan keterpisahannya (PCA + cosine). Ini bukti kelayakan pertama untuk RQ1.
6. Jalankan baseline B1–B3 pada pilot untuk melihat apakah ada celah yang dapat diperbaiki WSD.
7. Diskusikan dengan pembimbing: kontribusi dataset sebagai novelty utama dan lingkup 30–50 kata.

Keberhasilan tahap ini bukan sekadar model termuat, melainkan: (a) pedoman anotasi menghasilkan agreement yang dapat diterima, dan (b) representasi dua makna *bisa* terbukti terpisah serta dapat diklasifikasikan.