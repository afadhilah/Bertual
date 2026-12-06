# Metodologi Penelitian BERTual (Fase 2 — Milestone M2)

Dokumen ini meresmikan metodologi penelitian **BERTual** (*Context-Aware Lexical Understanding and Substitution* bahasa Indonesia) yang akan menjadi dasar Bab III skripsi.

---

## 1. Pertanyaan Penelitian (Research Questions)

| Kode | Pertanyaan Penelitian | Bukti / Pengujian Utama |
|---|---|---|
| **RQ1** | Seberapa baik representasi kontekstual IndoBERT membedakan makna kata ambigu bahasa Indonesia, dan apakah ada perbedaan antara homonim dan polisemi? | Probing cosine similarity intra vs antar makna, PCA/UMAP, *linear probe*, perbandingan layer (`last` vs `last4_avg`) & dua checkpoint (`indobert-base-p1` vs `indolem/indobert-base-uncased`) |
| **RQ2** | Apakah informasi makna eksplisit (hasil WSD) meningkatkan kualitas *lexical substitution* dibanding pendekatan LS kontekstual murni? | Perbandingan terkontrol **Jalur A (B3, tanpa WSD)** vs **Jalur B (P, dengan WSD)** + baseline B1–B5 pada test set yang sama menggunakan metrik LS07 (`best`, `oot`, `P@1`, `P@3`, `MRR`) dan *human evaluation* |
| **RQ3** | Seberapa efektif *abstention* terkalibrasi dalam menurunkan kesalahan rekomendasi, dan pada tingkat cakupan (*coverage*) berapa? | Kalibrasi *temperature scaling* (ECE), dua jenis penolakan (*abstain-makna* & *abstain-substitusi*), dan analisis kurva *risk–coverage* |

---

## 2. Arsitektur Dua Jalur (Jalur A vs Jalur B)

1. **Preprocessing & Position-based Alignment:**
   - Normalisasi aman-makna + tokenisasi yang mempertahankan reduplikasi ber-tanda hubung.
   - Pemetaan `target_index` (posisi kata, bukan pencocokan string) ke rentang subtoken IndoBERT (`subtoken_span`), menangani kalimat dengan kata target berulang.
2. **Representasi Kontekstual:**
   - Encoder utama: `indobenchmark/indobert-base-p1` (terkonfirmasi tidak memiliki head MLM → khusus representasi & WSD).
   - Model MLM: `indolem/indobert-base-uncased` (terkonfirmasi memiliki head MLM terlatih → khusus generator kandidat MLM & skor `S_ctx`).
   - Vektor target: `h_target = mean(H[subtoken_span])`.
3. **Pemahaman Makna & POS (Jalur B):**
   - **WSD Gloss-Based Bi-Encoder (gaya BEM):** mencocokkan `h_target` dengan embedding *gloss* tiap makna (`g_k`) dari `senses.jsonl`. Diuji pada *seen words* (Split A) dan *unseen words* (Split B).
   - **POS (Stanza UPOS):** digunakan sebagai *hard filter* dan diuji dalam ablation karena uji awal menunjukkan bias frekuensi pada homonim lintas kelas kata (mis. *bisa* `NOUN` diprediksi `AUX`).
4. **Candidate Generation & Morphology:**
   - Gabungan kamus/WordNet Bahasa + top-K MLM (`indolem/indobert-base-uncased`), dengan penanda asal kandidat (`dictionary`, `mlm`, `both`).
   - **Re-inflection:** aturan afiksasi bahasa Indonesia (`meN-`, `di-`, `-kan`, `-i`, reduplikasi) menggunakan stemmer + pola morfologi.
5. **Contextual Ranking:**
   $$S(c) = \alpha \cdot S_{\text{ctx}} + \beta \cdot S_{\text{sem}} + \gamma \cdot S_{\text{wsd}}$$
   - **Jalur A:** $\gamma = 0$.
   - **Jalur B:** $\gamma > 0$, bobot $(\alpha, \beta, \gamma)$ dipilih via *K-fold cross-validation* pada train+val dan dibandingkan dengan bobot seragam (*uniform*).
6. **Decision Engine (2 Jenis Abstention Terkalibrasi):**
   - **Abstain-makna:** confidence WSD terkalibrasi $< \tau_{\text{sense}}$.
   - **Abstain-substitusi:** skor kandidat terbaik $< \tau_{\text{sub}}$.

---

## 3. Strategi Konstruksi & Kontrol Kualitas Dataset

- **Korpus Sumber:** Wikipedia Bahasa Indonesia (`CC-BY-SA-4.0`) dengan pengambilan maksimal 1 kalimat per artikel, filter halaman disambiguasi & entitas nama diri, deduplikasi (*Jaccard* $< 0,65$), serta pencatatan URL dan tanggal akses.
- **Anotasi Silver + Audit Test Set:** data latih dan validasi dilabeli menggunakan **LLM-assisted silver annotation** merujuk `guideline_v0.1.md` dan `senses.jsonl`, sedangkan **test set diaudit/dikoreksi langsung oleh manusia** untuk mencegah bias sirkular terhadap Baseline B4 (LLM zero-shot). Tingkat kesepakatan antara label silver dan audit manusia dilaporkan secara transparan.
