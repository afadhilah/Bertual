# Desain Eksperimen BERTual (Fase 2 — Milestone M2)

Dokumen ini merinci seluruh konfigurasi pembanding, *ablation study*, metrik evaluasi, dan aturan pencegahan kebocoran data.

---

## 1. Metode Pembanding (Baselines) vs Usulan

| Kode | Metode | Deskripsi Singkat |
|---|---|---|
| **B1** | Kamus / WordNet Bahasa | Substitusi berbasis sinonim kamus tanpa melihat konteks |
| **B2** | Static Embedding | Peringkat kandidat berdasarkan cosine similarity fastText (`cc.id.300.vec`) |
| **B3** | LS Kontekstual Murni (**Jalur A**) | Kandidat MLM (`indolem`) + kamus → ranking `α·S_ctx + β·S_sem` tanpa WSD |
| **B4** | LLM Zero-Shot | Satu model LLM modern dengan prompt tetap (catat model, versi, suhu=0, dan prompt) |
| **B5** | Metode LS Terdahulu | Adaptasi BERT-LS (Zhou et al., 2019) / Arefyev et al. (2020) pada IndoBERT MLM |
| **P** | **BERTual Penuh (Jalur B)** | LS + WSD gloss-based + POS filter + morfologi + abstention terkalibrasi |

---

## 2. Ablation Study (pada Metode Usulan P)

| Varian | Komponen yang Dihilangkan | Tujuan Analisis |
|---|---|---|
| `P - WSD` | Filter & skor makna WSD (setara Jalur A + POS/morfologi) | Mengukur kontribusi langsung WSD (RQ2) |
| `P - POS` | Hard filter POS Stanza | Mengukur dampak akurasi/bias POS tagger (termasuk efek temuan bias `AUX`) |
| `P - Morph` | Modul re-inflection morfologi | Mengukur dampak infleksi ulang bahasa Indonesia |
| `P - Abstain` | Kalibrasi & decision engine abstention | Mengukur *trade-off* selective risk vs coverage (RQ3) |

---

## 3. Metrik Evaluasi

- **WSD (BERTual-WSD):** Accuracy, Macro-F1; dilaporkan keseluruhan, **homonim vs polisemi**, dan **Split A (seen) vs Split B (unseen)**.
- **Lexical Substitution (BERTual-LS, gaya LS07):**
  - `best`: akurasi pilihan terbaik sistem berbobot suara annotator.
  - `oot` (*out-of-ten*): proporsi substitusi gold yang tertangkap di top-10 sistem.
  - `P@1`, `P@3`, `MRR` terhadap himpunan substitusi annotator.
  - **Human Evaluation (blind, 60–100 kalimat test):** skor Likert 1–5 untuk *kesetaraan makna*, *kealamian kalimat*, dan *ketepatan morfologis* oleh evaluator terpisah.
- **Abstention & Kalibrasi:** Coverage, Selective Risk, kurva *Risk–Coverage* (AURC), dan **ECE** (*Expected Calibration Error*).

---

## 4. Protokol Ketat Anti-Kebocoran & Reproduksibilitas

1. **Test set dikunci di Milestone M3** dan hanya dibuka **satu kali** pada Fase 7.
2. Seluruh pemilihan hyperparameter, bobot ranker (CV), parameter *temperature scaling*, dan ambang abstention dilakukan **hanya** pada data latih/validasi.
3. Pembagian split mencegah kebocoran: kalimat dari dokumen/artikel yang sama atau hampir identik tidak boleh tersebar lintas train/val/test.
4. Eksperimen pelatihan dijalankan dengan **3–5 random seed**, melaporkan **rata-rata ± simpangan baku** serta uji signifikansi statistik antar B3 dan P.
