# BERTual

**BERTual** adalah proyek penelitian skripsi untuk *Context-Aware Lexical Understanding and Substitution* bahasa Indonesia berbasis IndoBERT.

Fokus utama penelitian:
1. **Dataset Bahasa Indonesia:** dataset WSD (30–50 kata ambigu: homonim & polisemi) dan dataset *Lexical Substitution* (skema usulan bebas ala LS07) dengan kontrol kualitas dan *inter-annotator agreement* terlapor.
2. **Studi Empiris (Jalur A vs Jalur B):** menguji apakah informasi makna eksplisit (WSD) meningkatkan kualitas *lexical substitution* dibanding LS kontekstual murni.
3. **Komponen Pendukung:** filter POS (Stanza UPOS), modul morfologi (*re-inflection*), *abstention* terkalibrasi (dua jenis penolakan), dan aplikasi demo (Streamlit/Gradio).

## Struktur Direktori

```text
bertual/
├── nlp_engine/               # Mesin NLP modular (Jalur A dan Jalur B)
│   ├── preprocessing/        # Normalisasi, tokenisasi, alignment posisi -> subtoken
│   ├── encoders/             # IndoBERT encoder + pooling + verifikasi MLM
│   ├── understanding/        # WSD gloss-based & POS analyzer (Fase 5)
│   ├── candidates/           # Generator kandidat kamus & MLM
│   ├── morphology/           # Re-inflection bahasa Indonesia (Fase 6)
│   ├── ranking/              # Skor kontekstual S_ctx, S_sem, S_wsd
│   ├── decision/             # Kalibrasi & 2 jenis abstention (Fase 6)
│   └── pipeline.py           # Orkestrasi Jalur A & Jalur B
├── research/
│   ├── dataset/              # Inventaris 30 kata target, WSD, LS, splits
│   ├── annotation/           # Pedoman anotasi v0.1 & skrip agreement
│   ├── baselines/            # Baseline B1 (kamus), B2 (static), B3 (LS murni)
│   ├── experiments/          # Verifikasi checkpoint & probing RQ1
│   ├── evaluation/           # Metrik evaluasi (Fase 7)
│   └── notebooks/            # Notebook siap pakai untuk Google Colab / Kaggle
├── demo/                     # Aplikasi demo Streamlit/Gradio (Fase 8)
├── model_artifacts/          # Bobot model terlatih (diabaikan git)
├── tests/                    # Unit test lokal
├── docs/                     # Dokumentasi riset (sumber gloss & lisensi, metodologi)
├── first.md                  # Blueprint revisi
└── roadmap.md                # Roadmap pengerjaan 24 minggu
```

## Setup Lokal (Windows / Python 3.10+)

```powershell
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Menjalankan Pengujian Lokal

```powershell
python -m unittest discover -s tests -v
python research/annotation/compute_agreement.py --self-test
```

## Menjalankan Eksperimen di Google Colab / Kaggle (Mode Hybrid)

Gunakan notebook `research/notebooks/01_colab_verify_and_probe.ipynb` untuk menjalankan:
- Verifikasi head MLM `indobenchmark/indobert-base-p1` vs `indolem/indobert-base-uncased`
- Probing cepat RQ1 (cosine intra vs antar makna, PCA, linear probe)
- Uji coba awal Baseline B1 vs B3 pada data pilot
