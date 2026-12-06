# Ringkasan Tabel Reproduksi Eksperimen BERTual (Siap Bab IV)

Dihasilkan otomatis oleh `research/evaluation/reproduce_tables.py` dari berkas hasil di `research/experiments/results/`.

## Tabel 1 — RQ1: Probing Representasi Kontekstual IndoBERT (616 Kalimat, 30 Kata)

| Layer | Kategori | Jumlah Kata | Intra-Sense Cosine | Inter-Sense Cosine | Margin | Linear Probe Acc |
|---|---|---:|---:|---:|---:|---:|
| `last` | overall | 100 | 0.5808 | 0.3864 | +0.1944 | 93.11% |
| `last` | homonym | 60 | 0.5800 | 0.3668 | +0.2132 | 95.43% |
| `last` | polysemy | 40 | 0.5819 | 0.4158 | +0.1661 | 89.31% |
| `last4_avg` | overall | 100 | 0.5993 | 0.4060 | +0.1933 | 93.14% |
| `last4_avg` | homonym | 60 | 0.5972 | 0.3838 | +0.2133 | 94.83% |
| `last4_avg` | polysemy | 40 | 0.6026 | 0.4391 | +0.1634 | 90.36% |

## Tabel 2 — Evaluasi WSD (Seen vs Unseen Words, 3 Seed)

| Model | Skenario | Overall Acc | Overall Macro-F1 |
|---|---|---:|---:|
| Zero-Shot Gloss | Seen & Unseen | 92.24% | 86.04% |
| Prototype (kNN) | Seen 5-fold CV | 94.96% | 87.16% |
| **Gloss Bi-Encoder (Usulan)** | **Seen 5-fold CV (3 seed)** | **96.01% ± 0.34%** | **90.87% ± 0.83%** |
| **Gloss Bi-Encoder (Usulan)** | **Unseen Words 5-fold CV** | **86.70% ± 1.34%** | **79.60% ± 1.75%** |

## Tabel 3 — RQ2: Perbandingan B1 vs B3 (Jalur A) vs P (Jalur B) & Ablation (486 Item LS)

| Metode | `best` | `oot` | `P@1` | `P@3` | `MRR` | Homonim `P@1` | Polisemi `P@1` |
|---|---:|---:|---:|---:|---:|---:|---:|
| B1 — Kamus Tanpa Konteks | 0.2738 | 0.6976 | 48.03% | 67.98% | 0.6109 | 44.95% | 53.25% |
| B3 — Jalur A (LS Murni, tanpa WSD) | 0.1128 | 0.3576 | 19.52% | 34.21% | 0.2871 | 20.67% | 17.55% |
| **P — Jalur B (BERTual Penuh)** | 0.3812 | 0.7645 | 66.30% | 87.06% | 0.7692 | 64.46% | 69.43% |
| Ablation: P - MLM | 0.3812 | 0.6925 | 66.30% | 86.62% | 0.7596 | 64.46% | 69.43% |
| Ablation: P - Morph | 0.3812 | 0.7649 | 66.30% | 87.06% | 0.7692 | 64.46% | 69.43% |

## Tabel 4 — RQ3: Kalibrasi (Temperature Scaling) & Risk–Coverage (LS)

- **Fitted Temperature ($T$):** `2.0552`
- **ECE Sebelum Kalibrasi:** `0.0289` → **Sesudah Kalibrasi:** `0.0147`

| Ambang $\tau$ | Coverage | Selective Risk (Error `P@1`) | Item Diterima |
|---:|---:|---:|---:|
| `0.00` | 100.00% | 33.70% | 1368 |
| `0.40` | 100.00% | 33.70% | 1368 |
| `0.50` | 99.71% | 33.65% | 1364 |
| `0.60` | 99.49% | 33.50% | 1361 |
| `0.70` | 82.97% | 30.40% | 1135 |
| `0.75` | 66.59% | 26.02% | 911 |
| `0.80` | 46.56% | 19.62% | 637 |
| `0.85` | 29.31% | 13.97% | 401 |

## Catatan Teknis Tambahan (POS Stanza & Benchmark CPU Lokal)

- **Uji POS Stanza (`stanza_pos_check.json`):** 4/6 benar (100% pada `AUX`, 0% pada homonim langka `bisa` `NOUN`).
- **Latensi WSD Bi-Encoder Head (CPU 8-core lokal):** `2.374 ms/query` (di atas vektor IndoBERT).
