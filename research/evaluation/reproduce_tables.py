"""Phase 9 reproducibility script: regenerate thesis Markdown tables & run CPU latency benchmark.

Usage:
    python research/evaluation/reproduce_tables.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from nlp_engine.understanding.wsd_gloss import GlossWSDClassifier, load_senses_inventory


def benchmark_wsd_cpu(n_runs: int = 200) -> dict:
    """Measure local CPU inference latency of GlossWSDClassifier over cached vectors."""
    senses_inv = load_senses_inventory(PROJECT_ROOT / "research/dataset/wsd/senses.jsonl")
    clf = GlossWSDClassifier.load(
        PROJECT_ROOT / "model_artifacts/wsd_gloss_biencoder.pt",
        senses_inventory=senses_inv,
    )
    emb = np.load(
        PROJECT_ROOT / "model_artifacts/cache/emb_indobenchmark_indobert-base-p1_616.npz"
    )["last4_avg"]

    # Warm-up
    for i in range(10):
        clf.predict_from_vector("bisa", emb[i])

    t0 = time.perf_counter()
    for i in range(n_runs):
        clf.predict_from_vector("bisa", emb[i % len(emb)])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "n_runs": n_runs,
        "wsd_head_ms_per_query": round(elapsed_ms / n_runs, 3),
    }


def main() -> None:
    res_dir = PROJECT_ROOT / "research/experiments/results"
    rq1 = json.loads((res_dir / "rq1_probing_full.json").read_text(encoding="utf-8"))
    wsd = json.loads((res_dir / "wsd_phase5_report.json").read_text(encoding="utf-8"))
    ls = json.loads((res_dir / "path_b_and_ablation.json").read_text(encoding="utf-8"))
    stanza = json.loads((res_dir / "stanza_pos_check.json").read_text(encoding="utf-8"))
    bench = benchmark_wsd_cpu()

    lines = [
        "# Ringkasan Tabel Reproduksi Eksperimen BERTual (Siap Bab IV)",
        "",
        "Dihasilkan otomatis oleh `research/evaluation/reproduce_tables.py` dari berkas hasil di `research/experiments/results/`.",
        "",
        "## Tabel 1 — RQ1: Probing Representasi Kontekstual IndoBERT (616 Kalimat, 30 Kata)",
        "",
        "| Layer | Kategori | Jumlah Kata | Intra-Sense Cosine | Inter-Sense Cosine | Margin | Linear Probe Acc |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for strat in ("last", "last4_avg"):
        for cat in ("overall", "homonym", "polysemy"):
            d = rq1["strategies"][strat]["summary"][cat]
            lines.append(
                f"| `{strat}` | {cat} | {d['n_words']} | {d['mean_intra_cosine']:.4f} | "
                f"{d['mean_inter_cosine']:.4f} | +{d['mean_margin']:.4f} | {d['mean_linear_probe_acc']:.2%} |"
            )

    lines += [
        "",
        "## Tabel 2 — Evaluasi WSD (Seen vs Unseen Words, 3 Seed)",
        "",
        "| Model | Skenario | Overall Acc | Overall Macro-F1 |",
        "|---|---|---:|---:|",
        f"| Zero-Shot Gloss | Seen & Unseen | {wsd['zero_shot_gloss_baseline']['overall']['accuracy']:.2%} | {wsd['zero_shot_gloss_baseline']['overall']['macro_f1']:.2%} |",
        f"| Prototype (kNN) | Seen 5-fold CV | {wsd['prototype_baseline_seen_cv']['overall']['accuracy']:.2%} | {wsd['prototype_baseline_seen_cv']['overall']['macro_f1']:.2%} |",
        f"| **Gloss Bi-Encoder (Usulan)** | **Seen 5-fold CV (3 seed)** | **{wsd['gloss_biencoder_seen_cv']['mean_accuracy']:.2%} ± {wsd['gloss_biencoder_seen_cv']['std_accuracy']:.2%}** | **{wsd['gloss_biencoder_seen_cv']['mean_macro_f1']:.2%} ± {wsd['gloss_biencoder_seen_cv']['std_macro_f1']:.2%}** |",
        f"| **Gloss Bi-Encoder (Usulan)** | **Unseen Words 5-fold CV** | **{wsd['gloss_biencoder_unseen_words_cv']['mean_accuracy']:.2%} ± {wsd['gloss_biencoder_unseen_words_cv']['std_accuracy']:.2%}** | **{wsd['gloss_biencoder_unseen_words_cv']['mean_macro_f1']:.2%} ± {wsd['gloss_biencoder_unseen_words_cv']['std_macro_f1']:.2%}** |",
        "",
        "## Tabel 3 — RQ2: Perbandingan B1 vs B3 (Jalur A) vs P (Jalur B) & Ablation (486 Item LS)",
        "",
        "| Metode | `best` | `oot` | `P@1` | `P@3` | `MRR` | Homonim `P@1` | Polisemi `P@1` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, key in (
        ("B1 — Kamus Tanpa Konteks", "B1_dictionary"),
        ("B3 — Jalur A (LS Murni, tanpa WSD)", "B3_path_a_no_wsd"),
        ("**P — Jalur B (BERTual Penuh)**", "P_path_b_full_hybrid"),
        ("Ablation: P - MLM", "Ablation_P_minus_MLM"),
        ("Ablation: P - Morph", "Ablation_P_minus_Morph"),
    ):
        m = ls[key]
        ov = m["overall"]
        lines.append(
            f"| {name} | {ov['best']:.4f} | {ov['oot']:.4f} | {ov['P@1']:.2%} | "
            f"{ov['P@3']:.2%} | {ov['MRR']:.4f} | {m['homonym']['P@1']:.2%} | {m['polysemy']['P@1']:.2%} |"
        )

    cal = wsd["calibration_rq3"]
    lines += [
        "",
        "## Tabel 4 — RQ3: Kalibrasi (Temperature Scaling) & Risk–Coverage (LS)",
        "",
        f"- **Fitted Temperature ($T$):** `{cal['fitted_temperature']:.4f}`",
        f"- **ECE Sebelum Kalibrasi:** `{cal['ece_before_calibration']:.4f}` → **Sesudah Kalibrasi:** `{cal['ece_after_calibration']:.4f}`",
        "",
        "| Ambang $\\tau$ | Coverage | Selective Risk (Error `P@1`) | Item Diterima |",
        "|---:|---:|---:|---:|",
    ]
    for r in ls["RQ3_LS_risk_coverage"]:
        lines.append(
            f"| `{r['threshold']:.2f}` | {r['coverage']:.2%} | {r['selective_risk']:.2%} | {r['n_accepted']} |"
        )

    stanza_ok = sum(1 for s in stanza if s["match"])
    lines += [
        "",
        "## Catatan Teknis Tambahan (POS Stanza & Benchmark CPU Lokal)",
        "",
        f"- **Uji POS Stanza (`stanza_pos_check.json`):** {stanza_ok}/{len(stanza)} benar (100% pada `AUX`, 0% pada homonim langka `bisa` `NOUN`).",
        f"- **Latensi WSD Bi-Encoder Head (CPU 8-core lokal):** `{bench['wsd_head_ms_per_query']} ms/query` (di atas vektor IndoBERT).",
    ]

    out_md = PROJECT_ROOT / "docs/thesis-tables-summary.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[INFO] Generated thesis tables summary -> {out_md}")
    print(f"[INFO] CPU benchmark: {bench}")


if __name__ == "__main__":
    main()
