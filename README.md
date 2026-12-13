# BERTual

**BERTual** is an open-licensed research framework for **Indonesian Word Sense Disambiguation (WSD)** and **Context-Aware Lexical Substitution**, comparing four pretrained Transformer backbones (`indobenchmark/indobert-base-p1`, `indolem/indobert-base-uncased`, `bert-base-multilingual-cased`, and `xlm-roberta-base`).

## Key Features
1. **Open-Licensed 100-Word Indonesian Benchmark:** **BERTual-WSD** and **BERTual-LS** cover 100 ambiguous Indonesian words (60 homonyms, 40 polysemes; 200 original paraphrased glosses; 1,805 clean in-sense sentences from Indonesian Wikipedia `CC-BY-SA-4.0` + 137 curated rare-sense sentences; 1,368 substitution items) paired with WordNet Bahasa (`MIT`) synsets.
2. **Multi-Backbone WSD & Probing (RQ1):** Position-based subtoken alignment, cosine-margin probing vs. majority-class baseline, untuned Zero-Shot Gloss matching, Prototype kNN, and a lightweight Gloss Bi-Encoder projection head with optional zero-shot routing for unseen words.
3. **Controlled Substitution Study (RQ2):** Compares *Dictionary-Only*, *Dict + Context (No-WSD)*, *Path A (MLM, No-WSD)*, *Path B (WSD-Guided Hybrid)*, ablations (*−MLM*, *−Morph*), and *Oracle-WSD*.
4. **Calibrated Two-Stage Abstention (RQ3):** Post-hoc temperature scaling with bootstrap-validated ECE and risk–coverage gating, plus an interactive Streamlit demo (`demo/app.py`).

## Repository Structure

```text
Bertual/
├── nlp_engine/               # Modular NLP engine (alignment, encoders, WSD, ranking, calibration)
│   ├── preprocessing/        # Normalization, tokenization, position -> subtoken alignment
│   ├── encoders/             # IndoBERT encoder + last4_avg pooling + MLM verification
│   ├── understanding/        # Gloss Bi-Encoder WSD & POS analyzer
│   ├── candidates/           # Sense-filtered dictionary & MLM proposal generators
│   ├── morphology/           # Rule-based Indonesian re-inflector
│   ├── ranking/              # Contextual scoring (S_ctx, S_sem, S_wsd)
│   ├── decision/             # Temperature scaling & two-stage abstention
│   └── pipeline.py           # Path A & Path B orchestration
├── research/
│   ├── dataset/              # 100-word inventory (senses.jsonl), WSD, LS, lexicon_seed.json
│   ├── evaluation/           # SemEval-2007 (best, oot) & IR (P@1, P@3, MRR) metrics
│   └── experiments/          # Reproducible scripts for RQ1, 4-backbone WSD, RQ2, and RQ3
├── colab/                    # Google Colab training & scaling notebooks
├── demo/                     # Interactive Streamlit application (app.py, styles.py)
├── model_artifacts/          # Trained model checkpoints (gitignored)
├── tests/                    # Unit tests
├── LICENSE                   # MIT License (code & original glosses)
└── requirements.txt
```

## Setup (Python 3.10+)

```powershell
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Reproducing Paper Experiments

```powershell
# 1. Train & evaluate WSD (saves model_artifacts/wsd_gloss_biencoder.pt)
python research/experiments/train_eval_wsd.py

# 2. Four-backbone comparative probing & WSD (IndoBERT-p1, IndoLEM, mBERT, XLM-R)
python research/experiments/eval_multimodel_wsd.py

# 3. RQ1 majority baseline / Mann-Whitney U & RQ3 paired bootstrap ECE
python research/experiments/eval_rq1_rq3_stats.py

# 4. RQ2 baselines (Dictionary-Only, Path A, Dict+Context, Path B, Oracle-WSD)
python research/experiments/eval_baselines_local.py
python research/experiments/eval_path_b_and_ablation.py
python research/experiments/eval_rq2_dict_context_oracle.py
```

## Running Tests & Interactive Demo

```powershell
# Unit tests
python -m unittest discover -s tests -v

# Interactive Streamlit app (requires running train_eval_wsd.py first)
python -m streamlit run demo/app.py
```

## Licensing
- **Code & original paraphrased glosses:** Licensed under the **MIT License** (see [LICENSE](LICENSE)).
- **Wikipedia-derived benchmark sentences:** Licensed under **CC-BY-SA-4.0** (Indonesian Wikipedia).
- **WordNet Bahasa synsets:** Licensed under the **MIT License**.
