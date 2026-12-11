"""BERTual 4-Page Interactive Demo (Streamlit).

Pages:
  01 — Analyzer            : chat-style workflow — input sentence, pick target by position, get sense & substitution.
  02 — Context Inspector   : target word, context window, UPOS tagging highlight, sense interpretation.
  03 — Candidate Comparison: score matrix of Dictionary (B1), pure LS (B3) and BERTual (P).
  04 — Research Evaluation : Accuracy, Macro-F1, P@K, MRR, ECE, coverage, selective risk.

Run locally:
    streamlit run demo/app.py
"""

from __future__ import annotations

import html
import json
from pathlib import Path
import sys
from typing import Dict, List, Optional

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from demo2 import styles as ui
from nlp_engine.candidates.lexical_dictionary import LexicalDictionary
from nlp_engine.encoders.indobert_encoder import (
    DEFAULT_INDOBERT_MODEL,
    FALLBACK_MLM_MODEL,
    IndoBERTEncoder,
)
from nlp_engine.morphology.inflector import IndonesianInflector
from nlp_engine.morphology.mwe_substitutor import IndonesianMWESubstitutor
from nlp_engine.preprocessing.normalizer import normalize_text
from nlp_engine.preprocessing.tokenizer import tokenize_words
from nlp_engine.understanding.pos_analyzer import StanzaPOSAnalyzer
from nlp_engine.understanding.wsd_gloss import (
    GlossWSDClassifier,
    encode_gloss_inventory,
    load_senses_inventory,
)
from research.baselines.b1_dictionary import DictionaryBaselineB1
from research.experiments.eval_baselines_local import run_fast_b3_single
from research.experiments.eval_path_b_and_ablation import evaluate_path_b_variants_single

st.set_page_config(
    page_title="BERTual — Lexical Understanding & Substitution",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(ui.APP_CSS, unsafe_allow_html=True)

# =============================================================================
# CONSTANTS
# =============================================================================
PAGES = [
    "Analyzer",
    "Context Inspector",
    "Candidate Comparison",
    "Research Evaluation",
]

PRESET_IDEAS = [
    ("Kata ganda: bisa ×2", "Saya bisa lari cepat karena ular itu memiliki bisa."),
    ("Homonim: bisa (mampu)", "Saya bisa menyelesaikan pekerjaan ini sebelum sore."),
    ("Homonim: bisa (racun)", "Ular kobra itu memiliki bisa yang sangat mematikan."),
    ("Homonim: rapat (sidang)", "Semua kepala divisi hadir dalam rapat anggaran pagi ini."),
    ("Homonim: rapat (padat)", "Pastikan pintu gerbang sudah tertutup rapat sebelum tidur."),
    ("Polisemi: bunga (bank)", "Bank menawarkan kredit usaha rakyat dengan bunga yang rendah."),
    ("Polisemi: bunga (tumbuhan)", "Bunga melati di teras rumah mengeluarkan aroma yang lembut."),
    ("Homonim: apel (upacara)", "Seluruh pegawai negeri sipil wajib mengikuti apel pagi di halaman kantor."),
]

UPOS_DESCRIPTIONS = {
    "NOUN": "Nomina",
    "VERB": "Verba",
    "AUX": "Auksilier",
    "ADJ": "Adjektiva",
    "ADV": "Adverbia",
    "ADP": "Adposisi",
    "PRON": "Pronomina",
    "DET": "Determiner",
    "CCONJ": "Konj. koordinatif",
    "SCONJ": "Konj. subordinatif",
    "NUM": "Numeralia",
    "PROPN": "Nama diri",
    "PUNCT": "Tanda baca",
}

RESULTS_DIR = "research/experiments/results"


# =============================================================================
# SMALL UI HELPERS
# =============================================================================
def md(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def card(key: str):
    """White dashboard card. CSS targets keys starting with `card-`."""
    try:
        return st.container(key=f"card-{key}")
    except TypeError:  # very old Streamlit without `key=` on containers
        return st.container()


def keyed_container(key: str):
    try:
        return st.container(key=key)
    except TypeError:
        return st.container()


def show_df(df: pd.DataFrame, **kwargs) -> None:
    """st.dataframe at full width on both old (`use_container_width`) and new (`width`) Streamlit."""
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kwargs)
    except Exception:
        st.dataframe(df, use_container_width=True, hide_index=True, **kwargs)


def show_chart(chart, fallback) -> None:
    if chart is None:
        fallback()
        return
    try:
        st.altair_chart(chart, theme=None)
    except Exception:
        fallback()


def pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:.{digits}f}%"


# =============================================================================
# MODEL LOADING & ANALYSIS PIPELINE (logic unchanged)
# =============================================================================
@st.cache_resource(show_spinner="Memuat model IndoBERT & WSD Bi-Encoder terkalibrasi...")
def load_core_models():
    senses_path = PROJECT_ROOT / "research/dataset/wsd/senses.jsonl"
    lexicon_path = PROJECT_ROOT / "research/dataset/lexicon_seed.json"
    wsd_ckpt = PROJECT_ROOT / "model_artifacts/wsd_gloss_biencoder.pt"

    senses_inv = load_senses_inventory(senses_path)
    dictionary = LexicalDictionary.from_json(lexicon_path)
    b1 = DictionaryBaselineB1(dictionary)
    inflector = IndonesianInflector()

    wsd_encoder = IndoBERTEncoder(model_name=DEFAULT_INDOBERT_MODEL, load_mlm=False)
    mlm_encoder = IndoBERTEncoder(model_name=FALLBACK_MLM_MODEL, load_mlm=True)
    wsd_clf = GlossWSDClassifier.load(wsd_ckpt, senses_inventory=senses_inv, encoder=wsd_encoder)

    return {
        "senses_inv": senses_inv,
        "dictionary": dictionary,
        "b1": b1,
        "inflector": inflector,
        "wsd_encoder": wsd_encoder,
        "mlm_encoder": mlm_encoder,
        "wsd_clf": wsd_clf,
    }


@st.cache_resource(show_spinner="Memuat Stanza Indonesian UPOS Tagger...")
def load_stanza_pos() -> Optional[StanzaPOSAnalyzer]:
    try:
        analyzer = StanzaPOSAnalyzer(lang="id")
        analyzer.tag_tokens(["Saya", "bisa", "."])
        return analyzer
    except Exception:
        return None


def load_json_if_exists(rel_path: str) -> Optional[dict]:
    p = PROJECT_ROOT / rel_path
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


@st.cache_resource(show_spinner="Memuat kamus terbuka (Wiktionary ID + WordNet Bahasa)...")
def load_open_lexicon() -> dict:
    """Load open-licensed Wiktionary ID (5,854 ambiguous words) + WordNet Bahasa (18,265 synonyms)."""
    open_senses_path = PROJECT_ROOT / "research/dataset/external/open_ambiguous_senses.jsonl"
    open_syns_path = PROJECT_ROOT / "research/dataset/external/open_synonyms_merged.json"

    open_senses: Dict[str, List[dict]] = {}
    if open_senses_path.exists():
        for line in open_senses_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            senses = []
            for s in rec.get("senses", []):
                senses.append(
                    {
                        "sense_id": s["sense_id"],
                        "label": f"makna_{s['sense_id'].split('_')[-1]}",
                        "upos": s.get("upos", "X"),
                        "gloss": s["gloss"],
                    }
                )
            if len(senses) >= 2:
                open_senses[rec["target"].lower()] = senses

    open_syns: Dict[str, List[str]] = {}
    if open_syns_path.exists():
        data = json.loads(open_syns_path.read_text(encoding="utf-8"))
        open_syns = data.get("synonyms", {})

    return {"open_senses": open_senses, "open_syns": open_syns}


_ID_STOPWORDS = {
    "yang", "dari", "pada", "untuk", "dengan", "oleh", "atau", "akan", "juga",
    "sudah", "karena", "agar", "dalam", "telah", "para", "saat", "ketika",
    "sebuah", "sangat", "lebih", "tidak", "bukan", "sebagai", "adalah", "merupakan",
    "saya", "kami", "kita", "mereka", "anda", "kamu", "itu", "ini", "tersebut",
    "hingga", "sampai", "lagi", "masih", "dapat", "harus", "ingin", "mau", "pula",
    "satu", "dua", "tiga", "empat", "lima", "enam", "tujuh", "delapan", "sembilan",
    "sepuluh", "sebelas", "puluh", "ratus", "ribu", "juta", "pertama", "kedua", "ketiga",
}


def run_full_analysis(
    sentence: str,
    target_index: int,
    tau_sense: float,
    tau_sub: float,
    use_stanza: bool = True,
    use_open_fallback: bool = True,
    precomputed_pos_tags: Optional[List[str]] = None,
    compute_b3: bool = True,
) -> dict:
    """Run WSD, B1, optional B3 (Path A), P (Path B), and optional Stanza POS."""
    res = load_core_models()
    wsd_enc = res["wsd_encoder"]
    mlm_enc = res["mlm_encoder"]
    wsd_clf = res["wsd_clf"]
    dictionary = res["dictionary"]
    b1 = res["b1"]
    inflector = res["inflector"]
    core_senses_inv = res["senses_inv"]

    norm_sent = normalize_text(sentence)
    tokens = tokenize_words(norm_sent)
    target_word = tokens[target_index]
    t_low = target_word.lower()

    inventory_source = "Core 100"
    active_dictionary = dictionary
    active_b1 = b1

    if t_low in core_senses_inv:
        all_senses = core_senses_inv[t_low]
    elif use_open_fallback:
        open_lex = load_open_lexicon()
        open_senses = open_lex["open_senses"]
        open_syns = open_lex["open_syns"]
        if t_low in open_senses:
            inventory_source = "Zero-Shot (Wiktionary + WordNet)"
            all_senses = open_senses[t_low]
            # On-the-fly gloss encoding (cached inside wsd_clf.gloss_vectors)
            if t_low not in wsd_clf.senses_inventory:
                wsd_clf.senses_inventory[t_low] = all_senses
            missing_senses = [s for s in all_senses if s["sense_id"] not in wsd_clf.gloss_vectors]
            if missing_senses:
                new_vecs = encode_gloss_inventory(
                    wsd_enc, {t_low: missing_senses}, layer_strategy=wsd_clf.layer_strategy
                )
                wsd_clf.gloss_vectors.update(new_vecs)
            # Provide WordNet Bahasa synonyms for open words
            if t_low in open_syns:
                syn_list = open_syns[t_low]
                active_dictionary = LexicalDictionary(
                    {t_low: {s["sense_id"]: syn_list for s in all_senses}}
                )
                active_b1 = DictionaryBaselineB1(active_dictionary)
        else:
            all_senses = []
    else:
        all_senses = []

    aligned = wsd_enc.align(norm_sent, target_index, expected_target_word=target_word)
    wsd_pred = wsd_clf.predict(aligned) if all_senses else wsd_clf.predict_from_vector("__oov__", wsd_enc.encode_target(aligned))

    sense_info = None
    if wsd_pred.sense_id:
        for s in all_senses:
            if s["sense_id"] == wsd_pred.sense_id:
                sense_info = s
                break

    # Optional Stanza POS tagging (reuse precomputed tags so Stanza runs only ONCE per paragraph!)
    pos_tags: Optional[List[str]] = precomputed_pos_tags
    stanza_target_upos: Optional[str] = None
    if pos_tags is None and use_stanza:
        stanza_tagger = load_stanza_pos()
        if stanza_tagger is not None:
            try:
                pos_tags = stanza_tagger.tag_tokens(tokens)
            except Exception:
                pos_tags = None
    if pos_tags is not None and 0 <= target_index < len(pos_tags):
        stanza_target_upos = pos_tags[target_index]

    # B1 (Dictionary) — display scores are rank-based (1.0, 0.9, ...), not model probabilities
    b1_cands = [c.word.lower() for c in active_b1.predict(target_word, top_k=10)]
    b1_scores = {w: round(1.0 - (i * 0.1), 3) for i, w in enumerate(b1_cands)}

    # B3 (Path A) — computed lazily on Page 03 to keep multi-word paragraph analysis fast on CPU
    if compute_b3:
        b3_cands = run_fast_b3_single(mlm_enc, active_dictionary, norm_sent, target_index, target_word)[:10]
        b3_scores = {w: round(max(0.15, 0.92 - (i * 0.08)), 3) for i, w in enumerate(b3_cands)}
    else:
        b3_cands = []
        b3_scores = {}

    # P (Path B: BERTual full)
    abstain_type = "none"
    abstain_reason = ""
    p_cands: List[str] = []
    p_scores: Dict[str, float] = {}
    best_score = 0.0
    recommendation = None

    mwe_sub = IndonesianMWESubstitutor()
    mwe_suggestions = [
        {
            "span_start": s.span_start,
            "span_end": s.span_end,
            "original_phrase": s.original_phrase,
            "replacement": s.replacement,
            "rule_name": s.rule_name,
        }
        for s in mwe_sub.suggest(tokens, target_index, wsd_pred.sense_id)
    ]

    sense_set = (
        {c.word.lower() for c in active_dictionary.get_candidates(target_word, sense_id=wsd_pred.sense_id)}
        if wsd_pred.sense_id
        else set()
    )

    n_senses = max(2, len(all_senses))
    effective_tau = tau_sense * (2.0 / n_senses)
    sorted_probs = sorted(wsd_pred.sense_scores.values(), reverse=True) if wsd_pred.sense_scores else []
    sense_margin = (sorted_probs[0] - sorted_probs[1]) if len(sorted_probs) >= 2 else 1.0

    if wsd_pred.sense_id is None:
        abstain_type = "sense"
        abstain_reason = f"Kata '{target_word}' berada di luar inventaris makna (Abstain-makna)."
    elif wsd_pred.confidence < effective_tau or sense_margin < 0.04:
        abstain_type = "sense"
        abstain_reason = (
            f"Confidence WSD ({wsd_pred.confidence:.1%}, {n_senses} makna) < ambang efektif ({effective_tau:.0%}) "
            f"atau selisih makna terlalu tipis ({sense_margin:.1%}). Konteks dinilai ambigu (Abstain-makna)."
        )
    else:
        is_core = inventory_source == "Core 100"
        use_wsd_bonus = is_core and bool(sense_set)
        if use_wsd_bonus:
            p_cands_raw, _, _, best_score = evaluate_path_b_variants_single(
                mlm_enc,
                active_dictionary,
                inflector,
                norm_sent,
                target_index,
                target_word,
                predicted_sense=wsd_pred.sense_id,
                alpha=0.25,
                beta=0.25,
                gamma=0.50,
                top_k_mlm=0,
            )
            p_cands = [w for w in p_cands_raw if w.lower() in sense_set][:6]
        else:
            # Never show raw MLM filler words (like berlatih -> batu, dinding) when per-sense dict is empty!
            # Instead, fall back strictly to verified WordNet Bahasa synonyms filtered by contextual cosine.
            open_syns = load_open_lexicon()["open_syns"]
            wn_raw = [
                w for w in open_syns.get(target_word.lower(), [])
                if w.lower() != target_word.lower() and w.lower() not in _ID_STOPWORDS and len(w) >= 3
            ]
            p_cands, best_score = _rank_wordnet_by_context_cosine(
                mlm_enc, norm_sent, tokens, target_index, wn_raw, min_cos=0.68, max_drop=0.09
            )

        p_scores = {w: round(max(0.1, best_score - (i * 0.07)), 3) for i, w in enumerate(p_cands)}
        if mwe_suggestions:
            recommendation = mwe_suggestions[0]["replacement"]
            best_score = max(best_score, 0.85)
        elif not p_cands or best_score < tau_sub:
            abstain_type = "substitution"
            abstain_reason = (
                "Tidak ditemukan sinonim kamus yang cukup kuat sesuai konteks "
                f"(skor {best_score:.2f} < τ_sub {tau_sub:.2f}). Kata asli dipertahankan."
            )
        else:
            recommendation = p_cands[0]

    sense_dict_words = sense_set

    return {
        "sentence": norm_sent,
        "tokens": tokens,
        "target_index": target_index,
        "target_word": target_word,
        "inventory_source": inventory_source,
        "mwe_suggestions": mwe_suggestions,
        "subtokens": aligned.subtokens,
        "subtoken_span": aligned.subtoken_span,
        "wsd_sense_id": wsd_pred.sense_id,
        "wsd_confidence": wsd_pred.confidence,
        "wsd_sense_scores": wsd_pred.sense_scores,
        "sense_info": sense_info,
        "all_senses": all_senses,
        "pos_tags": pos_tags,
        "stanza_target_upos": stanza_target_upos,
        "b1_cands": b1_cands,
        "b1_scores": b1_scores,
        "b3_cands": b3_cands,
        "b3_scores": b3_scores,
        "p_cands": p_cands,
        "p_scores": p_scores,
        "sense_dict_words": sense_dict_words,
        "best_score": best_score,
        "recommendation": recommendation,
        "abstain_type": abstain_type,
        "abstain_reason": abstain_reason,
        "tau_sense": tau_sense,
        "tau_sub": tau_sub,
    }


def _build_clean_word_labels(
    analyses: Dict[int, dict],
    indices: List[int],
) -> Dict[int, str]:
    """Build clean human-readable pill labels (without token index numbers)."""
    raw_labels: Dict[int, str] = {}
    for i in indices:
        item = analyses[i]
        word = item["target_word"]
        if item.get("is_general"):
            sub = "sinonim"
        elif item.get("abstain_type") != "none":
            sub = f"abstain ({item['abstain_type']})"
        elif item.get("sense_info"):
            sub = item["sense_info"]["label"].replace("_", " ")
        else:
            sub = "OOV"
        raw_labels[i] = f"{word} · {sub}"

    # If duplicate (word, sub) occurs, disambiguate with a nearby context word (still no numbers)
    counts: Dict[str, int] = {}
    for lbl in raw_labels.values():
        counts[lbl] = counts.get(lbl, 0) + 1

    final_labels: Dict[int, str] = {}
    for i in indices:
        lbl = raw_labels[i]
        if counts[lbl] > 1:
            toks = analyses[i].get("tokens", [])
            ctx = toks[i + 1] if i + 1 < len(toks) else (toks[i - 1] if i > 0 else "")
            if ctx:
                lbl = f"{lbl} ({ctx})"
        final_labels[i] = lbl
    return final_labels


def render_word_pills_selector(
    analyses: Dict[int, dict],
    indices: List[int],
    cur_idx: int,
    key: str,
    label: str = "Pilih kata fokus",
) -> int:
    """Render sleek pill chips (no raw index numbers) to pick the focused word."""
    if cur_idx not in indices:
        cur_idx = indices[0]
    if len(indices) <= 1:
        return indices[0]

    labels = _build_clean_word_labels(analyses, indices)
    if hasattr(st, "pills"):
        chosen = st.pills(
            label,
            options=indices,
            default=cur_idx,
            format_func=lambda i: labels[i],
            selection_mode="single",
            key=key,
        )
        return chosen if chosen is not None else cur_idx

    if hasattr(st, "segmented_control"):
        chosen = st.segmented_control(
            label,
            options=indices,
            default=cur_idx,
            format_func=lambda i: labels[i],
            selection_mode="single",
            key=key,
        )
        return chosen if chosen is not None else cur_idx

    return st.selectbox(
        label,
        options=indices,
        index=indices.index(cur_idx),
        format_func=lambda i: labels[i],
        key=key,
    )


def ensure_analysis(settings: dict, key_prefix: str = "page") -> dict:
    """Return the focused analysis (with clean pill selector when >1 word was detected)."""
    multi = st.session_state.get("multi_analysis") or {}
    analyses: Dict[int, dict] = multi.get("analyses") or st.session_state.get("last_analyses") or {}
    detected: List[int] = multi.get("detected_indices") or sorted(analyses.keys())
    if analyses and detected:
        cur_idx = st.session_state.get("focused_idx", detected[0])
        selected_idx = render_word_pills_selector(
            analyses,
            detected,
            cur_idx,
            key=f"{key_prefix}_word_pills",
            label="Pilih kata fokus:",
        )
        st.session_state["focused_idx"] = selected_idx
        st.session_state["last_analysis"] = analyses[selected_idx]
        return analyses[selected_idx]

    analysis = st.session_state.get("last_analysis")
    if analysis:
        return analysis

    with card("empty"):
        md(ui.empty_state("Belum ada kalimat yang dianalisis. Jalankan analisis di halaman 01 — Analyzer."))
        if st.button("Analisis kalimat contoh sekarang", type="primary", key=f"{key_prefix}_run_default"):
            with st.spinner("Menganalisis kalimat contoh..."):
                st.session_state["last_analysis"] = run_full_analysis(
                    PRESET_IDEAS[0][1], 1, settings["tau_sense"], settings["tau_sub"], settings["use_stanza"]
                )
            st.rerun()
    st.stop()


# =============================================================================
# SIDEBAR
# =============================================================================
def render_sidebar() -> dict:
    nav_icons = {
        PAGES[0]: "✦  Analyzer",
        PAGES[1]: "◎  Context Inspector",
        PAGES[2]: "⇄  Candidate Comparison",
        PAGES[3]: "▤  Research Evaluation",
    }
    with st.sidebar:
        md(ui.sidebar_brand("BERTual", "Context-Aware Lexical Understanding & Substitution"))

        md(ui.side_label("Navigasi"))
        page = st.radio(
            "Navigasi halaman",
            PAGES,
            format_func=lambda p: nav_icons.get(p, p),
            key="nav",
            label_visibility="collapsed",
        )

        md('<hr class="side-divider"/>')
        md(ui.side_label("Pengaturan"))
        use_stanza = st.toggle("Stanza POS tagging", value=True)
        use_open_fallback = st.toggle(
            "Zero-shot terbuka (Wiktionary)",
            value=True,
            help="Memperluas deteksi di luar inventaris inti menggunakan 5.854 kata ambigu Wiktionary ID & 5.515 sinonim terverifikasi WordNet Bahasa.",
        )

        with st.expander("Ambang Abstention (RQ3)", expanded=False):
            tau_sense = st.slider("τ_sense — abstain makna", 0.0, 0.98, 0.45, 0.05)
            tau_sub = st.slider("τ_sub — abstain substitusi", 0.0, 0.95, 0.50, 0.05)


        n_core = 22.854
        with st.expander("Info Model & Inventaris", expanded=False):
            md(
                ui.h(
                    f'<div class="side-note">'
                    f'WSD: <code>{html.escape(DEFAULT_INDOBERT_MODEL)}</code><br/>'
                    f'MLM: <code>{html.escape(FALLBACK_MLM_MODEL)}</code><br/>'
                    f"Inventaris inti: <b>{n_core:,} kata</b> (terlatih)<br/>"
                    "Fallback: 5.854 Wiktionary + 5.515 WordNet</div>"
                )
            )
    return {
        "page": page,
        "tau_sense": tau_sense,
        "tau_sub": tau_sub,
        "use_stanza": use_stanza,
        "use_open_fallback": use_open_fallback,
    }


# =============================================================================
# PAGE 01 — ANALYZER (single sentence input + multi-word interactive highlight)
# =============================================================================
def _rank_wordnet_by_context_cosine(
    mlm_enc: IndoBERTEncoder,
    sentence: str,
    tokens: List[str],
    target_index: int,
    raw_syns: List[str],
    min_cos: float = 0.65,
    max_drop: float = 0.09,
) -> Tuple[List[str], float]:
    """Rank verified WordNet synonyms by true IndoBERT contextual cosine S_sem and drop unrelated senses."""
    if not raw_syns:
        return [], 0.0
    import torch
    from nlp_engine.ranking.scoring import cosine_similarity

    target_word = tokens[target_index]
    cands = [w for w in raw_syns[:20] if " " not in w and w.lower() != target_word.lower()]
    if not cands:
        return [], 0.0

    aligned = mlm_enc.align(sentence, target_index, expected_target_word=target_word)
    h_orig = mlm_enc.encode_target(aligned, layer_strategy="last")

    sub_sents: List[str] = []
    sub_spans: List[Tuple[int, int]] = []
    valid_cands: List[str] = []
    for w in cands:
        sub_toks = list(aligned.tokens)
        sub_toks[aligned.target_index] = w
        sub_sent = " ".join(sub_toks)
        try:
            sub_al = mlm_enc.align(sub_sent, aligned.target_index, expected_target_word=w)
        except Exception:
            continue
        sub_sents.append(sub_al.normalized_sentence)
        sub_spans.append(sub_al.subtoken_span)
        valid_cands.append(w)

    if not valid_cands:
        return [], 0.0

    batch_enc = mlm_enc.tokenizer(
        sub_sents, return_tensors="pt", padding=True, truncation=True, max_length=256
    ).to(mlm_enc.device)
    with torch.no_grad():
        hidden = mlm_enc.encoder(**batch_enc).last_hidden_state

    scored: List[Tuple[str, float]] = []
    seq_len = int(hidden.shape[1])
    for bi, (w, (s, e)) in enumerate(zip(valid_cands, sub_spans)):
        if s >= seq_len:
            continue
        vec = hidden[bi, s : min(e, seq_len)].mean(dim=0).cpu().numpy()
        sim = float(cosine_similarity(h_orig, vec))
        scored.append((w, sim))

    if not scored:
        return [], 0.0
    scored.sort(key=lambda x: x[1], reverse=True)
    best_sim = scored[0][1]
    if best_sim < min_cos:
        return [], round(best_sim, 3)

    # Strict relative margin cutoff: drops unrelated homograph synsets (e.g., pohon -> doa/memohon)
    kept = [w for w, sim in scored if sim >= min_cos and sim >= (best_sim - max_drop)][:5]
    return kept, round(best_sim, 3)


def analyze_general_word_synonyms(
    sentence: str,
    tokens: List[str],
    target_index: int,
    tau_sub: float,
) -> Optional[dict]:
    """Rank verified WordNet Bahasa ('Y') synonyms for a general content word using strict contextual cosine."""
    target_word = tokens[target_index]
    t_low = target_word.lower()
    open_syns = load_open_lexicon()["open_syns"]
    raw_syns = [
        w for w in open_syns.get(t_low, [])
        if w.lower() != t_low and w.lower() not in _ID_STOPWORDS and len(w) >= 3
    ]
    if not raw_syns:
        return None

    res = load_core_models()
    ranked_words, best_score = _rank_wordnet_by_context_cosine(
        res["mlm_encoder"], sentence, tokens, target_index, raw_syns, min_cos=0.65, max_drop=0.09
    )
    if not ranked_words or best_score < 0.65:
        return None

    return {
        "sentence": sentence,
        "tokens": tokens,
        "target_index": target_index,
        "target_word": target_word,
        "inventory_source": "Sinonim Kontekstual (Umum)",
        "is_general": True,
        "wsd_sense_id": None,
        "wsd_confidence": best_score,
        "wsd_sense_scores": {},
        "sense_info": {
            "sense_id": "umum",
            "label": "sinonim_umum",
            "upos": "UMUM",
            "gloss": "Kata umum (non-ambigu)",
        },
        "all_senses": [],
        "pos_tags": None,
        "stanza_target_upos": None,
        "b1_cands": raw_syns[:10],
        "b1_scores": {w: round(1.0 - (i * 0.1), 3) for i, w in enumerate(raw_syns[:10])},
        "b3_cands": ranked_words,
        "b3_scores": {w: round(max(0.2, best_score - (i * 0.08)), 3) for i, w in enumerate(ranked_words)},
        "p_cands": ranked_words,
        "p_scores": {w: round(max(0.2, best_score - (i * 0.08)), 3) for i, w in enumerate(ranked_words)},
        "sense_dict_words": set(ranked_words),
        "best_score": best_score,
        "recommendation": ranked_words[0] if best_score >= tau_sub * 0.6 else None,
        "abstain_type": "none",
        "abstain_reason": "",
    }


def analyze_sentence_all_targets(
    sentence: str,
    tau_sense: float,
    tau_sub: float,
    use_stanza: bool,
    use_open_fallback: bool = True,
) -> dict:
    """Analyze ALL Core 30 ambiguous words (Path B + WSD) AND clickable general words (WordNet + IndoBERT context)."""
    core_inv = load_senses_inventory(PROJECT_ROOT / "research/dataset/wsd/senses.jsonl")
    norm_sent = normalize_text(sentence)
    tokens = tokenize_words(norm_sent)
    word_indices = [i for i, t in enumerate(tokens) if any(ch.isalnum() for ch in t)]

    # Skip pure Indonesian function words, conjunctions & basic numerals so they are not highlighted as ambiguous
    _ui_skip_function_words = {
        "yang", "dan", "di", "ke", "dari", "pada", "untuk", "dengan", "atau", "ini", "itu",
        "tersebut", "adalah", "ialah", "oleh", "sebagai", "karena", "sebab", "jika", "bila",
        "agar", "supaya", "bahwa", "saat", "ketika", "sambil", "sangat", "amat", "tentang",
        "para", "sang", "si", "juga", "hanya", "saja", "pun", "tidak", "bukan", "sudah",
        "telah", "belum", "secara", "serta", "tetapi", "tapi", "namun", "sedangkan",
        "sementara", "saya", "aku", "kamu", "dia", "ia", "kami", "kita", "mereka",
        "hingga", "sejak", "meski", "meskipun", "walaupun", "walau", "padahal", "setelah",
        "sebelum", "selama", "kini", "lalu", "kemudian", "satu", "dua", "tiga", "empat",
        "lima", "enam", "tujuh", "delapan", "sembilan", "sepuluh", "sebelas", "puluh",
        "ratus", "ribu", "juta", "banyak", "semua", "setiap", "beberapa", "sebuah", "suatu",
    }
    core_indices = [
        i for i in word_indices
        if tokens[i].lower() in core_inv and tokens[i].lower() not in _ui_skip_function_words
    ]

    # If no Core-30 word is found and open fallback is enabled, check Wiktionary ambiguous words
    ambiguous_indices = list(core_indices)
    if not ambiguous_indices and use_open_fallback:
        open_senses = load_open_lexicon()["open_senses"]
        extra = [
            i
            for i in word_indices
            if len(tokens[i]) >= 4
            and tokens[i].lower() not in _ID_STOPWORDS
            and tokens[i].lower() in open_senses
        ]
        ambiguous_indices = sorted(extra[:3])

    # Run Stanza POS ONCE for the entire sentence/paragraph (instead of N times!)
    shared_pos_tags: Optional[List[str]] = None
    if use_stanza:
        stanza_tagger = load_stanza_pos()
        if stanza_tagger is not None:
            try:
                shared_pos_tags = stanza_tagger.tag_tokens(tokens)
            except Exception:
                shared_pos_tags = None

    analyses_by_idx: Dict[int, dict] = {}
    for idx in ambiguous_indices:
        analyses_by_idx[idx] = run_full_analysis(
            sentence=norm_sent,
            target_index=idx,
            tau_sense=tau_sense,
            tau_sub=tau_sub,
            use_stanza=use_stanza,
            use_open_fallback=use_open_fallback,
            precomputed_pos_tags=shared_pos_tags,
            compute_b3=False,  # Lazy-computed on Page 03 for 3-5x faster CPU paragraph analysis
        )

    # Analyze general content words only on compact inputs (<= 25 words) and cap at 6 words for snappy CPU speed
    general_indices: List[int] = []
    if use_open_fallback and len(word_indices) <= 25:
        for idx in word_indices:
            if len(general_indices) >= 6:
                break
            if idx in analyses_by_idx:
                continue
            w = tokens[idx].lower()
            if len(w) < 4 or w in _ID_STOPWORDS:
                continue
            gen_res = analyze_general_word_synonyms(norm_sent, tokens, idx, tau_sub)
            if gen_res is not None:
                analyses_by_idx[idx] = gen_res
                general_indices.append(idx)

    # Mirror any MWE suggestion (e.g. "memiliki bisa -> berbisa") onto BOTH tokens in the span
    # so clicking EITHER "memiliki" OR "bisa" shows the phrase substitution button!
    for idx in list(analyses_by_idx.keys()):
        for mwe in analyses_by_idx[idx].get("mwe_suggestions", []):
            for span_i in range(mwe["span_start"], mwe["span_end"]):
                if span_i == idx:
                    continue
                if span_i in analyses_by_idx:
                    existing = analyses_by_idx[span_i].setdefault("mwe_suggestions", [])
                    if not any(e["replacement"] == mwe["replacement"] and e["span_start"] == mwe["span_start"] for e in existing):
                        existing.append(mwe)

    # If literally nothing matched, analyze first word as OOV so user sees Abstain-makna
    if not analyses_by_idx and word_indices:
        first_i = word_indices[0]
        analyses_by_idx[first_i] = run_full_analysis(
            sentence=norm_sent,
            target_index=first_i,
            tau_sense=tau_sense,
            tau_sub=tau_sub,
            use_stanza=use_stanza,
            use_open_fallback=False,
        )
        ambiguous_indices = [first_i]

    return {
        "sentence": norm_sent,
        "tokens": tokens,
        "detected_indices": ambiguous_indices or sorted(analyses_by_idx.keys()),
        "general_indices": general_indices,
        "analyses": analyses_by_idx,
    }


def render_interactive_preview_component(
    tokens: List[str],
    analyses_by_idx: Dict[int, dict],
) -> None:
    """Render an inline interactive sentence box where clicking a highlighted word opens a
    floating popover card directly beneath that word (matching Ref 1 / Image 2 UX).
    """
    payload_tokens = []
    for i, tok in enumerate(tokens):
        if i in analyses_by_idx:
            a = analyses_by_idx[i]
            s_info = a["sense_info"]
            payload_tokens.append(
                {
                    "idx": i,
                    "text": tok,
                    "detected": True,
                    "is_general": bool(a.get("is_general", False)),
                    "abstain_type": a["abstain_type"],
                    "abstain_reason": a["abstain_reason"],
                    "sense_id": s_info["sense_id"] if s_info else "OOV",
                    "sense_label": s_info["label"].replace("_", " ").title() if s_info else "Tidak dikenali",
                    "upos": s_info["upos"] if s_info else (a["stanza_target_upos"] or "-"),
                    "gloss": s_info["gloss"] if s_info else "Kata ini berada di luar inventaris makna.",
                    "confidence": round(float(a["wsd_confidence"]) * 100, 1),
                    "candidates": [w for w in a["p_cands"][:5] if w.lower() != tok.lower()],
                    "mwe_suggestions": a.get("mwe_suggestions", []),
                }
            )
        else:
            payload_tokens.append({"idx": i, "text": tok, "detected": False})

    data_json = json.dumps(payload_tokens, ensure_ascii=False)

    component_html = f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif; }}
  body {{ margin: 0; padding: 2px; background: transparent; color: #0F172A; }}
  .wrap {{ position: relative; padding-bottom: 4px; }}
  .sentence-card {{
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 18px 22px 14px 22px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
  }}
  .sentence-flow {{
    font-size: 1.18rem;
    line-height: 2.2;
    color: #0F172A;
    word-wrap: break-word;
  }}
  .tok-btn {{
    display: inline-block;
    font-size: inherit;
    font-weight: 700;
    padding: 2px 10px;
    margin: 0 2px;
    border-radius: 8px;
    cursor: pointer;
    transition: transform .12s ease, box-shadow .12s ease;
    vertical-align: baseline;
  }}
  .tok-btn:hover {{
    transform: translateY(-1px);
    box-shadow: 0 4px 10px rgba(15, 23, 42, 0.10);
  }}
  .tok-ok {{
    background: #D9F99D;
    color: #1A2E05;
    border: 1.5px solid #A3E635;
  }}
  .tok-abstain {{
    background: #FEF3C7;
    color: #92400E;
    border: 1.5px solid #F59E0B;
  }}
  .tok-replaced {{
    background: #DBEAFE;
    color: #1E40AF;
    border: 1.5px solid #60A5FA;
  }}
  .tok-general {{
    background: transparent;
    color: #0F172A;
    font-weight: 500;
    border: none;
    border-bottom: 1.5px dotted #94A3B8;
    border-radius: 4px;
    padding: 1px 4px;
  }}
  .tok-general:hover {{
    background: #F1F5F9;
    border-bottom-color: #2563EB;
    box-shadow: none;
  }}
  .footer-bar {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 12px;
    padding-top: 10px;
    border-top: 1px solid #F1F5F9;
  }}
  .legend {{
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    font-size: 0.78rem;
    color: #64748B;
  }}
  .legend span {{ display: inline-flex; align-items: center; gap: 5px; }}
  .dot {{ width: 10px; height: 10px; border-radius: 3px; display: inline-block; }}
  .actions-bar {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }}
  .reset-btn {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    color: #475569;
    font-size: 0.78rem;
    font-weight: 600;
    padding: 4px 10px;
    border-radius: 8px;
    cursor: pointer;
    transition: all .12s ease;
  }}
  .reset-btn:hover {{ background: #EFF6FF; color: #1D4ED8; border-color: #BFDBFE; }}
  .copy-ok {{ background: #DCFCE7 !important; color: #166534 !important; border-color: #86EFAC !important; }}

  /* Floating Popover Card (Ref 1 / Image 2 exact aesthetic) */
  .popover {{
    position: absolute;
    z-index: 999;
    width: 280px;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 14px;
    box-shadow: 0 14px 36px rgba(15, 23, 42, 0.16), 0 2px 8px rgba(15, 23, 42, 0.06);
    display: none;
    animation: popIn .12s ease-out;
  }}
  @keyframes popIn {{
    from {{ opacity: 0; transform: translateY(-4px) scale(0.98); }}
    to   {{ opacity: 1; transform: translateY(0) scale(1); }}
  }}
  .pop-head {{
    display: flex;
    align-items: center;
    gap: 9px;
    margin-bottom: 8px;
  }}
  .pop-icon {{
    width: 28px;
    height: 28px;
    border-radius: 999px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.85rem;
    font-weight: 800;
    flex-shrink: 0;
  }}
  .icon-ok {{ background: #D9F99D; color: #365314; }}
  .icon-warn {{ background: #FEF3C7; color: #92400E; }}
  .pop-sense-pill {{
    flex: 1;
    border: 1px solid #E2E8F0;
    border-radius: 9px;
    padding: 5px 9px;
    font-size: 0.8rem;
    font-weight: 700;
    color: #0F172A;
    background: #F8FAFC;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}
  .pop-gloss {{
    font-size: 0.78rem;
    color: #64748B;
    line-height: 1.45;
    margin-bottom: 10px;
  }}
  .pop-warn-box {{
    font-size: 0.76rem;
    color: #92400E;
    background: #FEF3C7;
    border-radius: 8px;
    padding: 6px 8px;
    margin-bottom: 10px;
    line-height: 1.4;
  }}
  .pop-section {{
    font-size: 0.74rem;
    font-weight: 700;
    color: #94A3B8;
    margin-bottom: 7px;
  }}
  .opt-btn {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    width: 100%;
    text-align: left;
    border: none;
    border-radius: 9px;
    padding: 8px 11px;
    margin-bottom: 6px;
    font-size: 0.86rem;
    font-weight: 600;
    cursor: pointer;
    transition: filter .1s ease;
  }}
  .opt-btn:hover {{ filter: brightness(0.96); }}
  .opt-blue {{ background: #BFDBFE; color: #1E3A8A; }}
  .opt-lime {{ background: #ECFCCB; color: #365314; }}
  .opt-soft {{ background: #F1F5F9; color: #334155; }}
  .opt-mwe {{ background: #EDE9FE; color: #5B21B6; border: 1px solid #C4B5FD; }}
  .opt-keep {{ background: #F8FAFC; color: #64748B; border: 1px solid #E2E8F0; margin-top: 2px; margin-bottom: 0; font-size: 0.8rem; }}
</style>
</head>
<body>
<div class="wrap" id="wrap">
  <div class="sentence-card">
    <div class="sentence-flow" id="sentenceFlow"></div>
    <div class="footer-bar">
      <div class="legend">
        <span><i class="dot" style="background:#D9F99D;border:1px solid #A3E635;"></i>Kata ambigu (WSD + saran)</span>
        <span><i class="dot" style="background:#FEF3C7;border:1px solid #F59E0B;"></i>Abstain / ambigu / OOV</span>
        <span><i class="dot" style="background:#F1F5F9;border:1px dotted #94A3B8;"></i>Kata umum (klik untuk sinonim)</span>
        <span><i class="dot" style="background:#DBEAFE;border:1px solid #60A5FA;"></i>Sudah diganti</span>
      </div>
      <div class="actions-bar">
        <button class="reset-btn" id="copyBtn" title="Salin kalimat hasil pratinjau">
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path></svg>
          <span id="copyLbl">Salin</span>
        </button>
        <button class="reset-btn" id="resetBtn" title="Kembalikan semua kata ke asli">↺ Reset</button>
      </div>
    </div>
  </div>
  <div class="popover" id="popover"></div>
</div>

<script>
  const TOKENS = {data_json};
  const replacements = {{}};
  const mweReplacements = {{}};  // target_idx -> {{span_start, span_end, replacement}}
  let openIdx = null;

  const flowEl = document.getElementById("sentenceFlow");
  const popEl = document.getElementById("popover");
  const wrapEl = document.getElementById("wrap");

  function syncFrameHeight() {{
    const cardEl = document.querySelector(".sentence-card");
    const cardH = cardEl ? cardEl.getBoundingClientRect().height + 12 : 130;
    let totalH = cardH;
    if (popEl.style.display === "block") {{
      const popBottom = popEl.offsetTop + popEl.offsetHeight + 18;
      if (popBottom > totalH) totalH = popBottom;
    }}
    const px = Math.ceil(totalH);
    try {{
      const fe = window.frameElement;
      if (fe) {{
        const isOpen = popEl.style.display === "block";
        fe.style.transition = "height 0.12s ease";
        fe.style.height = px + "px";
        fe.height = String(px);
        const container = fe.closest('[data-testid="stElementContainer"]') || fe.parentElement;
        if (container) {{
          container.style.transition = "height 0.12s ease";
          container.style.height = px + "px";
          container.style.position = "relative";
          container.style.zIndex = isOpen ? "9999" : "auto";
        }}
      }}
    }} catch (e) {{}}
  }}

  function renderSentence() {{
    flowEl.innerHTML = "";
    // Map anchor_idx -> active MWE, and collect all other indices in [span_start, span_end) to hide
    const hiddenByMwe = new Set();
    Object.entries(mweReplacements).forEach(([anchorStr, m]) => {{
      const anchor = Number(anchorStr);
      for (let k = m.span_start; k < m.span_end; k++) {{
        if (k !== anchor) hiddenByMwe.add(k);
      }}
    }});

    TOKENS.forEach((item, i) => {{
      if (hiddenByMwe.has(item.idx)) return;
      if (flowEl.childNodes.length > 0 && !/^[.,!?;:)]$/.test(item.text)) {{
        flowEl.appendChild(document.createTextNode(" "));
      }}
      if (item.detected) {{
        const btn = document.createElement("button");
        btn.type = "button";
        const activeMwe = mweReplacements[item.idx];
        const current = activeMwe ? activeMwe.replacement : (replacements[item.idx] || item.text);
        const isReplaced = Boolean(activeMwe) || (replacements[item.idx] && replacements[item.idx] !== item.text);
        btn.textContent = current;
        btn.className = "tok-btn " + (
          isReplaced ? "tok-replaced" : (
            item.is_general ? "tok-general" : (item.abstain_type !== "none" ? "tok-abstain" : "tok-ok")
          )
        );
        btn.onclick = (ev) => {{
          ev.stopPropagation();
          openPopover(item, btn);
        }};
        flowEl.appendChild(btn);
      }} else {{
        flowEl.appendChild(document.createTextNode(item.text));
      }}
    }});
  }}

  function openPopover(item, anchorBtn) {{
    if (openIdx === item.idx && popEl.style.display === "block") {{
      closePopover();
      return;
    }}
    openIdx = item.idx;

    const isAbstain = item.abstain_type !== "none";
    const iconCls = isAbstain ? "icon-warn" : "icon-ok";
    const iconTxt = isAbstain ? "!" : "↻";

    let html = `
      <div class="pop-head">
        <div class="pop-icon ${{iconCls}}">${{iconTxt}}</div>
        <div class="pop-sense-pill">${{item.sense_label}} · ${{item.upos}} (${{item.confidence}}%)</div>
      </div>
      <div class="pop-gloss">${{item.gloss}}</div>
    `;

    if (isAbstain) {{
      html += `<div class="pop-warn-box"><b>Abstain (${{item.abstain_type}}):</b> ${{item.abstain_reason}}</div>`;
    }}

    if (item.candidates && item.candidates.length > 0) {{
      html += `<div class="pop-section">Saran Pengganti (1 Kata)</div>`;
      item.candidates.forEach((cand, ci) => {{
        const cls = ci === 0 ? "opt-blue" : (ci === 1 ? "opt-lime" : "opt-soft");
        const prefix = ci === 0 ? "✎ " : (ci === 1 ? "✦ " : "• ");
        html += `<button type="button" class="opt-btn ${{cls}}" data-cand="${{cand}}"><span>${{prefix}}${{cand}}</span><span style="font-size:0.74rem;opacity:0.75;">#${{ci+1}}</span></button>`;
      }});
    }}

    if (item.mwe_suggestions && item.mwe_suggestions.length > 0) {{
      html += `<div class="pop-section" style="margin-top:8px;">✨ Substitusi Frasa (2 Kata → 1 Kata)</div>`;
      item.mwe_suggestions.forEach((mwe, mi) => {{
        html += `<button type="button" class="opt-btn opt-mwe" data-mwe-idx="${{mi}}"><span>✨ ${{mwe.original_phrase}} → <b>${{mwe.replacement}}</b></span></button>`;
      }});
    }}

    html += `<button type="button" class="opt-btn opt-keep" data-cand="__KEEP__">↩ Pertahankan “${{item.text}}”</button>`;
    popEl.innerHTML = html;

    popEl.querySelectorAll("button[data-cand]").forEach((b) => {{
      b.onclick = (ev) => {{
        ev.stopPropagation();
        delete mweReplacements[item.idx];
        const val = b.getAttribute("data-cand");
        if (val === "__KEEP__") {{
          delete replacements[item.idx];
        }} else {{
          replacements[item.idx] = val;
        }}
        renderSentence();
        closePopover();
      }};
    }});

    popEl.querySelectorAll("button[data-mwe-idx]").forEach((b) => {{
      b.onclick = (ev) => {{
        ev.stopPropagation();
        const mi = Number(b.getAttribute("data-mwe-idx"));
        const mwe = item.mwe_suggestions[mi];
        // Clear any prior replacement/MWE overlapping this span
        for (let k = mwe.span_start; k < mwe.span_end; k++) {{
          delete replacements[k];
          delete mweReplacements[k];
        }}
        mweReplacements[item.idx] = mwe;
        renderSentence();
        closePopover();
      }};
    }});

    popEl.style.display = "block";
    const wrapRect = wrapEl.getBoundingClientRect();
    const btnRect = anchorBtn.getBoundingClientRect();
    let left = btnRect.left - wrapRect.left;
    const maxLeft = Math.max(0, wrapRect.width - 290);
    if (left > maxLeft) left = maxLeft;
    const top = btnRect.bottom - wrapRect.top + 8;
    popEl.style.left = left + "px";
    popEl.style.top = top + "px";
    syncFrameHeight();
  }}

  function closePopover() {{
    popEl.style.display = "none";
    openIdx = null;
    syncFrameHeight();
  }}

  function getPlainSentence() {{
    const hiddenByMwe = new Set();
    Object.entries(mweReplacements).forEach(([anchorStr, m]) => {{
      const anchor = Number(anchorStr);
      for (let k = m.span_start; k < m.span_end; k++) {{
        if (k !== anchor) hiddenByMwe.add(k);
      }}
    }});
    let out = "";
    TOKENS.forEach((item) => {{
      if (hiddenByMwe.has(item.idx)) return;
      const activeMwe = mweReplacements[item.idx];
      const txt = activeMwe ? activeMwe.replacement : (replacements[item.idx] || item.text);
      if (out.length > 0 && !/^[.,!?;:)]$/.test(txt)) out += " ";
      out += txt;
    }});
    return out;
  }}

  document.addEventListener("click", closePopover);
  document.getElementById("copyBtn").onclick = (ev) => {{
    ev.stopPropagation();
    const textToCopy = getPlainSentence();
    const btn = document.getElementById("copyBtn");
    const lbl = document.getElementById("copyLbl");
    const markCopied = () => {{
      btn.classList.add("copy-ok");
      lbl.textContent = "Tersalin!";
      setTimeout(() => {{
        btn.classList.remove("copy-ok");
        lbl.textContent = "Salin";
      }}, 1500);
    }};
    if (navigator.clipboard && navigator.clipboard.writeText) {{
      navigator.clipboard.writeText(textToCopy).then(markCopied).catch(() => {{
        const ta = document.createElement("textarea");
        ta.value = textToCopy;
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        document.body.removeChild(ta);
        markCopied();
      }});
    }} else {{
      const ta = document.createElement("textarea");
      ta.value = textToCopy;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      document.body.removeChild(ta);
      markCopied();
    }}
  }};
  document.getElementById("resetBtn").onclick = (ev) => {{
    ev.stopPropagation();
    Object.keys(replacements).forEach((k) => delete replacements[k]);
    Object.keys(mweReplacements).forEach((k) => delete mweReplacements[k]);
    renderSentence();
    closePopover();
  }};

  renderSentence();
  syncFrameHeight();
  window.addEventListener("resize", syncFrameHeight);
</script>
</body>
</html>
"""
    if hasattr(st, "iframe"):
        st.iframe(component_html, height=130)
    else:
        import streamlit.components.v1 as components  # fallback for older Streamlit

        components.html(component_html, height=130, scrolling=False)


def page_analyzer(settings: dict) -> None:
    md(
        ui.page_header(
            "01 — Core feature",
            "Analyzer",
            "Cukup masukkan satu kalimat bahasa Indonesia — BERTual otomatis mendeteksi dan menganalisis seluruh "
            "kata ambigu sekaligus. Klik kata yang di-highlight untuk memilih pengganti.",
        )
    )

    rail, main = st.columns([1, 2.5], gap="large")

    # ---- Left rail: assistant + quick ideas ----
    with rail:
        md(ui.hero_card("BERTual Assistant", "Deteksi otomatis seluruh kata ambigu dalam kalimat, lengkap dengan interpretasi makna dan substitusi kontekstual."))
        

    # ---- Main: single sentence input + interactive preview box ----
    with main:
        if "sentence_input" not in st.session_state:
            st.session_state["sentence_input"] = PRESET_IDEAS[0][1]
        if "user_replacements" not in st.session_state:
            st.session_state["user_replacements"] = {}

        with card("composer"):
            sentence = st.text_area(
                "Kalimat bahasa Indonesia",
                key="sentence_input",
                height=88,
                placeholder="Contoh: Saya bisa lari cepat karena ular itu memiliki bisa.",
            )
            c_info, c_btn = st.columns([2.2, 1.0], vertical_alignment="center")
            with c_info:
                st.caption("Semua kata ambigu dalam kalimat (termasuk kemunculan ganda) akan dianalisis otomatis.")
            with c_btn:
                run_clicked = st.button("Analisis Kalimat ➤", type="primary", use_container_width=True)

        if run_clicked:
            norm = normalize_text(sentence)
            if not tokenize_words(norm):
                st.warning("Masukkan minimal satu kata bahasa Indonesia.")
            else:
                with st.spinner("Mendeteksi & menganalisis semua kata ambigu dalam kalimat..."):
                    multi = analyze_sentence_all_targets(
                        sentence=norm,
                        tau_sense=settings["tau_sense"],
                        tau_sub=settings["tau_sub"],
                        use_stanza=settings["use_stanza"],
                        use_open_fallback=settings.get("use_open_fallback", True),
                    )
                    st.session_state["multi_analysis"] = multi
                    st.session_state["user_replacements"] = {}
                    if multi["detected_indices"]:
                        first_idx = multi["detected_indices"][0]
                        st.session_state["focused_idx"] = first_idx
                        st.session_state["last_analysis"] = multi["analyses"][first_idx]

        multi = st.session_state.get("multi_analysis")
        if not multi or not multi["detected_indices"]:
            st.markdown("<div style='height:.5rem'></div>", unsafe_allow_html=True)
            with card("hint"):
                md(ui.empty_state("Ketik satu kalimat lalu tekan “Analisis Kalimat ➤” untuk melihat sorotan kata ambigu dan dropdown penggantinya."))
            return

        detected = multi["detected_indices"]
        analyses = multi["analyses"]
        tokens = multi["tokens"]
        replacements: Dict[int, str] = st.session_state.get("user_replacements", {})

        # ---- Interactive Highlighted Preview Box (click highlighted word -> floating popover) ----
        st.markdown("<div style='height:.5rem'></div>", unsafe_allow_html=True)
        md(ui.section_title(f"Pratinjau kalimat interaktif"))
        render_interactive_preview_component(tokens, analyses)

        # ---- Sleek pill selector for bottom KPI cards + Inspector/Comparison sync ----
        focused_idx = st.session_state.get("focused_idx", detected[0])
        focused_idx = render_word_pills_selector(
            analyses,
            detected,
            focused_idx,
            key="focus_pills_multi",
            label="Kata fokus untuk detail & inspeksi:",
        )
        st.session_state["focused_idx"] = focused_idx
        a = analyses[focused_idx]
        st.session_state["last_analysis"] = a

        md(ui.section_title(f"Detail kata fokus: {a['target_word']}"))
        k1, k2, k3, k4 = st.columns(4, gap="medium")
        with k1:
            md(
                ui.kpi_gauge_card(
                    "WSD Confidence",
                    a["wsd_confidence"] * 100.0,
                    f'Terkalibrasi (T-Scaling)<br/><b>{html.escape(str(a["wsd_sense_id"] or "OOV"))}</b>',
                )
            )
        with k2:
            md(ui.kpi_bars_card("Distribusi Makna", a["wsd_sense_scores"] or {}, "Gloss Bi-Encoder"))
        with k3:
            if a["recommendation"]:
                md(ui.kpi_dark_card("Rekomendasi Utama", a["recommendation"], f"Skor Jalur B: {a['best_score']:.2f}"))
            else:
                md(ui.kpi_dark_card("Rekomendasi Utama", "ABSTAIN", f"Tipe: {a['abstain_type']}"))
        with k4:
            upos_inv = a["sense_info"]["upos"] if a["sense_info"] else (a["stanza_target_upos"] or "-")
            accepted = a["abstain_type"] == "none"
            md(
                ui.kpi_status_card(
                    "POS & Keputusan",
                    "Diterima" if accepted else f"Abstain ({a['abstain_type']})",
                    ui.GREEN if accepted else ui.AMBER,
                    f'UPOS inventaris: <b>{html.escape(upos_inv)}</b><br/>'
                    f'Stanza: <b>{html.escape(str(a["stanza_target_upos"] or "-"))}</b>',
                )
            )


# =============================================================================
# PAGE 02 — CONTEXT INSPECTOR
# =============================================================================
def page_inspector(settings: dict) -> None:
    md(
        ui.page_header(
            "02 — Contextual understanding",
            "Context Inspector",
            "Inspeksi kata target, jendela konteks sekitar, penandaan kelas kata (UPOS), subtoken alignment, "
            "serta interpretasi makna dari inventaris gloss.",
        )
    )
    a = ensure_analysis(settings, key_prefix="inspector")
    tokens, t_idx, pos_tags = a["tokens"], a["target_index"], a["pos_tags"]

    col_pos, col_main = st.columns([1, 2.6], gap="large")

    with col_pos:
        md(ui.section_title("Text Tagging (UPOS)"))
        active_pos: Optional[str] = None
        if pos_tags:
            counts: Dict[str, int] = {}
            for tag in pos_tags:
                counts[tag] = counts.get(tag, 0) + 1
            ordered = sorted(counts, key=lambda tg: (-counts[tg], tg))
            with keyed_container("pos_menu"):
                active_pos = st.radio(
                    "Sorot kelas kata",
                    options=[None] + ordered,
                    format_func=lambda tg: "Semua / fokus target"
                    if tg is None
                    else f"{tg} · {UPOS_DESCRIPTIONS.get(tg, tg)} ({counts[tg]})",
                    label_visibility="collapsed",
                )
        else:
            st.info("Aktifkan toggle **Stanza POS tagging** di sidebar (lalu analisis ulang) untuk highlight UPOS per token.")

    with col_main:
        md(ui.section_title("Kalimat dengan sorotan target & konteks"))
        md(
            ui.render_highlighted_sentence(
                tokens,
                target_index=t_idx,
                pos_tags=pos_tags,
                highlight_pos=active_pos,
                context_window=2 if active_pos is None else 0,
                show_tags=bool(pos_tags),
                legend=True,
            )
        )

        left_ctx = " ".join(tokens[max(0, t_idx - 3) : t_idx]) or "(awal kalimat)"
        right_ctx = " ".join(tokens[t_idx + 1 : min(len(tokens), t_idx + 4)]) or "(akhir kalimat)"

        st.markdown("<div style='height:.8rem'></div>", unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3, gap="medium")
        with c1:
            md(ui.ctx_card("Konteks kiri (±3)", left_ctx))
        with c2:
            md(
                ui.ctx_card(
                    "Target & subtoken",
                    "",
                    meta=f"word_idx={t_idx}, subtoken_span={a['subtoken_span']}",
                    value_html=f'{html.escape(a["target_word"])} {ui.badge(str(a["subtokens"]))}',
                )
            )
        with c3:
            md(ui.ctx_card("Konteks kanan (±3)", right_ctx))

        st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
        md(ui.section_title("Interpretasi makna & perbandingan POS"))
        s_info = a["sense_info"]
        if s_info:
            stanza_upos = a["stanza_target_upos"]
            note = ui.pos_note(stanza_upos, s_info["upos"]) if stanza_upos and stanza_upos != s_info["upos"] else ""
            md(
                ui.sense_card(
                    s_info["sense_id"],
                    s_info["upos"],
                    a["wsd_confidence"],
                    s_info["label"].replace("_", " ").title(),
                    s_info["gloss"],
                    note,
                )
            )
        else:
            st.warning(f"Kata **{a['target_word']}** tidak ditemukan dalam inventaris makna 100 kata (`senses.jsonl`).")

        if a["all_senses"]:
            st.markdown("<div style='height:.6rem'></div>", unsafe_allow_html=True)
            with st.expander("Lihat semua kandidat makna (gloss) untuk kata ini"):
                show_df(
                    pd.DataFrame(
                        [
                            {
                                "Sense ID": s["sense_id"],
                                "Label": s["label"],
                                "UPOS": s["upos"],
                                "Gloss": s["gloss"],
                                "Probabilitas WSD": f"{a['wsd_sense_scores'].get(s['sense_id'], 0.0):.2%}",
                            }
                            for s in a["all_senses"]
                        ]
                    )
                )


# =============================================================================
# PAGE 03 — CANDIDATE COMPARISON
# =============================================================================
def page_comparison(settings: dict) -> None:
    md(
        ui.page_header(
            "03 — Method comparison",
            "Candidate Comparison",
            "Matriks perbandingan kandidat substitusi dari Kamus (B1), LS Murni tanpa WSD (B3), "
            "dan metode usulan BERTual (P / Jalur B).",
        )
    )
    a = ensure_analysis(settings, key_prefix="comparison")
    # Lazy-compute B3 (Path A) using the matching dictionary if skipped during fast scan on Page 01
    if not a.get("b3_cands"):
        with st.spinner("Menghitung perbandingan Baseline B3 (Jalur A) untuk kata fokus..."):
            res = load_core_models()
            b3_dict = res["dictionary"]
            if a.get("inventory_source") != "Core 100":
                open_res = load_open_lexicon_resources()
                if open_res.get("open_dictionary") is not None:
                    b3_dict = open_res["open_dictionary"]
            b3_cands = run_fast_b3_single(
                res["mlm_encoder"],
                b3_dict,
                a["sentence"],
                a["target_index"],
                a["target_word"],
            )[:10]
            a["b3_cands"] = b3_cands
            a["b3_scores"] = {w: round(max(0.15, 0.92 - (i * 0.08)), 3) for i, w in enumerate(b3_cands)}
            st.session_state["last_analysis"] = a
            if "last_analyses" in st.session_state and a["target_index"] in st.session_state["last_analyses"]:
                st.session_state["last_analyses"][a["target_index"]] = a

    md(ui.render_highlighted_sentence(a["tokens"], a["target_index"]))
    st.markdown("<div style='height:.9rem'></div>", unsafe_allow_html=True)

    # Top-1 per method strip
    t1, t2, t3 = st.columns(3, gap="medium")
    with t1:
        md(ui.ctx_card("📖 B1 — Kamus (top-1)", a["b1_cands"][0] if a["b1_cands"] else "—", "Tanpa konteks kalimat"))
    with t2:
        md(ui.ctx_card("🧠 B3 — LS murni (top-1)", a["b3_cands"][0] if a["b3_cands"] else "—", "MLM + embedding, tanpa WSD"))
    with t3:
        if a["recommendation"]:
            md(ui.kpi_dark_card("📘 P — BERTual (top-1)", a["recommendation"], f"Skor Jalur B: {a['best_score']:.2f}", compact=True))
        else:
            md(ui.kpi_dark_card("📘 P — BERTual (top-1)", "ABSTAIN", f"Tipe: {a['abstain_type']}", compact=True))

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    # Unified candidate matrix
    mwe_rec = a["mwe_match"].replacement if a.get("mwe_match") else None
    all_cands: List[str] = []
    if mwe_rec:
        all_cands.append(mwe_rec)
    for lst in (a["p_cands"], a["b1_cands"], a["b3_cands"]):
        for wd in lst:
            if wd not in all_cands:
                all_cands.append(wd)

    rows = []
    for cand in all_cands[:12]:
        is_mwe = mwe_rec is not None and cand == mwe_rec
        in_dict = cand in a["b1_scores"]
        in_b3 = cand in a["b3_scores"]
        if is_mwe:
            source = "MWE (WSD)"
        else:
            source = "Kamus + MLM" if (in_dict and in_b3) else "Kamus" if in_dict else "MLM"

        if a["abstain_type"] != "none":
            status, tone = f"Ditahan ({a['abstain_type']})", "hold"
        elif is_mwe:
            status, tone = "Sesuai makna WSD (MWE)", "ok"
        elif cand in a["sense_dict_words"]:
            status, tone = "Sesuai makna WSD", "ok"
        else:
            status, tone = "Makna lain / non-sinonim", "warn"

        p_val = a["p_scores"].get(cand)
        if is_mwe and p_val is None and a["abstain_type"] == "none":
            p_val = round(float(a.get("best_score", 0.95)), 3)

        rows.append(
            {
                "cand": cand,
                "source": source,
                "b1": a["b1_scores"].get(cand),
                "b3": a["b3_scores"].get(cand),
                "p": p_val if a["abstain_type"] == "none" else None,
                "status": status,
                "tone": tone,
            }
        )

    md(
        ui.matrix_table(
            rows,
            "Candidate Comparison Matrix",
            "Skor 0–100: hijau ≥ 70, kuning 45–69, merah < 45. ★ = rekomendasi akhir BERTual.",
            recommended=a["recommendation"],
        )
    )
    st.caption(
        "Catatan: skor B1/B3/P pada matriks ini adalah skor tampilan berbasis peringkat kandidat "
        "(bukan probabilitas model). Nilai kuantitatif yang valid ada di halaman 04 — Research Evaluation."
    )

    if a["abstain_type"] != "none":
        st.warning(f"**Catatan abstention:** {a['abstain_reason']}")


# =============================================================================
# PAGE 04 — RESEARCH EVALUATION
# =============================================================================
def page_evaluation(settings: dict) -> None:
    rq1 = load_json_if_exists(f"{RESULTS_DIR}/rq1_probing_full.json")
    wsd_rep = load_json_if_exists(f"{RESULTS_DIR}/wsd_phase5_report.json")
    path_b_rep = load_json_if_exists(f"{RESULTS_DIR}/path_b_and_ablation.json")
    if not (rq1 and wsd_rep and path_b_rep):
        st.error(f"File hasil eksperimen di `{RESULTS_DIR}/` belum lengkap.")
        st.stop()

    n_wsd_sents = wsd_rep.get("n_sentences", 0)
    n_ls_items = path_b_rep.get("n_evaluated_items", 0)
    md(
        ui.page_header(
            "04 — Empirical evidence",
            "Research Evaluation",
            f"Evaluasi eksperimen nyata BERTual ({n_wsd_sents:,} kalimat WSD, {n_ls_items:,} item LS): "
            "Accuracy, Macro-F1, Precision@K, MRR, ECE, coverage, dan selective risk.",
        )
    )

    wsd_seen = wsd_rep["gloss_biencoder_seen_cv"]
    p_ov = path_b_rep["P_path_b_full_hybrid"]["overall"]
    b1_ov = path_b_rep["B1_dictionary"]["overall"]
    b3_ov = path_b_rep["B3_path_a_no_wsd"]["overall"]
    cal = wsd_rep["calibration_rq3"]
    rc_ls = path_b_rep["RQ3_LS_risk_coverage"]
    rc_80 = next((r for r in rc_ls if r["threshold"] == 0.8), rc_ls[-1])

    # ---- KPI strip ----
    kpis = [
        ("WSD Accuracy", pct(wsd_seen["mean_accuracy"], 2), f"±{pct(wsd_seen['std_accuracy'], 2)} (3 seed)", ui.TEAL),
        ("WSD Macro-F1", pct(wsd_seen["mean_macro_f1"], 2), "Seen 5-fold CV", ui.TEAL),
        ("LS P@1 (Jalur B)", pct(p_ov["P@1"], 2), f"P@3: {pct(p_ov['P@3'], 2)}", ui.BLUE),
        ("LS MRR (Jalur B)", f"{p_ov['MRR']:.4f}", f"oot: {p_ov['oot']:.4f}", ui.BLUE),
        ("Calibration ECE", f"{cal['ece_after_calibration']:.4f}", f"dari {cal['ece_before_calibration']:.4f}", ui.AMBER),
        ("Selective Risk @0.8", pct(rc_80["selective_risk"], 2), f"Coverage {pct(rc_80['coverage'])}", ui.RED),
    ]
    for col, (lbl, val, sub, accent) in zip(st.columns(6, gap="small"), kpis):
        with col:
            md(ui.eval_stat(lbl, val, sub, accent))

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    # ---- Charts ----
    ch1, ch2, ch3 = st.columns(3, gap="medium")

    with ch1:
        with card("rc"):
            md(ui.card_title("RQ3 — Risk–Coverage (LS)", "Semakin tinggi τ, coverage turun & selective risk turun"))
            rc_df = pd.DataFrame(rc_ls)
            show_chart(
                ui.risk_coverage_chart(rc_df),
                lambda: st.line_chart(rc_df.set_index("coverage")[["selective_risk"]], color=ui.TEAL, height=250),
            )

    with ch2:
        with card("cmp"):
            md(ui.card_title("RQ2 — B1 vs B3 vs P", "Precision@1 dan MRR"))
            cmp_long = pd.DataFrame(
                [
                    {"Metode": name, "Metrik": metric, "Nilai": ov[metric]}
                    for name, ov in (("B1 Kamus", b1_ov), ("B3 Jalur A", b3_ov), ("P Jalur B", p_ov))
                    for metric in ("P@1", "MRR")
                ]
            )
            show_chart(
                ui.grouped_bar_chart(cmp_long, "Metode", "Metrik", "Nilai", label_fmt=".2f", axis_fmt=".1f"),
                lambda: st.bar_chart(cmp_long.pivot(index="Metode", columns="Metrik", values="Nilai"), height=250),
            )
            d_b1 = (p_ov["P@1"] - b1_ov["P@1"]) * 100
            d_b3 = (p_ov["P@1"] - b3_ov["P@1"]) * 100
            st.caption(f"Jalur B (+WSD) unggul {d_b1:.1f} poin P@1 atas B1 dan {d_b3:.1f} poin atas B3.")

    with ch3:
        with card("hp"):
            hp_summary = rq1["strategies"]["last"]["summary"]
            n_hom_w = hp_summary["homonym"]["n_words"]
            n_pol_w = hp_summary["polysemy"]["n_words"]
            has_lp = (
                hp_summary["homonym"].get("mean_linear_probe_acc") is not None
                and hp_summary["polysemy"].get("mean_linear_probe_acc") is not None
            )
            if has_lp:
                md(ui.card_title("RQ1 — Homonim vs Polisemi", "Linear probe & WSD Macro-F1"))
                hp_long = pd.DataFrame(
                    [
                        {"Kategori": f"Homonim ({n_hom_w})", "Metrik": "Linear probe", "Nilai": hp_summary["homonym"]["mean_linear_probe_acc"]},
                        {"Kategori": f"Homonim ({n_hom_w})", "Metrik": "WSD Macro-F1", "Nilai": wsd_seen["breakdown_seed0"]["homonym"]["macro_f1"]},
                        {"Kategori": f"Polisemi ({n_pol_w})", "Metrik": "Linear probe", "Nilai": hp_summary["polysemy"]["mean_linear_probe_acc"]},
                        {"Kategori": f"Polisemi ({n_pol_w})", "Metrik": "WSD Macro-F1", "Nilai": wsd_seen["breakdown_seed0"]["polysemy"]["macro_f1"]},
                    ]
                )
            else:
                md(ui.card_title("RQ1 — Homonim vs Polisemi", "WSD Unseen Accuracy & Macro-F1"))
                unseen_bd = wsd_rep["gloss_biencoder_unseen_words_cv"]["breakdown_seed0"]
                hp_long = pd.DataFrame(
                    [
                        {"Kategori": f"Homonim ({n_hom_w})", "Metrik": "Unseen Acc", "Nilai": unseen_bd["homonym"]["accuracy"]},
                        {"Kategori": f"Homonim ({n_hom_w})", "Metrik": "Unseen Macro-F1", "Nilai": unseen_bd["homonym"]["macro_f1"]},
                        {"Kategori": f"Polisemi ({n_pol_w})", "Metrik": "Unseen Acc", "Nilai": unseen_bd["polysemy"]["accuracy"]},
                        {"Kategori": f"Polisemi ({n_pol_w})", "Metrik": "Unseen Macro-F1", "Nilai": unseen_bd["polysemy"]["macro_f1"]},
                    ]
                )
            show_chart(
                ui.grouped_bar_chart(hp_long, "Kategori", "Metrik", "Nilai", label_fmt=".1%", axis_fmt="%"),
                lambda: st.bar_chart(hp_long.pivot(index="Kategori", columns="Metrik", values="Nilai"), height=250),
            )
            st.caption("Homonim memiliki batas makna lebih tegas dibanding polisemi.")

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    # ---- Detailed tables ----
    t_ls, t_wsd, t_rc = st.tabs(["RQ2 & Ablation", "WSD (Seen vs Unseen)", "Risk–Coverage (RQ3)"])

    with t_ls:
        methods = [
            ("B1 — Kamus tanpa konteks", path_b_rep["B1_dictionary"]),
            ("B3 — Jalur A (LS murni, −WSD)", path_b_rep["B3_path_a_no_wsd"]),
            ("P — Jalur B (BERTual penuh)", path_b_rep["P_path_b_full_hybrid"]),
            ("Ablation: P − MLM", path_b_rep["Ablation_P_minus_MLM"]),
            ("Ablation: P − Morph", path_b_rep["Ablation_P_minus_Morph"]),
        ]
        ls_df = pd.DataFrame(
            [
                {
                    "Metode": name,
                    "best": m["overall"]["best"],
                    "oot": m["overall"]["oot"],
                    "P@1": m["overall"]["P@1"],
                    "P@3": m["overall"]["P@3"],
                    "MRR": m["overall"]["MRR"],
                    "Homonim P@1": m["homonym"]["P@1"],
                    "Polisemi P@1": m["polysemy"]["P@1"],
                }
                for name, m in methods
            ]
        )
        show_df(
            ls_df,
            column_config={
                "P@1": st.column_config.ProgressColumn("P@1", min_value=0.0, max_value=1.0, format="%.3f"),
                "P@3": st.column_config.ProgressColumn("P@3", min_value=0.0, max_value=1.0, format="%.3f"),
                "MRR": st.column_config.ProgressColumn("MRR", min_value=0.0, max_value=1.0, format="%.3f"),
            },
        )

    with t_wsd:
        unseen = wsd_rep["gloss_biencoder_unseen_words_cv"]
        wsd_rows = []
        if "stage1_zero_shot_wsd" in wsd_rep and wsd_rep["stage1_zero_shot_wsd"]:
            s1 = wsd_rep["stage1_zero_shot_wsd"]["overall"]
            wsd_rows.append(("Stage 1 InfoNCE Zero-Shot (unseen)", s1["accuracy"], s1["macro_f1"]))
        if "zero_shot_gloss_baseline" in wsd_rep:
            zs = wsd_rep["zero_shot_gloss_baseline"]["overall"]
            wsd_rows.append(("Zero-shot gloss (seen & unseen)", zs["accuracy"], zs["macro_f1"]))
        if "prototype_baseline_seen_cv" in wsd_rep:
            proto = wsd_rep["prototype_baseline_seen_cv"]["overall"]
            wsd_rows.append(("Prototype kNN (seen 5-fold CV)", proto["accuracy"], proto["macro_f1"]))
        wsd_rows.append(("Gloss Bi-Encoder (seen 5-fold CV)", wsd_seen["mean_accuracy"], wsd_seen["mean_macro_f1"]))
        wsd_rows.append(("Gloss Bi-Encoder (unseen words 5-fold CV)", unseen["mean_accuracy"], unseen["mean_macro_f1"]))
        wsd_df = pd.DataFrame(wsd_rows, columns=["Model WSD", "Accuracy", "Macro-F1"])
        show_df(
            wsd_df,
            column_config={
                "Accuracy": st.column_config.ProgressColumn("Accuracy", min_value=0.0, max_value=1.0, format="%.3f"),
                "Macro-F1": st.column_config.ProgressColumn("Macro-F1", min_value=0.0, max_value=1.0, format="%.3f"),
            },
        )

    with t_rc:
        c_l, c_r = st.columns(2, gap="large")
        with c_l:
            md(ui.section_title("Risk–Coverage WSD (abstain makna)"))
            show_df(pd.DataFrame(cal["risk_coverage_curve"]))
        with c_r:
            md(ui.section_title("Risk–Coverage lexical substitution (Jalur B)"))
            show_df(pd.DataFrame(rc_ls))


# =============================================================================
# ROUTER
# =============================================================================
settings = render_sidebar()
PAGE_RENDERERS = {
    PAGES[0]: page_analyzer,
    PAGES[1]: page_inspector,
    PAGES[2]: page_comparison,
    PAGES[3]: page_evaluation,
}
PAGE_RENDERERS[settings["page"]](settings)
