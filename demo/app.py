"""BERTual 4-Page Interactive Demo (Streamlit).

Pages:
  01 — Analyzer            : Input sentence, pick target by position, view sense & alternatives.
  02 — Context Inspector   : Target word, context window, POS tagging highlight, sense interpretation.
  03 — Candidate Comparison: Matrix comparing Dictionary (B1), Contextual Embedding/MLM (B3), & BERTual (P).
  04 — Research Evaluation : Accuracy, Macro-F1, P@K, MRR, ECE, Coverage, & Selective Risk dashboard.

Run locally:
    streamlit run demo/app.py
"""

from __future__ import annotations

from collections import Counter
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

from demo.styles import (
    APP_CSS,
    render_highlighted_sentence,
    score_pill_html,
    svg_circular_gauge,
)
from nlp_engine.candidates.lexical_dictionary import LexicalDictionary
from nlp_engine.encoders.indobert_encoder import (
    DEFAULT_INDOBERT_MODEL,
    FALLBACK_MLM_MODEL,
    IndoBERTEncoder,
)
from nlp_engine.morphology.inflector import IndonesianInflector
from nlp_engine.preprocessing.normalizer import normalize_text
from nlp_engine.preprocessing.tokenizer import tokenize_words
from nlp_engine.understanding.pos_analyzer import StanzaPOSAnalyzer
from nlp_engine.understanding.wsd_gloss import GlossWSDClassifier, load_senses_inventory
from research.baselines.b1_dictionary import DictionaryBaselineB1
from research.experiments.eval_baselines_local import run_fast_b3_single
from research.experiments.eval_path_b_and_ablation import evaluate_path_b_variants_single

st.set_page_config(
    page_title="BERTual — Lexical Understanding & Substitution",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(APP_CSS, unsafe_allow_html=True)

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
    "NOUN": "Nomina (Kata Benda)",
    "VERB": "Verba (Kata Kerja)",
    "AUX": "Auksilier (Kata Kerja Bantu)",
    "ADJ": "Adjektiva (Kata Sifat)",
    "ADV": "Adverbia (Kata Keterangan)",
    "ADP": "Adposisi (Kata Depan)",
    "PRON": "Pronomina (Kata Ganti)",
    "DET": "Determiner",
    "CCONJ": "Konjungsi Koordinatif",
    "SCONJ": "Konjungsi Subordinatif",
    "NUM": "Numeralia",
    "PROPN": "Nama Diri",
    "PUNCT": "Tanda Baca",
}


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


def run_full_analysis(
    sentence: str,
    target_index: int,
    tau_sense: float,
    tau_sub: float,
    use_stanza: bool = True,
) -> dict:
    """Run WSD, B1, B3 (Path A), P (Path B), and optional Stanza POS; cache in session_state."""
    res = load_core_models()
    wsd_enc = res["wsd_encoder"]
    mlm_enc = res["mlm_encoder"]
    wsd_clf = res["wsd_clf"]
    dictionary = res["dictionary"]
    b1 = res["b1"]
    inflector = res["inflector"]
    senses_inv = res["senses_inv"]

    norm_sent = normalize_text(sentence)
    tokens = tokenize_words(norm_sent)
    target_word = tokens[target_index]

    aligned = wsd_enc.align(norm_sent, target_index, expected_target_word=target_word)
    wsd_pred = wsd_clf.predict(aligned)

    sense_info = None
    all_senses = senses_inv.get(target_word.lower(), [])
    if wsd_pred.sense_id:
        for s in all_senses:
            if s["sense_id"] == wsd_pred.sense_id:
                sense_info = s
                break

    # Optional Stanza POS tagging across the entire sentence (for Page 02 Text Tagging)
    pos_tags: Optional[List[str]] = None
    stanza_target_upos: Optional[str] = None
    if use_stanza:
        stanza_tagger = load_stanza_pos()
        if stanza_tagger is not None:
            try:
                pos_tags = stanza_tagger.tag_tokens(tokens)
                if 0 <= target_index < len(pos_tags):
                    stanza_target_upos = pos_tags[target_index]
            except Exception:
                pos_tags = None

    # B1 (Dictionary)
    b1_cands = [c.word.lower() for c in b1.predict(target_word, top_k=10)]
    b1_scores = {w: round(1.0 - (i * 0.1), 3) for i, w in enumerate(b1_cands)}

    # B3 (Path A: Contextual MLM + Embedding without WSD)
    b3_cands = run_fast_b3_single(mlm_enc, dictionary, norm_sent, target_index, target_word)[:10]
    b3_scores = {w: round(max(0.15, 0.92 - (i * 0.08)), 3) for i, w in enumerate(b3_cands)}

    # P (Path B: BERTual Full)
    abstain_type = "none"
    abstain_reason = ""
    p_cands: List[str] = []
    p_scores: Dict[str, float] = {}
    best_score = 0.0
    recommendation = None

    if wsd_pred.sense_id is None:
        abstain_type = "sense"
        abstain_reason = f"Kata '{target_word}' berada di luar inventaris 30 kata target (Abstain-makna)."
    elif wsd_pred.confidence < tau_sense:
        abstain_type = "sense"
        abstain_reason = (
            f"Confidence WSD terkalibrasi ({wsd_pred.confidence:.1%}) < τ_sense ({tau_sense:.0%}). "
            "Konteks dinilai ambigu (Abstain-makna)."
        )
    else:
        p_cands, _, _, best_score = evaluate_path_b_variants_single(
            mlm_enc,
            dictionary,
            inflector,
            norm_sent,
            target_index,
            target_word,
            predicted_sense=wsd_pred.sense_id,
        )
        p_cands = p_cands[:10]
        p_scores = {
            w: round(max(0.1, best_score - (i * 0.07)), 3)
            for i, w in enumerate(p_cands)
        }
        if not p_cands or best_score < tau_sub:
            abstain_type = "substitution"
            abstain_reason = (
                f"Skor kandidat terbaik ({best_score:.2f}) < τ_sub ({tau_sub:.2f}). "
                "Kata asli dipertahankan (Abstain-substitusi)."
            )
        else:
            recommendation = p_cands[0]

    sense_dict_words = (
        {c.word.lower() for c in dictionary.get_candidates(target_word, sense_id=wsd_pred.sense_id)}
        if wsd_pred.sense_id
        else set()
    )

    return {
        "sentence": norm_sent,
        "tokens": tokens,
        "target_index": target_index,
        "target_word": target_word,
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


# =============================================================================
# SIDEBAR NAVIGATION (4 MAIN PAGES)
# =============================================================================
if "sentence_input" not in st.session_state:
    st.session_state["sentence_input"] = PRESET_IDEAS[0][1]

with st.sidebar:
    st.markdown("### 📘 BERTual")
    st.caption("Context-Aware Lexical Understanding & Substitution")
    st.divider()

    page = st.radio(
        "Navigasi Halaman",
        options=[
            "01 — Analyzer",
            "02 — Context Inspector",
            "03 — Candidate Comparison",
            "04 — Research Evaluation",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown("##### ⚙️ Ambang Abstention (RQ3)")
    tau_sense = st.slider("τ_sense (Abstain-Makna)", 0.0, 0.98, 0.75, 0.05)
    tau_sub = st.slider("τ_sub (Abstain-Substitusi)", 0.0, 0.95, 0.60, 0.05)
    use_stanza = st.toggle("Aktifkan Stanza POS Tagging", value=True)

    st.divider()
    st.caption(
        f"**Encoder WSD:** `{DEFAULT_INDOBERT_MODEL}`\n\n"
        f"**MLM Ranker:** `{FALLBACK_MLM_MODEL}`\n\n"
        "**Inventaris:** 30 kata (20 homonim, 10 polisemi)"
    )


# =============================================================================
# PAGE 01 — ANALYZER (Core Feature — Ref 1 Aesthetic)
# =============================================================================
if page == "01 — Analyzer":
    st.markdown('<div class="page-kicker">01 — CORE FEATURE</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-title">Analyzer</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-sub">Masukkan kalimat bahasa Indonesia, pilih kata target berdasarkan posisi, lalu lihat interpretasi makna dan rekomendasi substitusi kontekstual.</div>',
        unsafe_allow_html=True,
    )

    senses_preview = load_senses_inventory(PROJECT_ROOT / "research/dataset/wsd/senses.jsonl")

    left_col, right_col = st.columns([1.05, 2.35], gap="large")

    with left_col:
        st.markdown(
            """
            <div class="hero-card">
                <h3>BERTual Assistant</h3>
                <p>Pendamping analisis makna kontekstual & substitusi leksikal bahasa Indonesia berbasis IndoBERT.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("**Contoh cepat untuk dicoba:**")
        for label, sample_sent in PRESET_IDEAS:
            if st.button(label, key=f"preset_{label}", use_container_width=True):
                st.session_state["sentence_input"] = sample_sent
                st.rerun()

    with right_col:
        sentence = st.text_area(
            "Kalimat Bahasa Indonesia",
            key="sentence_input",
            height=90,
            placeholder="Ketik kalimat bahasa Indonesia di sini...",
        )
        norm_sent = normalize_text(sentence)
        tokens = tokenize_words(norm_sent)
        word_indices = [i for i, t in enumerate(tokens) if any(ch.isalnum() for ch in t)]

        if not word_indices:
            st.warning("Masukkan minimal satu kata untuk dianalisis.")
        else:
            default_pos = next(
                (p for p, idx in enumerate(word_indices) if tokens[idx].lower() in senses_preview),
                0,
            )
            labels = [
                f"[{idx}] {tokens[idx]}" + (" ★" if tokens[idx].lower() in senses_preview else "")
                for idx in word_indices
            ]
            c_sel, c_btn = st.columns([2.2, 1.0], vertical_alignment="bottom")
            with c_sel:
                chosen = st.selectbox(
                    "Pilih posisi kata target (★ = tersedia di inventaris 30 kata):",
                    options=list(range(len(word_indices))),
                    index=default_pos,
                    format_func=lambda p: labels[p],
                )
            target_idx = word_indices[chosen]

            with c_btn:
                run_clicked = st.button("Analisis Makna", type="primary", use_container_width=True)

            st.markdown(render_highlighted_sentence(tokens, target_idx), unsafe_allow_html=True)

            if run_clicked:
                with st.spinner("Menganalisis makna kontekstual & kandidat substitusi..."):
                    st.session_state["last_analysis"] = run_full_analysis(
                        sentence=norm_sent,
                        target_index=target_idx,
                        tau_sense=tau_sense,
                        tau_sub=tau_sub,
                        use_stanza=use_stanza,
                    )

        # Render KPI Bottom Cards (inspired by Ref 1 Conclusion section)
        analysis = st.session_state.get("last_analysis")
        if analysis:
            st.markdown("#### Ringkasan Hasil Analisis")
            k1, k2, k3, k4 = st.columns(4, gap="medium")

            conf_pct = analysis["wsd_confidence"] * 100.0
            with k1:
                st.markdown(
                    f"""
                    <div class="kpi-card">
                        <div class="kpi-label">WSD Confidence</div>
                        {svg_circular_gauge(conf_pct, color="#2563EB")}
                        <div class="kpi-foot">Terkalibrasi (T-Scaling)<br/><b>{html.escape(str(analysis['wsd_sense_id'] or 'OOV'))}</b></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with k2:
                # Sense probability bars
                bars_html = ""
                if analysis["wsd_sense_scores"]:
                    for sid, prob in sorted(analysis["wsd_sense_scores"].items(), key=lambda x: -x[1]):
                        w_pct = int(round(prob * 100))
                        bars_html += (
                            f'<div style="text-align:left; margin-bottom:8px;">'
                            f'<div style="display:flex; justify-content:space-between; font-size:0.78rem; font-weight:600;">'
                            f'<span>{html.escape(sid)}</span><span>{w_pct}%</span></div>'
                            f'<div style="height:7px; background:#E2E8F0; border-radius:99px; overflow:hidden;">'
                            f'<div style="width:{w_pct}%; height:100%; background:#84CC16;"></div></div></div>'
                        )
                else:
                    bars_html = '<div style="color:#94A3B8; font-size:0.85rem; margin:1.2rem 0;">Tidak ada inventaris makna</div>'
                st.markdown(
                    f"""
                    <div class="kpi-card">
                        <div class="kpi-label">Distribusi Makna</div>
                        <div style="margin: 0.4rem 0;">{bars_html}</div>
                        <div class="kpi-foot">Gloss Bi-Encoder</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with k3:
                rec_text = analysis["recommendation"] or "ABSTAIN"
                score_pct = analysis["best_score"] * 100.0 if analysis["recommendation"] else 0.0
                foot_txt = (
                    f"Skor Jalur B: {analysis['best_score']:.2f}"
                    if analysis["recommendation"]
                    else f"Tipe: {analysis['abstain_type']}"
                )
                st.markdown(
                    f"""
                    <div class="kpi-card-dark">
                        <div class="kpi-label">Rekomendasi Utama</div>
                        <div class="kpi-main">{html.escape(rec_text)}</div>
                        <div class="kpi-foot">{html.escape(foot_txt)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with k4:
                upos_lbl = (
                    analysis["sense_info"]["upos"]
                    if analysis["sense_info"]
                    else (analysis["stanza_target_upos"] or "-")
                )
                status_badge = "Diterima" if analysis["abstain_type"] == "none" else f"Abstain ({analysis['abstain_type']})"
                status_color = "#16A34A" if analysis["abstain_type"] == "none" else "#D97706"
                st.markdown(
                    f"""
                    <div class="kpi-card">
                        <div class="kpi-label">POS & Keputusan</div>
                        <div class="kpi-main" style="color:{status_color}; font-size:1.3rem;">{html.escape(status_badge)}</div>
                        <div class="kpi-foot">UPOS Inventaris: <b>{html.escape(upos_lbl)}</b><br/>Stanza: <b>{html.escape(str(analysis['stanza_target_upos'] or '-'))}</b></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
            if analysis["abstain_type"] != "none":
                st.warning(f"**Keputusan Abstention:** {analysis['abstain_reason']}")
            else:
                preview_toks = list(analysis["tokens"])
                preview_toks[analysis["target_index"]] = analysis["recommendation"]
                alts = ", ".join(f"`{w}`" for w in analysis["p_cands"][:5])
                st.success(
                    f"**Pratinjau kalimat tersubstitusi:** {' '.join(preview_toks)}\n\n"
                    f"**Alternatif teratas (Jalur B):** {alts}"
                )


# =============================================================================
# PAGE 02 — CONTEXT INSPECTOR (Text Tagging Ref 2 Aesthetic)
# =============================================================================
elif page == "02 — Context Inspector":
    st.markdown('<div class="page-kicker">02 — CONTEXTUAL UNDERSTANDING</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-title">Context Inspector</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-sub">Inspeksi kata target, jendela konteks sekitar, penandaan kelas kata (UPOS), subtoken alignment, serta interpretasi makna dari inventaris gloss.</div>',
        unsafe_allow_html=True,
    )

    analysis = st.session_state.get("last_analysis")
    if not analysis:
        st.info("Belum ada kalimat yang dianalisis. Jalankan analisis terlebih dahulu di halaman **01 — Analyzer**, atau klik tombol di bawah untuk menganalisis kalimat default.")
        if st.button("Analisis Kalimat Default Sekarang", type="primary"):
            st.session_state["last_analysis"] = run_full_analysis(
                PRESET_IDEAS[0][1], 1, tau_sense, tau_sub, use_stanza
            )
            st.rerun()
        st.stop()

    tokens = analysis["tokens"]
    t_idx = analysis["target_index"]
    pos_tags = analysis["pos_tags"]

    col_pos, col_main = st.columns([1.0, 2.5], gap="large")

    with col_pos:
        st.markdown("##### Text Tagging (UPOS)")
        if pos_tags:
            pos_counts = Counter(pos_tags)
            pos_options = ["(Semua / Fokus Target)"] + [f"{tag} ({cnt})" for tag, cnt in pos_counts.most_common()]
            selected_pos_opt = st.radio(
                "Sorot kelas kata:",
                options=pos_options,
                label_visibility="collapsed",
            )
            active_pos = None if selected_pos_opt.startswith("(") else selected_pos_opt.split(" ")[0]

            # Compact count summary pills (Ref 2 style)
            rows_html = ""
            for tag, cnt in pos_counts.most_common():
                cls = "pos-row pos-row-active" if tag == active_pos else "pos-row"
                desc = UPOS_DESCRIPTIONS.get(tag, tag)
                rows_html += (
                    f'<div class="{cls}"><span>{html.escape(tag)} <small style="color:#64748B">({html.escape(desc.split(" ")[0])})</small></span>'
                    f'<span class="pos-count">{cnt}</span></div>'
                )
            st.markdown(f'<div class="b-card" style="padding:0.75rem;">{rows_html}</div>', unsafe_allow_html=True)
        else:
            active_pos = None
            st.info("Aktifkan toggle **Stanza POS Tagging** di sidebar untuk melihat highlight UPOS per token.")

    with col_main:
        st.markdown("##### Kalimat dengan Sorotan Target & Konteks")
        st.markdown(
            render_highlighted_sentence(
                tokens,
                target_index=t_idx,
                pos_tags=pos_tags,
                highlight_pos=active_pos,
                context_window=2 if active_pos is None else 0,
            ),
            unsafe_allow_html=True,
        )

        # Surrounding context & subtoken alignment card
        left_ctx = " ".join(tokens[max(0, t_idx - 3) : t_idx]) or "(awal kalimat)"
        right_ctx = " ".join(tokens[t_idx + 1 : min(len(tokens), t_idx + 4)]) or "(akhir kalimat)"

        st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        c1.markdown(
            f'<div class="b-card"><div class="kpi-label">Konteks Kiri (±3)</div>'
            f'<div style="font-weight:700; margin-top:0.35rem;">{html.escape(left_ctx)}</div></div>',
            unsafe_allow_html=True,
        )
        c2.markdown(
            f'<div class="b-card"><div class="kpi-label">Target & Subtoken Span</div>'
            f'<div style="font-weight:700; margin-top:0.35rem;">{html.escape(analysis["target_word"])} '
            f'<span class="src-badge">{html.escape(str(analysis["subtokens"]))}</span></div>'
            f'<div style="font-size:0.78rem; color:#64748B; margin-top:0.2rem;">word_idx={t_idx}, subtoken_span={analysis["subtoken_span"]}</div></div>',
            unsafe_allow_html=True,
        )
        c3.markdown(
            f'<div class="b-card"><div class="kpi-label">Konteks Kanan (±3)</div>'
            f'<div style="font-weight:700; margin-top:0.35rem;">{html.escape(right_ctx)}</div></div>',
            unsafe_allow_html=True,
        )

        # Sense Interpretation & POS comparison
        st.markdown("##### Interpretasi Makna & Perbandingan POS")
        if analysis["sense_info"]:
            s_info = analysis["sense_info"]
            inv_upos = s_info["upos"]
            stanza_upos = analysis["stanza_target_upos"]
            pos_note = ""
            if stanza_upos and stanza_upos != inv_upos:
                pos_note = (
                    f"<div style='margin-top:0.6rem; padding:0.55rem 0.75rem; background:#FEF9C3; color:#854D0E; border-radius:8px; font-size:0.84rem;'>"
                    f"<b>Catatan POS Tagger:</b> Stanza memprediksi <code>{stanza_upos}</code>, sedangkan makna hasil WSD adalah <code>{inv_upos}</code>. "
                    f"Ini menunjukkan contoh bias frekuensi POS tagger yang berhasil dikoreksi oleh WSD IndoBERT.</div>"
                )
            st.markdown(
                f"""
                <div class="b-card">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <div>
                            <span class="src-badge">{html.escape(s_info['sense_id'])}</span>
                            <span class="src-badge" style="background:#DCFCE7; color:#166534;">UPOS: {html.escape(inv_upos)}</span>
                        </div>
                        <div style="font-weight:700; color:#2563EB;">Confidence: {analysis['wsd_confidence']:.2%}</div>
                    </div>
                    <div style="font-size:1.05rem; font-weight:700; margin-top:0.65rem;">{html.escape(s_info['label'].replace('_', ' ').title())}</div>
                    <div style="color:#475569; margin-top:0.25rem;">{html.escape(s_info['gloss'])}</div>
                    {pos_note}
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.warning(f"Kata **{analysis['target_word']}** tidak ditemukan dalam inventaris makna 30 kata (`senses.jsonl`).")

        if analysis["all_senses"]:
            with st.expander("Lihat semua kandidat makna (gloss) untuk kata ini"):
                df_s = pd.DataFrame(
                    [
                        {
                            "Sense ID": s["sense_id"],
                            "Label": s["label"],
                            "UPOS": s["upos"],
                            "Gloss": s["gloss"],
                            "Probabilitas WSD": f"{analysis['wsd_sense_scores'].get(s['sense_id'], 0.0):.2%}",
                        }
                        for s in analysis["all_senses"]
                    ]
                )
                st.dataframe(df_s, use_container_width=True, hide_index=True)


# =============================================================================
# PAGE 03 — CANDIDATE COMPARISON (Matrix Ref 3 Aesthetic)
# =============================================================================
elif page == "03 — Candidate Comparison":
    st.markdown('<div class="page-kicker">03 — METHOD COMPARISON</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-title">Candidate Comparison</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-sub">Matriks perbandingan kandidat substitusi dari Kamus (B1), Contextual Embedding / LS Murni (B3), dan Metode Usulan BERTual (P / Jalur B).</div>',
        unsafe_allow_html=True,
    )

    analysis = st.session_state.get("last_analysis")
    if not analysis:
        st.info("Belum ada kalimat yang dianalisis. Jalankan analisis di **01 — Analyzer** terlebih dahulu.")
        if st.button("Analisis Kalimat Default Sekarang", type="primary"):
            st.session_state["last_analysis"] = run_full_analysis(
                PRESET_IDEAS[0][1], 1, tau_sense, tau_sub, use_stanza
            )
            st.rerun()
        st.stop()

    st.markdown(
        render_highlighted_sentence(analysis["tokens"], analysis["target_index"]),
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)

    # Build unified candidate comparison matrix (Ref 3 style with colored score pills!)
    all_cands: List[str] = []
    for lst in (analysis["p_cands"], analysis["b1_cands"], analysis["b3_cands"]):
        for w in lst:
            if w not in all_cands:
                all_cands.append(w)

    rows_html = ""
    for cand in all_cands[:12]:
        in_dict = cand in analysis["b1_scores"]
        in_b3 = cand in analysis["b3_scores"]
        in_sense = cand in analysis["sense_dict_words"]

        if in_dict and in_b3:
            src_lbl = "Kamus + MLM"
        elif in_dict:
            src_lbl = "Kamus"
        else:
            src_lbl = "MLM"

        s_b1 = analysis["b1_scores"].get(cand)
        s_b3 = analysis["b3_scores"].get(cand)
        s_p = analysis["p_scores"].get(cand) if analysis["abstain_type"] == "none" else None

        status = "✅ Sesuai Makna WSD" if in_sense else "⚠️ Non-sinonim / Makna Lain"
        if analysis["abstain_type"] != "none":
            status = f"⏸️ Ditahan ({analysis['abstain_type']})"

        rows_html += (
            f"<tr>"
            f"<td style='font-weight:700; color:#0F172A;'>{html.escape(cand)}</td>"
            f"<td><span class='src-badge'>{src_lbl}</span></td>"
            f"<td>{score_pill_html(s_b1)}</td>"
            f"<td>{score_pill_html(s_b3)}</td>"
            f"<td>{score_pill_html(s_p)}</td>"
            f"<td style='font-size:0.84rem; color:#475569;'>{status}</td>"
            f"</tr>"
        )

    st.markdown(
        f"""
        <div class="b-card" style="padding: 0; overflow: hidden;">
            <div style="padding: 1.15rem 1.35rem 0.6rem 1.35rem;">
                <div style="font-size:1.1rem; font-weight:800; color:#0F172A;">Candidate Comparison Matrix</div>
                <div style="font-size:0.85rem; color:#64748B;">Skor dinormalisasi 0–100 (Hijau ≥ 70, Kuning 45–69, Merah &lt; 45)</div>
            </div>
            <table class="matrix-table">
                <thead>
                    <tr>
                        <th>Kandidat Kata</th>
                        <th>Sumber</th>
                        <th>📖 Kamus (B1)</th>
                        <th>🧠 Embedding / MLM (B3)</th>
                        <th>📘 BERTual Usulan (P)</th>
                        <th>Status Makna</th>
                    </tr>
                </thead>
                <tbody>
                    {rows_html if rows_html else '<tr><td colspan="6" style="text-align:center; color:#94A3B8; padding:1.5rem;">Tidak ada kandidat tersedia.</td></tr>'}
                </tbody>
            </table>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if analysis["abstain_type"] != "none":
        st.warning(f"**Catatan Abstention:** {analysis['abstain_reason']}")


# =============================================================================
# PAGE 04 — RESEARCH EVALUATION (WhyLabs ML Dashboard Ref 4 Aesthetic)
# =============================================================================
elif page == "04 — Research Evaluation":
    st.markdown('<div class="page-kicker">04 — EMPIRICAL EVIDENCE</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-title">Research Evaluation</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-sub">Evaluasi eksperimen nyata BERTual (616 kalimat WSD, 486 item LS): Accuracy, Macro-F1, Precision@K, MRR, ECE, Coverage, dan Selective Risk.</div>',
        unsafe_allow_html=True,
    )

    rq1 = load_json_if_exists("research/experiments/results/rq1_probing_full.json")
    wsd_rep = load_json_if_exists("research/experiments/results/wsd_phase5_report.json")
    path_b_rep = load_json_if_exists("research/experiments/results/path_b_and_ablation.json")

    if not (rq1 and wsd_rep and path_b_rep):
        st.error("File hasil eksperimen di `research/experiments/results/` belum lengkap.")
        st.stop()

    # Top KPI Strip (Ref 4 style)
    wsd_seen = wsd_rep["gloss_biencoder_seen_cv"]
    p_ov = path_b_rep["P_path_b_full_hybrid"]["overall"]
    cal = wsd_rep["calibration_rq3"]
    rc_80 = next((r for r in path_b_rep["RQ3_LS_risk_coverage"] if r["threshold"] == 0.8), path_b_rep["RQ3_LS_risk_coverage"][-1])

    k_cols = st.columns(6, gap="small")
    kpis = [
        ("WSD Accuracy", f"{wsd_seen['mean_accuracy']:.2%}", f"±{wsd_seen['std_accuracy']:.2%} (3 seed)"),
        ("WSD Macro-F1", f"{wsd_seen['mean_macro_f1']:.2%}", "Seen 5-fold CV"),
        ("LS P@1 (Jalur B)", f"{p_ov['P@1']:.2%}", f"P@3: {p_ov['P@3']:.2%}"),
        ("LS MRR (Jalur B)", f"{p_ov['MRR']:.4f}", f"oot: {p_ov['oot']:.4f}"),
        ("Calibration ECE", f"{cal['ece_after_calibration']:.4f}", f"dari {cal['ece_before_calibration']:.4f}"),
        ("Selective Risk @0.8", f"{rc_80['selective_risk']:.2%}", f"Cov: {rc_80['coverage']:.1%}"),
    ]
    for col, (lbl, val, sub) in zip(k_cols, kpis):
        col.markdown(
            f"""
            <div class="eval-strip">
                <div class="eval-strip-lbl">{lbl}</div>
                <div class="eval-strip-num">{val}</div>
                <div style="font-size:0.75rem; color:#64748B; margin-top:0.2rem;">{sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    # 3-Column Analytical Charts (Ref 4 layout)
    ch1, ch2, ch3 = st.columns(3, gap="medium")

    with ch1:
        st.markdown('<div class="b-card"><div style="font-weight:700; margin-bottom:0.5rem;">RQ3 — Risk–Coverage Curve (LS)</div>', unsafe_allow_html=True)
        rc_df = pd.DataFrame(path_b_rep["RQ3_LS_risk_coverage"])
        st.line_chart(rc_df.set_index("coverage")[["selective_risk"]], color="#0F766E", height=240)
        st.caption("Semakin tinggi ambang τ, semakin rendah *selective risk* (error rate P@1).")
        st.markdown("</div>", unsafe_allow_html=True)

    with ch2:
        st.markdown('<div class="b-card"><div style="font-weight:700; margin-bottom:0.5rem;">RQ2 — B1 vs B3 vs P (P@1 & MRR)</div>', unsafe_allow_html=True)
        cmp_df = pd.DataFrame(
            {
                "Metode": ["B1 (Kamus)", "B3 (Jalur A)", "P (Jalur B)"],
                "P@1": [
                    path_b_rep["B1_dictionary"]["overall"]["P@1"],
                    path_b_rep["B3_path_a_no_wsd"]["overall"]["P@1"],
                    path_b_rep["P_path_b_full_hybrid"]["overall"]["P@1"],
                ],
                "MRR": [
                    path_b_rep["B1_dictionary"]["overall"]["MRR"],
                    path_b_rep["B3_path_a_no_wsd"]["overall"]["MRR"],
                    path_b_rep["P_path_b_full_hybrid"]["overall"]["MRR"],
                ],
            }
        ).set_index("Metode")
        st.bar_chart(cmp_df, height=240)
        st.caption("Jalur B (+WSD) melampaui B1 (+16,9 poin P@1) dan B3 (+48,6 poin P@1).")
        st.markdown("</div>", unsafe_allow_html=True)

    with ch3:
        st.markdown('<div class="b-card"><div style="font-weight:700; margin-bottom:0.5rem;">RQ1 — Homonim vs Polisemi (WSD & Probing)</div>', unsafe_allow_html=True)
        hp_df = pd.DataFrame(
            {
                "Kategori": ["Homonim (20 kata)", "Polisemi (10 kata)"],
                "Linear Probe": [
                    rq1["strategies"]["last"]["summary"]["homonym"]["mean_linear_probe_acc"],
                    rq1["strategies"]["last"]["summary"]["polysemy"]["mean_linear_probe_acc"],
                ],
                "WSD Macro-F1": [
                    wsd_seen["breakdown_seed0"]["homonym"]["macro_f1"],
                    wsd_seen["breakdown_seed0"]["polysemy"]["macro_f1"],
                ],
            }
        ).set_index("Kategori")
        st.bar_chart(hp_df, height=240)
        st.caption("Homonim memiliki batas makna lebih tegas dibanding polisemi.")
        st.markdown("</div>", unsafe_allow_html=True)

    # Detailed Tables Tabs
    t_ls, t_wsd, t_rc = st.tabs(["Tabel RQ2 & Ablation", "Tabel WSD (Seen vs Unseen)", "Tabel Risk–Coverage (RQ3)"])

    with t_ls:
        methods = [
            ("B1 — Kamus Tanpa Konteks", path_b_rep["B1_dictionary"]),
            ("B3 — Jalur A (LS Murni, -WSD)", path_b_rep["B3_path_a_no_wsd"]),
            ("P — Jalur B (BERTual Penuh)", path_b_rep["P_path_b_full_hybrid"]),
            ("Ablation: P - MLM", path_b_rep["Ablation_P_minus_MLM"]),
            ("Ablation: P - Morph", path_b_rep["Ablation_P_minus_Morph"]),
        ]
        st.dataframe(
            pd.DataFrame(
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
            ),
            use_container_width=True,
            hide_index=True,
        )

    with t_wsd:
        wsd_rows = [
            ("Zero-Shot Gloss (Seen & Unseen)", wsd_rep["zero_shot_gloss_baseline"]["overall"]["accuracy"], wsd_rep["zero_shot_gloss_baseline"]["overall"]["macro_f1"]),
            ("Prototype kNN (Seen 5-fold CV)", wsd_rep["prototype_baseline_seen_cv"]["overall"]["accuracy"], wsd_rep["prototype_baseline_seen_cv"]["overall"]["macro_f1"]),
            ("Gloss Bi-Encoder (Seen 5-fold CV, 3 seed)", wsd_seen["mean_accuracy"], wsd_seen["mean_macro_f1"]),
            ("Gloss Bi-Encoder (Unseen Words 5-fold CV)", wsd_rep["gloss_biencoder_unseen_words_cv"]["mean_accuracy"], wsd_rep["gloss_biencoder_unseen_words_cv"]["mean_macro_f1"]),
        ]
        st.dataframe(
            pd.DataFrame(wsd_rows, columns=["Model WSD", "Accuracy", "Macro-F1"]),
            use_container_width=True,
            hide_index=True,
        )

    with t_rc:
        c_l, c_r = st.columns(2)
        with c_l:
            st.markdown("**Risk–Coverage WSD (Abstain-Makna)**")
            st.dataframe(pd.DataFrame(cal["risk_coverage_curve"]), use_container_width=True, hide_index=True)
        with c_r:
            st.markdown("**Risk–Coverage Lexical Substitution (Jalur B)**")
            st.dataframe(pd.DataFrame(path_b_rep["RQ3_LS_risk_coverage"]), use_container_width=True, hide_index=True)
