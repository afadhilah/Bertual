"""Custom CSS and HTML UI helpers for the 4-page BERTual Streamlit application."""

from __future__ import annotations

import html
from typing import Iterable, List, Optional


APP_CSS = """
<style>
    /* Global canvas & typography */
    .stApp {
        background-color: #F6F8FB;
        color: #0F172A;
    }
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
    }

    /* Page header */
    .page-kicker {
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #2563EB;
        margin-bottom: 0.15rem;
    }
    .page-title {
        font-size: 1.75rem;
        font-weight: 800;
        color: #0F172A;
        margin: 0 0 0.25rem 0;
        line-height: 1.2;
    }
    .page-sub {
        font-size: 0.94rem;
        color: #64748B;
        margin-bottom: 1.25rem;
    }

    /* Clean white card */
    .b-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.2rem 1.35rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        margin-bottom: 1rem;
    }

    /* Hero gradient card (inspired by AI Text Assistant) */
    .hero-card {
        background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 65%, #3B82F6 100%);
        color: #FFFFFF;
        border-radius: 14px;
        padding: 1.3rem 1.35rem;
        margin-bottom: 1rem;
        box-shadow: 0 6px 18px rgba(37, 99, 235, 0.18);
    }
    .hero-card h3 {
        margin: 0 0 0.35rem 0;
        font-size: 1.15rem;
        font-weight: 700;
        color: #FFFFFF;
    }
    .hero-card p {
        margin: 0;
        font-size: 0.86rem;
        color: #DBEAFE;
        line-height: 1.45;
    }

    /* Highlighted sentence viewer (lime highlight like Ref 1) */
    .sentence-box {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.15rem 1.3rem;
        font-size: 1.12rem;
        line-height: 1.85;
        color: #0F172A;
    }
    .tok-target {
        background: #D9F99D;
        color: #1A2E05;
        font-weight: 700;
        padding: 0.15rem 0.5rem;
        border-radius: 6px;
        border: 1px solid #A3E635;
    }
    .tok-pos {
        background: #DBEAFE;
        color: #1D4ED8;
        font-weight: 600;
        padding: 0.12rem 0.45rem;
        border-radius: 6px;
    }
    .tok-ctx {
        background: #F1F5F9;
        color: #334155;
        padding: 0.12rem 0.38rem;
        border-radius: 6px;
    }

    /* KPI bottom cards (Ref 1) */
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.1rem 1.15rem;
        text-align: center;
        min-height: 185px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    .kpi-card-dark {
        background: linear-gradient(145deg, #0F172A 0%, #1E3A8A 65%, #1D4ED8 100%);
        color: #FFFFFF;
        border: none;
        border-radius: 14px;
        padding: 1.1rem 1.15rem;
        text-align: center;
        min-height: 185px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        box-shadow: 0 8px 20px rgba(30, 58, 138, 0.22);
    }
    .kpi-label {
        font-size: 0.85rem;
        font-weight: 600;
        color: #64748B;
    }
    .kpi-card-dark .kpi-label {
        color: #BFDBFE;
    }
    .kpi-main {
        font-size: 1.55rem;
        font-weight: 800;
        color: #0F172A;
        margin: 0.3rem 0;
    }
    .kpi-card-dark .kpi-main {
        color: #FFFFFF;
    }
    .kpi-foot {
        font-size: 0.78rem;
        color: #64748B;
    }
    .kpi-card-dark .kpi-foot {
        color: #CBD5E1;
    }

    /* Comparison matrix table (Ref 3) */
    .matrix-table {
        width: 100%;
        border-collapse: separate;
        border-spacing: 0;
        font-size: 0.92rem;
    }
    .matrix-table th {
        text-align: left;
        padding: 0.85rem 1rem;
        color: #475569;
        font-weight: 700;
        font-size: 0.82rem;
        border-bottom: 1px solid #E2E8F0;
        background: #F8FAFC;
    }
    .matrix-table td {
        padding: 0.8rem 1rem;
        border-bottom: 1px solid #F1F5F9;
        vertical-align: middle;
    }
    .matrix-table tr:hover td {
        background: #F8FAFC;
    }
    .score-pill {
        display: inline-block;
        min-width: 52px;
        text-align: center;
        padding: 0.24rem 0.65rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.82rem;
    }
    .pill-high { background: #DCFCE7; color: #166534; }
    .pill-mid  { background: #FEF9C3; color: #854D0E; }
    .pill-low  { background: #FEE2E2; color: #991B1B; }
    .pill-neu  { background: #F1F5F9; color: #475569; }
    .src-badge {
        display: inline-block;
        padding: 0.16rem 0.52rem;
        border-radius: 6px;
        font-size: 0.74rem;
        font-weight: 600;
        background: #EFF6FF;
        color: #1D4ED8;
    }

    /* POS sidebar pill list (Ref 2) */
    .pos-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.48rem 0.75rem;
        border-radius: 8px;
        margin-bottom: 0.25rem;
        font-size: 0.88rem;
        color: #334155;
    }
    .pos-row-active {
        background: #EFF6FF;
        color: #1D4ED8;
        font-weight: 700;
    }
    .pos-count {
        background: #DBEAFE;
        color: #1D4ED8;
        font-weight: 700;
        font-size: 0.75rem;
        padding: 0.1rem 0.48rem;
        border-radius: 999px;
    }

    /* Metric strip (Ref 4) */
    .eval-strip {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.95rem 1.15rem;
    }
    .eval-strip-num {
        font-size: 1.65rem;
        font-weight: 800;
        color: #0F766E;
        line-height: 1.15;
    }
    .eval-strip-lbl {
        font-size: 0.78rem;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
</style>
"""


def svg_circular_gauge(percent: float, color: str = "#2563EB", track: str = "#E2E8F0", text_color: str = "#0F172A") -> str:
    """Render a crisp circular progress ring (like Ref 1 bottom KPI cards)."""
    pct = max(0.0, min(100.0, float(percent)))
    radius = 34
    circ = 2 * 3.1415926 * radius
    offset = circ * (1.0 - pct / 100.0)
    return (
        f'<svg width="88" height="88" viewBox="0 0 88 88" style="margin: 0 auto; display:block;">'
        f'<circle cx="44" cy="44" r="{radius}" fill="none" stroke="{track}" stroke-width="7"/>'
        f'<circle cx="44" cy="44" r="{radius}" fill="none" stroke="{color}" stroke-width="7" '
        f'stroke-dasharray="{circ:.2f}" stroke-dashoffset="{offset:.2f}" '
        f'stroke-linecap="round" transform="rotate(-90 44 44)"/>'
        f'<text x="44" y="49" text-anchor="middle" font-size="16" font-weight="800" fill="{text_color}">{pct:.0f}%</text>'
        f'</svg>'
    )


def score_pill_html(score: Optional[float]) -> str:
    if score is None:
        return '<span class="score-pill pill-neu">—</span>'
    pct = int(round(max(0.0, min(1.0, score)) * 100))
    if pct >= 70:
        cls = "pill-high"
    elif pct >= 45:
        cls = "pill-mid"
    else:
        cls = "pill-low"
    return f'<span class="score-pill {cls}">{pct}</span>'


def render_highlighted_sentence(
    tokens: List[str],
    target_index: int,
    pos_tags: Optional[List[str]] = None,
    highlight_pos: Optional[str] = None,
    context_window: int = 0,
) -> str:
    """Render inline token pills for Analyzer or Context Inspector."""
    parts: List[str] = []
    for i, tok in enumerate(tokens):
        safe = html.escape(tok)
        if i == target_index:
            parts.append(f'<span class="tok-target">{safe}</span>')
        elif pos_tags and highlight_pos and i < len(pos_tags) and pos_tags[i] == highlight_pos:
            parts.append(f'<span class="tok-pos">{safe}</span>')
        elif context_window > 0 and abs(i - target_index) <= context_window:
            parts.append(f'<span class="tok-ctx">{safe}</span>')
        else:
            parts.append(safe)
    return f'<div class="sentence-box">{" ".join(parts)}</div>'
