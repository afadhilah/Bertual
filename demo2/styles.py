"""Theme, HTML/SVG components and chart helpers for the BERTual Streamlit demo.

Design language: clean light SaaS dashboard
  - Ref 1  -> assistant rail, chat thread, gradient hero, circular-gauge KPI cards
  - Ref 2  -> token highlighting (Text Tagging) + vertical tag menu
  - Ref 3  -> pastel score-pill comparison matrix + segmented tabs
  - Ref 4  -> ML evaluation dashboard (KPI strip, risk-coverage / bar charts)

Conventions
  - Every component returns ONE flat HTML string (see `h`). Streamlit's markdown
    parser turns lines indented by 4+ spaces or separated by blank lines into
    code blocks / broken HTML, so multi-line templates are always collapsed.
  - Components that take `foot` / `body` arguments accept *trusted HTML*; the
    caller is responsible for `esc()`-ing any user- or model-derived text.
"""

from __future__ import annotations

import html
import math
from typing import Dict, Iterable, List, Optional, Sequence

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------
BLUE = "#2563EB"
NAVY = "#1E3A8A"
LIME = "#84CC16"
TEAL = "#0F766E"
AMBER = "#D97706"
GREEN = "#16A34A"
RED = "#DC2626"
SLATE = "#64748B"
CHART_COLORS = [BLUE, LIME, TEAL, AMBER]


def esc(value: object) -> str:
    return html.escape(str(value))


def h(markup: str) -> str:
    """Collapse a multi-line HTML template into a single safe line for st.markdown."""
    return " ".join(line.strip() for line in markup.splitlines() if line.strip())


# ---------------------------------------------------------------------------
# Global CSS
# ---------------------------------------------------------------------------
_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --ink: #0F172A; --muted: #64748B; --soft: #94A3B8;
    --line: #E2E8F0; --canvas: #F4F7FB; --card: #FFFFFF;
    --blue: #2563EB; --navy: #1E3A8A; --lime: #D9F99D; --lime-d: #84CC16;
    --shadow: 0 1px 3px rgba(15,23,42,.05), 0 4px 14px rgba(15,23,42,.03);
}

/* ---------- Canvas ---------- */
.stApp { background: var(--canvas); color: var(--ink);
         font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif; }
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1320px; }
h1, h2, h3, h4, h5 { color: var(--ink); letter-spacing: -0.01em; }

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid var(--line);
    overflow: visible !important;
}
section[data-testid="stSidebar"] > div:first-child,
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    padding-top: 0 !important;
    overflow: visible !important;
}
section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {
    position: static !important;
    padding: 0 !important;
    min-height: 0 !important;
    height: 0 !important;
    margin: 0 !important;
    overflow: visible !important;
}
section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] {
    position: absolute !important;
    top: 1.1rem !important;
    right: -14px !important;
    z-index: 9999 !important;
    display: block !important;
    opacity: 1 !important;
}
section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button {
    width: 28px !important;
    height: 28px !important;
    min-height: 28px !important;
    border-radius: 999px !important;
    background: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    box-shadow: 0 2px 8px rgba(15, 23, 42, .12) !important;
    color: #475569 !important;
    padding: 0 !important;
}
section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button:hover {
    background: #EFF6FF !important;
    border-color: #93C5FD !important;
    color: #1D4ED8 !important;
}
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
    padding: .9rem 1rem 1.2rem 1rem !important;
    margin-top: 0 !important;
}
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
    gap: .5rem;
}
.brand {
    display: flex; align-items: center; gap: .7rem;
    padding: 0 0 .75rem 0; margin-bottom: .1rem;
    border-bottom: 1px solid var(--line);
}
.brand-logo {
    width: 36px; height: 36px; border-radius: 10px; display: grid; place-items: center;
    background: linear-gradient(135deg, #1E3A8A 0%, #3B82F6 100%); color: #fff;
    font-weight: 800; font-size: 1rem; flex-shrink: 0;
    box-shadow: 0 4px 12px rgba(37,99,235,.25);
}
.brand-name { font-weight: 800; font-size: 1.05rem; line-height: 1.15; color: var(--ink); }
.brand-sub { font-size: .7rem; color: var(--muted); line-height: 1.3; }
.side-label {
    font-size: .65rem; font-weight: 700; letter-spacing: .09em; text-transform: uppercase;
    color: var(--soft); margin: .65rem 0 .2rem 0;
}
.side-divider { border: none; border-top: 1px solid #F1F5F9; margin: .4rem 0; }
.side-note { font-size: .74rem; color: var(--muted); line-height: 1.6; }
.side-note code {
    font-size: .69rem; background: #F1F5F9; color: #0F172A;
    padding: .08rem .35rem; border-radius: 5px;
}
.side-status {
    background: #F8FAFC; border: 1px solid var(--line); border-radius: 10px;
    padding: .5rem .7rem; font-size: .78rem; color: var(--muted);
    display: flex; align-items: center; justify-content: space-between; gap: .4rem;
}
.side-status b { color: var(--ink); }
.side-status .side-pill {
    font-size: .68rem; font-weight: 700; color: #1D4ED8; background: #EFF6FF;
    border: 1px solid #BFDBFE; padding: .08rem .42rem; border-radius: 999px; white-space: nowrap;
}

/* Radio -> sleek full-width vertical menu (sidebar nav + POS tag menu) */
.st-key-nav div[role="radiogroup"], .st-key-pos_menu div[role="radiogroup"] {
    gap: .15rem; width: 100%;
}
.st-key-nav [data-testid="stRadioOption"], .st-key-pos_menu [data-testid="stRadioOption"],
.st-key-nav div[role="radiogroup"] > label, .st-key-pos_menu div[role="radiogroup"] > label {
    width: 100% !important; box-sizing: border-box;
    padding: .42rem .72rem !important; border-radius: 9px;
    border: 1px solid transparent; border-left: 3px solid transparent;
    cursor: pointer; transition: all .12s ease; margin: 0 !important;
}
.st-key-nav [data-testid="stRadioOption"]:hover, .st-key-pos_menu [data-testid="stRadioOption"]:hover,
.st-key-nav div[role="radiogroup"] > label:hover, .st-key-pos_menu div[role="radiogroup"] > label:hover {
    background: #F8FAFC;
}
.st-key-nav [data-testid="stRadioOption"] > div > div:first-child,
.st-key-pos_menu [data-testid="stRadioOption"] > div > div:first-child,
.st-key-nav div[role="radiogroup"] > label > div:first-child:not([data-testid]),
.st-key-pos_menu div[role="radiogroup"] > label > div:first-child:not([data-testid]) { display: none; }
.st-key-nav [data-testid="stRadioOption"][data-selected="true"],
.st-key-pos_menu [data-testid="stRadioOption"][data-selected="true"],
.st-key-nav div[role="radiogroup"] > label:has(input:checked),
.st-key-pos_menu div[role="radiogroup"] > label:has(input:checked) {
    background: #EFF6FF; border-color: #DBEAFE; border-left: 3px solid #2563EB;
}
.st-key-nav [data-testid="stRadioOption"][data-selected="true"] p,
.st-key-pos_menu [data-testid="stRadioOption"][data-selected="true"] p,
.st-key-nav div[role="radiogroup"] > label:has(input:checked) p,
.st-key-pos_menu div[role="radiogroup"] > label:has(input:checked) p {
    color: #1D4ED8; font-weight: 700;
}
.st-key-nav div[role="radiogroup"] p, .st-key-pos_menu div[role="radiogroup"] p {
    font-size: .85rem; font-weight: 500; color: #334155; margin: 0;
}
section[data-testid="stSidebar"] .stExpander {
    border: 1px solid var(--line); border-radius: 10px; background: #F8FAFC;
}
section[data-testid="stSidebar"] .stExpander summary p {
    font-size: .78rem; font-weight: 600; color: #334155;
}

/* ---------- Cards (keyed containers: card-*) ---------- */
[class*="st-key-card-"] { background: var(--card); border: 1px solid var(--line); border-radius: 16px;
                          padding: 1.15rem 1.3rem; box-shadow: var(--shadow); }
.card-title { font-size: 1rem; font-weight: 700; color: var(--ink); margin: 0 0 .15rem 0; }
.card-sub { font-size: .8rem; color: var(--muted); margin-bottom: .6rem; }

/* ---------- Native widgets ---------- */
.stButton, .stDownloadButton, .stElementContainer:has(> .stButton) { width: 100%; }
.stButton > button, .stDownloadButton > button {
    width: 100%; border-radius: 11px; font-weight: 600; border: 1px solid var(--line);
    background: #FFFFFF; color: #1E293B; padding: .5rem .9rem; transition: all .12s ease;
}
.stButton > button:hover { border-color: #93C5FD; color: #1D4ED8; background: #F8FAFF; }
.stButton > button[kind="primary"], .stButton > button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(135deg, #1E40AF 0%, #2563EB 100%); color: #fff; border: none;
    box-shadow: 0 6px 16px rgba(37,99,235,.28);
}
.stButton > button[kind="primary"]:hover, .stButton > button[data-testid="stBaseButton-primary"]:hover {
    background: linear-gradient(135deg, #1E3A8A 0%, #1D4ED8 100%); color: #fff;
}
.stTextArea textarea, .stTextInput input {
    border-radius: 12px; border: 1px solid var(--line); background: #FFFFFF; font-size: 1rem; line-height: 1.6;
}
.stTextArea textarea:focus, .stTextInput input:focus { border-color: #60A5FA; box-shadow: 0 0 0 3px rgba(96,165,250,.25); }
div[data-baseweb="select"] > div { border-radius: 12px; border-color: var(--line); background: #FFFFFF; }
.stTextArea label p, .stSelectbox label p, .stSlider label p, .stToggle label p {
    font-size: .8rem; font-weight: 600; color: #475569;
}

/* Quick-idea chips (Ref 1 "Ideas for you") */
.st-key-ideas .stButton > button {
    justify-content: flex-start; text-align: left; border: none; border-radius: 12px;
    padding: .55rem .85rem; font-size: .85rem;
}
.st-key-ideas .stElementContainer:nth-of-type(3n+1) .stButton > button,
.st-key-ideas .element-container:nth-of-type(3n+1) .stButton > button { background: #E0ECFF; color: #1E3A8A; }
.st-key-ideas .stElementContainer:nth-of-type(3n+2) .stButton > button,
.st-key-ideas .element-container:nth-of-type(3n+2) .stButton > button { background: #C9DBFB; color: #1E3A8A; }
.st-key-ideas .stElementContainer:nth-of-type(3n) .stButton > button,
.st-key-ideas .element-container:nth-of-type(3n) .stButton > button { background: #ECFCCB; color: #3F6212; }
.st-key-ideas .stButton > button:hover { filter: brightness(.96); transform: translateX(2px); }

/* Tabs -> segmented control (Ref 3). Covers new (stTab / role=tablist) and older (baseweb) DOMs. */
.stTabs [role="tablist"], .stTabs [data-baseweb="tab-list"] { gap: .2rem; background: #E9EEF6; padding: .3rem; border-radius: 12px; width: fit-content; border: none; }
.stTabs [role="tab"] { height: auto; padding: .45rem 1.05rem; border-radius: 9px; font-weight: 600; color: var(--muted); border: none; }
.stTabs [role="tab"][aria-selected="true"] { background: #FFFFFF; color: var(--ink); box-shadow: 0 1px 4px rgba(15,23,42,.12); }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }

div[data-testid="stAlert"] { border-radius: 12px; }
div[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 12px; overflow: hidden; }
div[data-testid="stExpander"] { background: #FFFFFF; border: 1px solid var(--line); border-radius: 12px; }

/* ---------- Page header ---------- */
.page-head { margin-bottom: 1.15rem; }
.page-kicker { font-size: .74rem; font-weight: 700; letter-spacing: .1em; text-transform: uppercase; color: var(--blue); margin-bottom: .2rem; }
.page-title { font-size: 1.85rem; font-weight: 800; line-height: 1.15; margin: 0 0 .3rem 0; }
.page-sub { font-size: .94rem; color: var(--muted); max-width: 860px; line-height: 1.55; }
.section-title { font-size: .95rem; font-weight: 700; margin: .2rem 0 .6rem 0; }

/* ---------- Hero ---------- */
.hero-card { background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 62%, #4F86F7 100%); color: #fff;
             border-radius: 16px; padding: 1.35rem 1.35rem 1.25rem 1.35rem; margin-bottom: 1.1rem;
             box-shadow: 0 10px 24px rgba(37,99,235,.22); position: relative; overflow: hidden; }
.hero-card::after { content: ""; position: absolute; right: -40px; top: -40px; width: 150px; height: 150px;
                    border-radius: 50%; background: rgba(255,255,255,.08); }
.hero-card h3 { margin: 0 0 .4rem 0; font-size: 1.3rem; font-weight: 800; color: #fff; }
.hero-card p { margin: 0; font-size: .86rem; color: #DBEAFE; line-height: 1.5; position: relative; z-index: 1; }

/* ---------- Chat thread ---------- */
.chat-row { display: flex; gap: .7rem; align-items: flex-start; margin: .4rem 0 .6rem 0; }
.chat-row-user { justify-content: flex-end; }
.avatar { width: 34px; height: 34px; border-radius: 50%; flex: none; display: grid; place-items: center;
          font-weight: 800; font-size: .8rem; }
.avatar-bot { background: linear-gradient(135deg, #1E3A8A, #3B82F6); color: #fff; }
.avatar-user { background: #D9F99D; color: #365314; }
.bubble { border-radius: 16px; padding: .85rem 1.05rem; font-size: .93rem; line-height: 1.65; max-width: 88%; }
.bubble-user { background: #EFF6FF; border: 1px solid #BFDBFE; border-top-right-radius: 4px; color: #0F172A; }
.bubble-bot { background: #FFFFFF; border: 1px solid var(--line); border-top-left-radius: 4px; box-shadow: var(--shadow); max-width: 100%; }
.bot-head { display: flex; align-items: center; gap: .6rem; margin: .8rem 0 .5rem 0; }
.bot-name { font-weight: 700; font-size: .92rem; }
.bot-role { font-size: .75rem; color: var(--muted); }
.bubble-meta { font-size: .74rem; font-weight: 700; color: #1D4ED8; text-transform: uppercase; letter-spacing: .06em; margin-bottom: .3rem; }

/* ---------- Sentence + token highlight (Ref 1 lime / Ref 2 tagging) ---------- */
.sentence-box { background: #FFFFFF; border: 1px solid var(--line); border-radius: 14px; padding: 1.1rem 1.3rem;
                font-size: 1.14rem; line-height: 2.05; color: var(--ink); }
.sentence-inline { font-size: 1.02rem; line-height: 2; }
.tok-target { background: #D9F99D; color: #1A2E05; font-weight: 700; padding: .12rem .5rem; border-radius: 7px; border: 1px solid #A3E635; }
.tok-pos { background: #BFDBFE; color: #1E3A8A; font-weight: 600; padding: .1rem .45rem; border-radius: 7px; }
.tok-ctx { background: #F1F5F9; color: #334155; padding: .1rem .38rem; border-radius: 7px; }
.tok-abstain { background: #FEF3C7; color: #92400E; font-weight: 700; padding: .12rem .5rem; border-radius: 7px; border: 1px solid #F59E0B; }
.tok-replaced { background: #DBEAFE; color: #1E40AF; font-weight: 700; padding: .12rem .5rem; border-radius: 7px; border: 1px solid #60A5FA; }
.tok-tag { font-size: .58rem; font-weight: 800; margin-left: .25rem; opacity: .65; letter-spacing: .03em; }
.legend { display: flex; flex-wrap: wrap; gap: .9rem; font-size: .76rem; color: var(--muted); margin-top: .55rem; }
.legend i { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: .35rem; vertical-align: -1px; }

/* ---------- Chips / badges ---------- */
.chip { display: inline-block; padding: .25rem .7rem; margin: 0 .35rem .35rem 0; border-radius: 999px;
        background: #F1F5F9; color: #334155; font-size: .84rem; font-weight: 600; border: 1px solid var(--line); }
.chip-top { background: #ECFCCB; color: #3F6212; border-color: #BEF264; }
.src-badge { display: inline-block; padding: .16rem .55rem; border-radius: 6px; font-size: .74rem; font-weight: 600;
             background: #EFF6FF; color: #1D4ED8; margin-right: .3rem; }
.badge-ok { background: #DCFCE7; color: #166534; }
.badge-warn { background: #FEF9C3; color: #854D0E; }
.badge-hold { background: #E2E8F0; color: #334155; }
.badge-bad { background: #FEE2E2; color: #991B1B; }

/* ---------- KPI cards (Ref 1 bottom row) ---------- */
.kpi-card, .kpi-card-dark { border-radius: 16px; padding: 1.05rem 1.1rem; text-align: center; min-height: 190px;
                            display: flex; flex-direction: column; justify-content: space-between; }
.kpi-card { background: #FFFFFF; border: 1px solid var(--line); box-shadow: var(--shadow); }
.kpi-card-dark { background: linear-gradient(145deg, #0F172A 0%, #1E3A8A 62%, #1D4ED8 100%); color: #fff;
                 box-shadow: 0 10px 24px rgba(30,58,138,.25); }
.kpi-label { font-size: .84rem; font-weight: 600; color: var(--muted); }
.kpi-card-dark .kpi-label { color: #BFDBFE; }
.kpi-card-dark.compact { min-height: 112px; padding: .9rem 1.1rem; justify-content: center; text-align: left; }
.kpi-card-dark.compact .kpi-main { font-size: 1.2rem; margin: .3rem 0 .25rem 0; }
.kpi-main { font-size: 1.6rem; font-weight: 800; color: var(--ink); margin: .3rem 0; word-break: break-word; }
.kpi-card-dark .kpi-main { color: #fff; }
.kpi-foot { font-size: .78rem; color: var(--muted); line-height: 1.5; }
.kpi-card-dark .kpi-foot { color: #CBD5E1; }
.bar-row { text-align: left; margin-bottom: .55rem; }
.bar-head { display: flex; justify-content: space-between; font-size: .78rem; font-weight: 600; margin-bottom: .2rem; }
.bar-track { height: 7px; background: #E2E8F0; border-radius: 99px; overflow: hidden; }
.bar-fill { height: 100%; border-radius: 99px; background: #BFDBFE; }
.bar-fill-top { background: #84CC16; }

/* ---------- Context cards ---------- */
.ctx-card { min-height: 112px; background: #FFFFFF; border: 1px solid var(--line); border-radius: 14px; padding: 1rem 1.1rem; box-shadow: var(--shadow); height: 100%; }
.ctx-value { font-weight: 700; margin-top: .3rem; font-size: 1rem; word-break: break-word; }
.ctx-meta { font-size: .76rem; color: var(--muted); margin-top: .25rem; }
.sense-card { background: #FFFFFF; border: 1px solid var(--line); border-radius: 14px; padding: 1.1rem 1.25rem; box-shadow: var(--shadow); }
.sense-top { display: flex; justify-content: space-between; align-items: center; gap: 1rem; flex-wrap: wrap; }
.sense-title { font-size: 1.12rem; font-weight: 800; margin-top: .65rem; }
.sense-gloss { color: #475569; margin-top: .25rem; line-height: 1.6; }
.note-warn { margin-top: .8rem; padding: .6rem .8rem; background: #FEF9C3; color: #854D0E; border-radius: 10px; font-size: .84rem; line-height: 1.55; }

/* ---------- Comparison matrix (Ref 3) ---------- */
.table-card { background: #FFFFFF; border: 1px solid var(--line); border-radius: 16px; overflow: hidden; box-shadow: var(--shadow); }
.table-head { padding: 1.15rem 1.4rem .7rem 1.4rem; }
.table-wrap { overflow-x: auto; }
.matrix-table { width: 100%; border-collapse: separate; border-spacing: 0; font-size: .92rem; }
.matrix-table th { text-align: left; padding: .85rem 1.1rem; color: #475569; font-weight: 700; font-size: .8rem;
                   border-top: 1px solid var(--line); border-bottom: 1px solid var(--line); background: #F8FAFC; white-space: nowrap; }
.matrix-table th.c, .matrix-table td.c { text-align: center; }
.matrix-table td { padding: .75rem 1.1rem; border-bottom: 1px solid #F1F5F9; vertical-align: middle; }
.matrix-table tr:last-child td { border-bottom: none; }
.matrix-table tr:hover td { background: #F8FAFC; }
.matrix-table tr.row-top td { background: #F7FEE7; }
.cand { font-weight: 700; color: var(--ink); }
.score-pill { display: inline-block; min-width: 54px; text-align: center; padding: .24rem .7rem; border-radius: 999px; font-weight: 700; font-size: .84rem; }
.pill-high { background: #DCFCE7; color: #166534; }
.pill-mid { background: #FEF9C3; color: #854D0E; }
.pill-low { background: #FEE2E2; color: #991B1B; }
.pill-neu { background: #F1F5F9; color: #94A3B8; }

/* ---------- Evaluation strip (Ref 4) ---------- */
.eval-strip { min-height: 112px; background: #FFFFFF; border: 1px solid var(--line); border-top: 3px solid var(--accent, #0F766E);
              border-radius: 12px; padding: .9rem 1.05rem; box-shadow: var(--shadow); height: 100%; }
.eval-lbl { font-size: .7rem; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: .05em; }
.eval-num { font-size: 1.6rem; font-weight: 800; color: var(--accent, #0F766E); line-height: 1.2; margin-top: .15rem; }
.eval-sub { font-size: .74rem; color: var(--muted); margin-top: .15rem; }

/* ---------- Empty state ---------- */
.empty { text-align: center; padding: 2.2rem 1rem; color: var(--muted); font-size: .92rem; }

@media (max-width: 900px) { .kpi-card, .kpi-card-dark { min-height: auto; } .bubble { max-width: 100%; } }
</style>
"""

APP_CSS = h(_CSS)


# ---------------------------------------------------------------------------
# Basic components
# ---------------------------------------------------------------------------
def page_header(kicker: str, title: str, sub: str) -> str:
    return h(
        f'<div class="page-head"><div class="page-kicker">{esc(kicker)}</div>'
        f'<div class="page-title">{esc(title)}</div><div class="page-sub">{esc(sub)}</div></div>'
    )


def hero_card(title: str, text: str) -> str:
    return h(f'<div class="hero-card"><h3>{esc(title)}</h3><p>{esc(text)}</p></div>')


def card_title(title: str, sub: str = "") -> str:
    sub_html = f'<div class="card-sub">{esc(sub)}</div>' if sub else ""
    return h(f'<div class="card-title">{esc(title)}</div>{sub_html}')


def section_title(text: str) -> str:
    return f'<div class="section-title">{esc(text)}</div>'


def empty_state(text: str) -> str:
    return f'<div class="empty">{esc(text)}</div>'


def sidebar_brand(name: str, subtitle: str) -> str:
    return h(
        f'<div class="brand"><div class="brand-logo">B</div><div>'
        f'<div class="brand-name">{esc(name)}</div><div class="brand-sub">{esc(subtitle)}</div></div></div>'
    )


def side_label(text: str) -> str:
    return f'<div class="side-label">{esc(text)}</div>'


def chip(text: str, top: bool = False) -> str:
    return f'<span class="chip{" chip-top" if top else ""}">{esc(text)}</span>'


def badge(text: str, tone: str = "") -> str:
    """tone: '' (blue) | ok | warn | hold | bad"""
    cls = f"src-badge badge-{tone}" if tone else "src-badge"
    return f'<span class="{cls}">{esc(text)}</span>'


# ---------------------------------------------------------------------------
# Chat thread
# ---------------------------------------------------------------------------
def chat_user_bubble(inner_html: str) -> str:
    return h(
        f'<div class="chat-row chat-row-user"><div class="bubble bubble-user">{inner_html}</div>'
        f'<div class="avatar avatar-user">Anda</div></div>'
    )


def chat_bot_header(name: str = "BERTual", role: str = "Asisten analisis makna & substitusi") -> str:
    return h(
        f'<div class="bot-head"><div class="avatar avatar-bot">B</div><div>'
        f'<div class="bot-name">{esc(name)}</div><div class="bot-role">{esc(role)}</div></div></div>'
    )


def chat_bot_bubble(inner_html: str, meta: str = "") -> str:
    meta_html = f'<div class="bubble-meta">{esc(meta)}</div>' if meta else ""
    return h(f'<div class="chat-row"><div class="bubble bubble-bot">{meta_html}{inner_html}</div></div>')


# ---------------------------------------------------------------------------
# Sentence / token rendering
# ---------------------------------------------------------------------------
_NO_SPACE_BEFORE = {".", ",", ";", ":", "!", "?", ")", "]", "%", "”", '"'}


def render_tokens(
    tokens: Sequence[str],
    target_index: int,
    pos_tags: Optional[Sequence[str]] = None,
    highlight_pos: Optional[str] = None,
    context_window: int = 0,
    show_tags: bool = False,
) -> str:
    """Inline token pills. Target = lime, selected UPOS = blue, ±context window = grey."""
    parts: List[str] = []
    for i, tok in enumerate(tokens):
        safe = esc(tok)
        tag = pos_tags[i] if pos_tags and i < len(pos_tags) else None
        is_word = any(ch.isalnum() for ch in tok)
        tag_html = ""
        if show_tags and tag and (i == target_index or (highlight_pos and tag == highlight_pos)):
            tag_html = f'<sup class="tok-tag">{esc(tag)}</sup>'

        if i == target_index:
            piece = f'<span class="tok-target">{safe}{tag_html}</span>'
        elif highlight_pos and tag == highlight_pos:
            piece = f'<span class="tok-pos">{safe}{tag_html}</span>'
        elif context_window > 0 and is_word and abs(i - target_index) <= context_window:
            piece = f'<span class="tok-ctx">{safe}</span>'
        else:
            piece = safe

        sep = "" if (i > 0 and tok in _NO_SPACE_BEFORE) else " "
        parts.append(sep + piece)
    return "".join(parts).strip()


def render_highlighted_sentence(
    tokens: Sequence[str],
    target_index: int,
    pos_tags: Optional[Sequence[str]] = None,
    highlight_pos: Optional[str] = None,
    context_window: int = 0,
    show_tags: bool = False,
    legend: bool = False,
) -> str:
    inner = render_tokens(tokens, target_index, pos_tags, highlight_pos, context_window, show_tags)
    legend_html = ""
    if legend:
        legend_html = (
            '<div class="legend">'
            '<span><i style="background:#D9F99D;border:1px solid #A3E635"></i>Kata target</span>'
            '<span><i style="background:#F1F5F9"></i>Konteks sekitar</span>'
            '<span><i style="background:#BFDBFE"></i>Kelas kata terpilih</span></div>'
        )
    return h(f'<div class="sentence-box">{inner}{legend_html}</div>')


# ---------------------------------------------------------------------------
# KPI cards
# ---------------------------------------------------------------------------
def svg_circular_gauge(percent: float, color: str = BLUE, track: str = "#E2E8F0", text_color: str = "#0F172A") -> str:
    pct = max(0.0, min(100.0, float(percent)))
    radius = 34
    circ = 2 * math.pi * radius
    offset = circ * (1.0 - pct / 100.0)
    return (
        '<svg width="88" height="88" viewBox="0 0 88 88" style="margin:0 auto;display:block;">'
        f'<circle cx="44" cy="44" r="{radius}" fill="none" stroke="{track}" stroke-width="7"/>'
        f'<circle cx="44" cy="44" r="{radius}" fill="none" stroke="{color}" stroke-width="7" '
        f'stroke-dasharray="{circ:.2f}" stroke-dashoffset="{offset:.2f}" '
        'stroke-linecap="round" transform="rotate(-90 44 44)"/>'
        f'<text x="44" y="49" text-anchor="middle" font-size="16" font-weight="800" fill="{text_color}">{pct:.0f}%</text>'
        "</svg>"
    )


def kpi_gauge_card(label: str, percent: float, foot_html: str, color: str = BLUE) -> str:
    return h(
        f'<div class="kpi-card"><div class="kpi-label">{esc(label)}</div>'
        f"{svg_circular_gauge(percent, color)}<div class=\"kpi-foot\">{foot_html}</div></div>"
    )


def kpi_bars_card(label: str, scores: Dict[str, float], foot: str) -> str:
    if scores:
        ordered = sorted(scores.items(), key=lambda kv: -kv[1])
        rows = ""
        for rank, (sid, prob) in enumerate(ordered):
            w = int(round(max(0.0, min(1.0, prob)) * 100))
            top = " bar-fill-top" if rank == 0 else ""
            rows += (
                f'<div class="bar-row"><div class="bar-head"><span>{esc(sid)}</span><span>{w}%</span></div>'
                f'<div class="bar-track"><div class="bar-fill{top}" style="width:{w}%"></div></div></div>'
            )
    else:
        rows = '<div class="kpi-foot" style="margin:1.4rem 0;">Tidak ada inventaris makna</div>'
    return h(
        f'<div class="kpi-card"><div class="kpi-label">{esc(label)}</div>'
        f'<div style="margin:.4rem 0;">{rows}</div><div class="kpi-foot">{esc(foot)}</div></div>'
    )


def kpi_dark_card(label: str, main: str, foot: str, compact: bool = False) -> str:
    return h(
        f'<div class="kpi-card-dark{" compact" if compact else ""}"><div class="kpi-label">{esc(label)}</div>'
        f'<div class="kpi-main">{esc(main)}</div><div class="kpi-foot">{esc(foot)}</div></div>'
    )


def kpi_status_card(label: str, main: str, color: str, foot_html: str) -> str:
    return h(
        f'<div class="kpi-card"><div class="kpi-label">{esc(label)}</div>'
        f'<div class="kpi-main" style="color:{color};font-size:1.3rem;">{esc(main)}</div>'
        f'<div class="kpi-foot">{foot_html}</div></div>'
    )


def eval_stat(label: str, value: str, sub: str, accent: str = TEAL) -> str:
    return h(
        f'<div class="eval-strip" style="--accent:{accent};"><div class="eval-lbl">{esc(label)}</div>'
        f'<div class="eval-num">{esc(value)}</div><div class="eval-sub">{esc(sub)}</div></div>'
    )


# ---------------------------------------------------------------------------
# Context inspector components
# ---------------------------------------------------------------------------
def ctx_card(label: str, value: str, meta: str = "", value_html: Optional[str] = None) -> str:
    meta_html = f'<div class="ctx-meta">{esc(meta)}</div>' if meta else ""
    val = value_html if value_html is not None else esc(value)
    return h(f'<div class="ctx-card"><div class="kpi-label">{esc(label)}</div><div class="ctx-value">{val}</div>{meta_html}</div>')


def sense_card(
    sense_id: str,
    upos: str,
    confidence: float,
    title: str,
    gloss: str,
    pos_note_html: str = "",
) -> str:
    return h(
        f'<div class="sense-card"><div class="sense-top"><div>{badge(sense_id)}{badge("UPOS: " + upos, "ok")}</div>'
        f'<div style="font-weight:700;color:#2563EB;">Confidence: {confidence:.2%}</div></div>'
        f'<div class="sense-title">{esc(title)}</div><div class="sense-gloss">{esc(gloss)}</div>{pos_note_html}</div>'
    )


def pos_note(stanza_upos: str, inventory_upos: str) -> str:
    return h(
        f'<div class="note-warn"><b>Catatan POS Tagger:</b> Stanza memprediksi <code>{esc(stanza_upos)}</code>, '
        f"sedangkan makna hasil WSD adalah <code>{esc(inventory_upos)}</code>. Ini contoh bias frekuensi POS tagger "
        "yang dikoreksi oleh WSD IndoBERT.</div>"
    )


# ---------------------------------------------------------------------------
# Comparison matrix
# ---------------------------------------------------------------------------
def score_pill_html(score: Optional[float]) -> str:
    if score is None:
        return '<span class="score-pill pill-neu">—</span>'
    pct = int(round(max(0.0, min(1.0, score)) * 100))
    cls = "pill-high" if pct >= 70 else "pill-mid" if pct >= 45 else "pill-low"
    return f'<span class="score-pill {cls}">{pct}</span>'


def matrix_table(rows: Iterable[dict], title: str, subtitle: str, recommended: Optional[str] = None) -> str:
    """rows: dict(cand, source, b1, b3, p, status, tone) — tone in ok|warn|hold."""
    body = ""
    for r in rows:
        is_top = recommended is not None and r["cand"] == recommended
        star = " ★" if is_top else ""
        body += (
            f'<tr class="{"row-top" if is_top else ""}">'
            f'<td class="cand">{esc(r["cand"])}{star}</td>'
            f'<td>{badge(r["source"])}</td>'
            f'<td class="c">{score_pill_html(r["b1"])}</td>'
            f'<td class="c">{score_pill_html(r["b3"])}</td>'
            f'<td class="c">{score_pill_html(r["p"])}</td>'
            f'<td>{badge(r["status"], r.get("tone", ""))}</td></tr>'
        )
    if not body:
        body = f'<tr><td colspan="6">{empty_state("Tidak ada kandidat tersedia.")}</td></tr>'
    return h(
        f'<div class="table-card"><div class="table-head"><div class="card-title">{esc(title)}</div>'
        f'<div class="card-sub">{esc(subtitle)}</div></div><div class="table-wrap"><table class="matrix-table"><thead><tr>'
        '<th>Kandidat</th><th>Sumber</th><th class="c">📖 Kamus (B1)</th><th class="c">🧠 LS Murni (B3)</th>'
        f'<th class="c">📘 BERTual (P)</th><th>Status makna</th></tr></thead><tbody>{body}</tbody></table></div></div>'
    )


# ---------------------------------------------------------------------------
# Charts (Altair ships with Streamlit; every helper returns None on failure
# so the caller can fall back to st.line_chart / st.bar_chart)
# ---------------------------------------------------------------------------
def _style_chart(chart, height: int):
    return (
        chart.properties(height=height, width="container", padding={"left": 4, "right": 8, "top": 8, "bottom": 4})
        .configure_view(strokeWidth=0)
        .configure_axis(
            gridColor="#E2E8F0", domain=False, tickColor="#E2E8F0",
            labelColor="#64748B", titleColor="#475569", labelFontSize=11, titleFontSize=11,
        )
        .configure_legend(labelColor="#475569", labelFontSize=11, symbolType="circle")
    )


def risk_coverage_chart(df, height: int = 250):
    """df columns: coverage, selective_risk (both 0-1); optional: threshold."""
    try:
        import altair as alt

        tooltip = [alt.Tooltip("coverage:Q", format=".1%", title="Coverage"),
                   alt.Tooltip("selective_risk:Q", format=".2%", title="Selective risk")]
        if "threshold" in df.columns:
            tooltip.insert(0, alt.Tooltip("threshold:Q", format=".2f", title="τ"))
        base = alt.Chart(df).encode(
            x=alt.X("coverage:Q", title="Coverage", axis=alt.Axis(format="%"), scale=alt.Scale(zero=False)),
            y=alt.Y("selective_risk:Q", title="Selective risk", axis=alt.Axis(format="%"), scale=alt.Scale(zero=True)),
            tooltip=tooltip,
        )
        area = base.mark_area(color=TEAL, opacity=0.08, line=False)
        line = base.mark_line(color=TEAL, strokeWidth=2.5, point=alt.OverlayMarkDef(filled=True, size=55, color=TEAL))
        return _style_chart(area + line, height)
    except Exception:
        return None


def grouped_bar_chart(
    df,
    category: str,
    series: str,
    value: str,
    label_fmt: str = ".1%",
    axis_fmt: str = "%",
    height: int = 250,
):
    """Long-format df -> grouped bars with value labels (needs Altair >= 5)."""
    try:
        import altair as alt

        order = list(dict.fromkeys(df[series].tolist()))
        base = alt.Chart(df).encode(
            x=alt.X(f"{category}:N", title=None, axis=alt.Axis(labelAngle=0, labelLimit=150),
                    sort=list(dict.fromkeys(df[category].tolist()))),
            xOffset=alt.XOffset(f"{series}:N"),
            y=alt.Y(f"{value}:Q", title=None, scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=axis_fmt)),
            color=alt.Color(f"{series}:N", title=None,
                            scale=alt.Scale(domain=order, range=CHART_COLORS[: len(order)]),
                            legend=alt.Legend(orient="bottom")),
            tooltip=[alt.Tooltip(f"{category}:N", title="Kategori"), alt.Tooltip(f"{series}:N", title="Metrik"),
                     alt.Tooltip(f"{value}:Q", format=".4f", title="Nilai")],
        )
        bars = base.mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
        labels = base.mark_text(dy=-7, fontSize=10, fontWeight=600, color="#334155").encode(
            text=alt.Text(f"{value}:Q", format=label_fmt)
        )
        return _style_chart(bars + labels, height)
    except Exception:
        return None
