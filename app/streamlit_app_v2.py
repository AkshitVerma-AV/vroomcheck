"""Vroomcheck, redesigned dashboard.   streamlit run app/streamlit_app_v2.py

Same stack as the original dashboard (Streamlit + Plotly + vroomcheck.services). Opens on an
overview, gives every vehicle line its own page, and has a Proof page for the back-test.
"""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from vroomcheck import config  # noqa: E402

from api_client import llm, q, ui  # noqa: E402  (the Vroomcheck API when VROOMCHECK_API_URL is set)
from ask_page import render as page_ask  # noqa: E402
from loader import inject_loader  # noqa: E402

st.set_page_config(page_title="Vroomcheck", page_icon=":material/radar:", layout="wide", initial_sidebar_state="collapsed")

BLUE, GREEN, AMBER, VIOLET, RED = "#4f7cf7", "#12a06b", "#e08a1e", "#7c5ce6", "#e5484d"
STATUS = {"EMERGING": ("red", "Emerging"), "WATCH": ("amber", "Watch"), "RECALLED": ("green", "Recalled"),
          "NON-DEFECT": ("gray", "Non-defect")}

CSS = """
<style>
#MainMenu,footer,header[data-testid="stHeader"]{visibility:hidden;height:0}
.block-container{max-width:none;padding-top:1.2rem;padding-bottom:6rem;padding-left:2.2rem;padding-right:2.2rem}
.vc{--card:var(--vc-card);--line:var(--vc-line);--mut:rgba(128,128,128,.95)}

/* ================= visual system: background, glass surfaces, nav, buttons ================= */
:root{--vc-bg:#0a0f1f;--vc-card:rgba(255,255,255,.05);--vc-line:rgba(255,255,255,.11);--vc-text:#e9edf7;
  --vc-shadow:0 10px 30px rgba(0,0,0,.28);--vc-glow1:rgba(79,124,247,.24);--vc-glow2:rgba(124,92,230,.20);--vc-glow3:rgba(20,170,210,.11);--vc-dot:rgba(255,255,255,.07)}
@media (prefers-color-scheme:light){:root{--vc-bg:#f2f5fc;--vc-card:rgba(255,255,255,.80);--vc-line:rgba(25,35,70,.12);--vc-text:#10162a;
  --vc-shadow:0 8px 24px rgba(30,45,95,.09);--vc-glow1:rgba(79,124,247,.22);--vc-glow2:rgba(124,92,230,.15);--vc-glow3:rgba(20,170,210,.11);--vc-dot:rgba(25,35,70,.09)}}
[data-testid="stApp"]{background-color:var(--vc-bg);
  background-image:radial-gradient(1000px 560px at 6% -8%,var(--vc-glow1),transparent 62%),
                   radial-gradient(860px 540px at 100% 0%,var(--vc-glow2),transparent 60%),
                   radial-gradient(1000px 620px at 50% 115%,var(--vc-glow3),transparent 62%),
                   radial-gradient(var(--vc-dot) 1px,transparent 1.3px);
  background-size:auto,auto,auto,26px 26px;background-attachment:fixed}
[data-testid="stHeader"]{background:transparent}
[data-testid="stElementContainer"]:has(style){position:absolute!important;height:0;margin:0;padding:0;overflow:hidden}   /* the invisible style blocks must not add a gap at the top */
::selection{background:rgba(79,124,247,.38)}
*{scrollbar-width:thin;scrollbar-color:rgba(128,128,128,.4) transparent}

/* glass surfaces */
.vc .card,.vc .hero,.vc .ag-strip,.vc .ag-verdict,.vc .brief,.st-key-v2searchbox{backdrop-filter:blur(12px);-webkit-backdrop-filter:blur(12px)}
.vc .card,.vc .ag-strip,.vc .ag-verdict,.vc .brief{box-shadow:var(--vc-shadow)}
.vc .hero{background:linear-gradient(135deg,rgba(79,124,247,.17),rgba(124,92,230,.09) 52%,var(--vc-card));border-color:rgba(79,124,247,.30);box-shadow:var(--vc-shadow)}
.vc .hero h1{background:linear-gradient(95deg,var(--vc-text) 0%,#8fb0ff 52%,#b9a0ff 100%);-webkit-background-clip:text;background-clip:text;color:transparent}
.vc .search-hero h1{background:linear-gradient(95deg,var(--vc-text) 0%,#8fb0ff 55%,#b9a0ff 100%);-webkit-background-clip:text;background-clip:text;color:transparent}
[data-testid="stVerticalBlockBorderWrapper"]{border-radius:16px!important;background:var(--vc-card);backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px);border-color:var(--vc-line)!important}
[data-testid="stExpander"] details{border-radius:14px!important;background:var(--vc-card);border:1px solid var(--vc-line)!important}
[data-testid="stChatMessage"]{backdrop-filter:blur(8px)}

/* the top bar: a floating glass strip that stays put while the page scrolls */
[data-testid="stLayoutWrapper"]:has(>.st-key-topbar){position:sticky;top:0;z-index:60;margin:-1.2rem -2.2rem 1.4rem;width:calc(100% + 4.4rem);max-width:none!important;
  background:color-mix(in srgb,var(--vc-bg) 68%,transparent);backdrop-filter:blur(16px) saturate(150%);-webkit-backdrop-filter:blur(16px) saturate(150%);
  border-bottom:1px solid var(--vc-line)}
.st-key-topbar{padding:12px 2.2rem}

/* segmented controls become soft pills; the main nav gets a gradient highlight */
[role="radiogroup"]:has(>button[data-variant="segmented_control"]){display:inline-flex!important;gap:3px!important;padding:4px;border-radius:999px;background:var(--vc-card);border:1px solid var(--vc-line)}
button[data-variant="segmented_control"]{border:0!important;border-radius:999px!important;background:transparent!important;font-weight:560;transition:background .18s,color .18s,box-shadow .18s}
button[data-variant="segmented_control"]:hover{background:rgba(128,128,128,.16)!important}
.st-key-nav button[data-variant="segmented_control"]{padding:8px 20px!important;font-size:.95rem}
.st-key-nav button[data-variant="segmented_control"][aria-checked="true"]{background:linear-gradient(135deg,#4f7cf7,#7c5ce6)!important;color:#fff!important;box-shadow:0 6px 18px rgba(79,124,247,.5)}

/* buttons: rounded, glassy, with a gradient primary */
button[data-testid="stBaseButton-secondary"],button[data-testid="stBaseButton-secondaryFormSubmit"]{border-radius:12px!important;background:var(--vc-card)!important;border:1px solid var(--vc-line)!important;font-weight:560;
  backdrop-filter:blur(8px);transition:transform .15s ease,box-shadow .15s ease,border-color .15s ease}
button[data-testid="stBaseButton-secondary"]:hover,button[data-testid="stBaseButton-secondaryFormSubmit"]:hover{border-color:rgba(79,124,247,.75)!important;box-shadow:0 8px 22px rgba(79,124,247,.25);transform:translateY(-1px)}
button[data-testid="stBaseButton-primary"],button[data-testid="stBaseButton-primaryFormSubmit"]{border-radius:12px!important;border:0!important;color:#fff!important;font-weight:620;
  background:linear-gradient(135deg,#4f7cf7,#7c5ce6)!important;box-shadow:0 8px 22px rgba(79,124,247,.40);transition:transform .15s ease,box-shadow .15s ease,filter .15s ease}
button[data-testid="stBaseButton-primary"]:hover,button[data-testid="stBaseButton-primaryFormSubmit"]:hover{filter:brightness(1.1);transform:translateY(-1px);box-shadow:0 12px 28px rgba(79,124,247,.55)}
button[data-testid="stBaseButton-primary"]:disabled,button[data-testid="stBaseButton-primaryFormSubmit"]:disabled{opacity:.45;box-shadow:none;transform:none}

/* inputs */
[data-baseweb="input"],[data-baseweb="select"]>div,[data-baseweb="textarea"]{border-radius:12px!important;background:var(--vc-card)!important;border:1px solid var(--vc-line)!important}
[data-baseweb="input"]:focus-within,[data-baseweb="select"]>div:focus-within,[data-baseweb="textarea"]:focus-within{border-color:#4f7cf7!important;box-shadow:0 0 0 3px rgba(79,124,247,.24)}
.vc h1{font-size:2.3rem;line-height:1.15;letter-spacing:-.025em;margin:.2rem 0 .5rem;font-weight:650;padding:0}
.vc h2{font-size:1.3rem;letter-spacing:-.015em;margin:2rem 0 .15rem;font-weight:650;padding:0}
.vc .eyebrow{font-size:.72rem;letter-spacing:.09em;text-transform:uppercase;color:var(--mut);font-weight:650}
.vc .lede{font-size:1.08rem;opacity:.78;max-width:46rem;margin:.2rem 0 1rem}
.vc .sub{opacity:.7;margin:0 0 .8rem}
.vc .card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px 18px}
.vc .hero{background:var(--card);border:1px solid var(--line);border-radius:20px;padding:30px 32px}
.vc .grid{display:grid;gap:12px}
.vc .stat .v{font-size:1.9rem;font-weight:650;letter-spacing:-.02em;line-height:1.1}
.vc .stat .l{opacity:.7;font-size:.85rem;margin-top:3px}
.vc .stat.hot .v{color:#e5484d}
.vc .pill{display:inline-block;padding:2px 10px;border-radius:99px;font-size:.76rem;font-weight:650;white-space:nowrap}
.vc .pill.red{background:rgba(229,72,77,.15);color:#e5484d}.vc .pill.amber{background:rgba(224,138,30,.17);color:#d97706}
.vc .pill.green{background:rgba(18,160,107,.16);color:#12a06b}.vc .pill.gray{background:rgba(128,128,128,.18);color:var(--mut)}
.vc .pill.blue{background:rgba(79,124,247,.16);color:#4f7cf7}
.vc .verdict{display:flex;gap:16px;border-radius:14px;padding:18px 20px;margin:14px 0 18px;border:1px solid}
.vc .verdict .ic{flex:none;width:36px;height:36px;border-radius:11px;display:grid;place-items:center;color:#fff;font-weight:700}
.vc .verdict h3{margin:0 0 2px;font-size:1.05rem;padding:0}.vc .verdict p{margin:0;opacity:.8}
.vc .verdict.red{background:rgba(229,72,77,.1);border-color:rgba(229,72,77,.35)}.vc .verdict.red .ic{background:#e5484d}
.vc .verdict.amber{background:rgba(224,138,30,.1);border-color:rgba(224,138,30,.35)}.vc .verdict.amber .ic{background:#e08a1e}
.vc .verdict.green{background:rgba(18,160,107,.1);border-color:rgba(18,160,107,.35)}.vc .verdict.green .ic{background:#12a06b}
.vc .win{display:flex;gap:10px;padding:11px 14px;background:rgba(18,160,107,.12);border-radius:12px;margin:7px 0;font-size:.93rem}
.vc .quote{border-left:3px solid var(--line);padding:1px 0 1px 12px;margin:9px 0;font-size:.92rem;opacity:.85}
.vc .quote small{display:block;opacity:.65}
.vc .steps{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin-top:18px}
.vc .step{display:flex;gap:11px;font-size:.9rem;opacity:.85}
.vc .step b{flex:none;width:24px;height:24px;border-radius:8px;background:rgba(79,124,247,.16);color:#4f7cf7;display:grid;place-items:center;font-size:.8rem}
.vc .kv{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:10px 0}
.vc .kv div{background:rgba(128,128,128,.1);border-radius:10px;padding:9px 12px}
.vc .kv small{display:block;opacity:.6;font-size:.75rem}.vc .kv b{font-size:1.05rem}
.vc .row{display:flex;align-items:center;gap:14px;padding:12px 4px;border-top:1px solid var(--line)}
.vc .row:first-child{border-top:0}
.vc .row .grow{flex:1;min-width:0}.vc .row .name{font-weight:650}.vc .row .meta{opacity:.65;font-size:.88rem}
.vc .bars .b{display:grid;grid-template-columns:minmax(0,1.6fr) minmax(0,2.4fr) 52px;gap:12px;align-items:center;padding:6px 0;font-size:.9rem}
.vc .track{height:9px;background:rgba(128,128,128,.16);border-radius:6px;position:relative;overflow:hidden}
.vc .f1{position:absolute;inset:0 auto 0 0;background:rgba(79,124,247,.4);border-radius:6px}
.vc .f2{position:absolute;inset:0 auto 0 0;background:#4f7cf7;border-radius:6px}
.vc .cmp{width:100%;border-collapse:collapse;font-size:.92rem}
.vc .cmp th,.vc .cmp td{padding:9px 8px;text-align:right;border-bottom:1px solid var(--line)}
.vc .cmp th:first-child,.vc .cmp td:first-child{text-align:left}
.vc .cmp th{opacity:.6;font-size:.72rem;text-transform:uppercase;letter-spacing:.05em}
.vc .cmp tr.me td{background:rgba(79,124,247,.12);font-weight:650}
.vc .brief{background:rgba(128,128,128,.1);border-radius:12px;padding:12px 16px;margin-top:10px}
.vc .brief li{margin:4px 0}
.vc .pill.violet{background:rgba(124,92,230,.16);color:#7c5ce6}
.vc .meta{opacity:.65;font-size:.85rem}
.vc details.sd{border-bottom:1px solid var(--line);padding:7px 0}.vc details.sd:last-child{border-bottom:0}
.vc details.sd summary{cursor:pointer;display:flex;gap:8px;align-items:center;flex-wrap:wrap;list-style:none}
.vc details.sd summary::-webkit-details-marker{display:none}.vc details.sd .t{margin-left:auto;opacity:.6;font-size:.82rem}
.vc details.sd .body{padding:6px 0 2px 4px;font-size:.9rem;opacity:.9}
.vc .claim{border-left:3px solid #12a06b;padding:6px 12px;margin:10px 0 6px;background:rgba(18,160,107,.07);border-radius:0 10px 10px 0}
.vc .claim.rej{border-left-color:rgba(128,128,128,.6);background:rgba(128,128,128,.08);opacity:.75}
.vc .claim small{display:block;opacity:.75;margin-top:3px}
.vc .ev{padding:10px 0 4px;border-top:1px solid var(--line);font-size:.92rem}
[class*="st-key-v2top"] div[data-testid="stHorizontalBlock"]{align-items:flex-start}
.st-key-nav [data-testid="stButtonGroup"] > div{flex-wrap:wrap;row-gap:6px}   /* tabs wrap instead of hiding in narrow windows */
div[data-testid="stHorizontalBlock"]{align-items:center}
@media(max-width:800px){.vc .steps,.vc .kv{grid-template-columns:1fr 1fr}}

/* ---- Agents ---- */
.vc .ag-strip{display:grid;grid-template-columns:repeat(4,1fr);border:1px solid var(--line);border-radius:16px;background:var(--card);overflow:hidden;margin:4px 0 18px}
.vc .ag-stage{padding:16px 20px;border-left:1px solid var(--line);position:relative}
.vc .ag-stage:first-child{border-left:0}
.vc .ag-stage:not(:last-child):after{content:"→";position:absolute;right:14px;top:14px;opacity:.28}
.vc .ag-stage .k{font-size:.7rem;letter-spacing:.09em;text-transform:uppercase;opacity:.55;font-weight:650}
.vc .ag-stage .n{font-size:1.95rem;font-weight:650;letter-spacing:-.025em;line-height:1.15;margin:3px 0 2px}
.vc .ag-stage .d{opacity:.66;font-size:.83rem;line-height:1.35}
.vc .ag-stage.hot{background:rgba(79,124,247,.11)}.vc .ag-stage.hot .n{color:#4f7cf7}
.vc .ag-sum{font-size:1.05rem;line-height:1.62;opacity:.92;margin:10px 0 6px}
.vc .ag-note{font-size:.88rem;opacity:.8;margin:8px 0 0;padding:8px 12px;background:rgba(128,128,128,.09);border-radius:10px}
.vc .ag-claim{display:flex;gap:11px;padding:11px 0 4px;border-top:1px solid var(--line);line-height:1.5}
.vc .ag-claim .tick{flex:none;width:19px;height:19px;border-radius:50%;background:rgba(18,160,107,.17);color:#12a06b;font-size:.68rem;font-weight:700;display:grid;place-items:center;margin-top:3px}
.vc .ag-action{margin:16px 0 10px;padding:13px 16px;border-radius:12px;background:rgba(79,124,247,.09);border:1px solid rgba(79,124,247,.28);line-height:1.5}
.vc .ag-action .eyebrow{color:#4f7cf7;opacity:1;margin-bottom:3px}
.vc .ag-decided{margin:18px 0 6px;padding:13px 16px;border-radius:12px;border:1px solid var(--line);background:var(--card)}
.vc .ag-decided.green{background:rgba(18,160,107,.1);border-color:rgba(18,160,107,.35)}
.vc .ag-decided.red{background:rgba(229,72,77,.09);border-color:rgba(229,72,77,.32)}
.vc .ag-up{display:flex;gap:11px;align-items:center;padding:9px 10px;border-radius:10px;margin-bottom:4px}
.vc .ag-up.next{background:rgba(79,124,247,.1)}
.vc .ag-up .no{flex:none;width:22px;height:22px;border-radius:7px;background:rgba(128,128,128,.16);display:grid;place-items:center;font-size:.76rem;font-weight:650}
.vc .ag-up.next .no{background:#4f7cf7;color:#fff}
.vc .ag-verdict{padding:22px 26px;border-radius:16px;border:1px solid var(--line);background:var(--card)}
.vc .ag-verdict .line{font-size:1.22rem;line-height:1.5;font-weight:550;letter-spacing:-.01em;margin-top:4px}
.vc .ag-q{display:flex;gap:14px;margin:34px 0 8px}
.vc .ag-q .no{flex:none;width:30px;height:30px;border-radius:10px;background:rgba(79,124,247,.15);color:#4f7cf7;font-weight:700;display:grid;place-items:center;margin-top:2px}
.vc .ag-q h2{margin:0 0 4px;font-size:1.25rem}
.vc .ag-q .take{font-size:1.02rem;font-weight:550;margin:0 0 6px}
[class*="st-key-rqrow_"] button{width:100%;justify-content:flex-start;text-align:left;padding:12px 14px;border-radius:12px;border:1px solid transparent;height:auto;line-height:1.35}
[class*="st-key-rqrow_"] button:hover{background:rgba(128,128,128,.1)}
[class*="st-key-rqrow_"] button p{text-align:left;margin:0 0 2px;font-size:.88rem}
[class*="st-key-rqrow_"] button p:first-child{font-size:.95rem}
[class*="st-key-rqrow_on_"] button{background:rgba(79,124,247,.12);border-color:rgba(79,124,247,.5)}
@media(max-width:800px){.vc .ag-strip{grid-template-columns:1fr 1fr}}

button[data-variant="segmented_control"][aria-checked="true"],button[data-variant="pills"][aria-checked="true"]{border-color:#4f7cf7!important;color:#4f7cf7!important;background:rgba(79,124,247,.13)!important}

/* ---- Ask, as a chat ---- */
div[data-testid="stChatMessage"]{border-radius:18px;padding:16px 20px;margin-bottom:12px;border:1px solid transparent}
div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]){background:rgba(79,124,247,.10);border-color:rgba(79,124,247,.24)}
div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]){background:var(--secondary-background-color);border-color:rgba(128,128,128,.22)}
.vc .ask-q{font-size:1.04rem;line-height:1.5}
.vc .ask-ans{font-size:1.28rem;font-weight:600;line-height:1.45;letter-spacing:-.01em;margin:2px 0 10px}
div[data-testid="stChatInput"]{border-radius:16px}
[data-testid="stChatMessageAvatarUser"]{background:#4f7cf7!important}
[data-testid="stChatMessageAvatarAssistant"]{background:#7c5ce6!important}

/* ---- overview cards, search, chat bubble ---- */
[class*="st-key-v2case_"] button,[class*="st-key-v2sym_"] button{width:100%;height:132px;display:flex;align-items:flex-start;justify-content:flex-start;text-align:left;padding:16px 18px;border-radius:14px;border:1px solid rgba(128,128,128,.25);background:var(--secondary-background-color);line-height:1.4}
[class*="st-key-v2sym_"] button{height:112px}
[class*="st-key-v2case_"] button:hover,[class*="st-key-v2sym_"] button:hover{border-color:#4f7cf7;background:rgba(79,124,247,.08)}
[class*="st-key-v2case_"] button p,[class*="st-key-v2sym_"] button p{text-align:left;margin:0 0 6px;font-size:.88rem;opacity:.75}
[class*="st-key-v2case_"] button p:first-child,[class*="st-key-v2sym_"] button p:first-child{font-size:1.02rem;opacity:1}
.st-key-v2searchbox{border-radius:18px!important;background:var(--secondary-background-color)}
.vc .search-hero{padding:6px 0 14px}
.vc .search-hero h1{font-size:2.6rem}
.vc .search-empty{margin-top:22px;padding:28px;border:1px dashed rgba(128,128,128,.35);border-radius:16px;text-align:center;opacity:.7}
.vc .sim{width:70px;height:7px;border-radius:5px;background:rgba(128,128,128,.2);overflow:hidden}
.vc .sim i{display:block;height:100%;background:#4f7cf7;border-radius:5px}
.st-key-chatfab{position:fixed;right:28px;bottom:28px;z-index:999;width:auto!important}
.st-key-chatfab button{border-radius:999px!important;background:#4f7cf7!important;color:#fff!important;border:0!important;padding:12px 22px!important;font-weight:650;box-shadow:0 10px 28px rgba(79,124,247,.5)}
.st-key-chatfab button:hover{background:#3f6be6!important}
div[data-testid="stPopoverBody"]:has(.ask-panel){min-width:min(480px,92vw);max-height:86vh}

/* card-style buttons: text blocks start at the left edge */
[class*="st-key-rqrow_"] button>div,[class*="st-key-v2case_"] button>div,[class*="st-key-v2sym_"] button>div{width:100%;justify-content:flex-start!important;text-align:left}
[class*="st-key-rqrow_"] button [data-testid="stMarkdownContainer"],[class*="st-key-v2case_"] button [data-testid="stMarkdownContainer"],[class*="st-key-v2sym_"] button [data-testid="stMarkdownContainer"]{width:100%;text-align:left}

[class*="st-key-rqrow_"] button>div>span,[class*="st-key-v2case_"] button>div>span,[class*="st-key-v2sym_"] button>div>span{width:100%;justify-content:flex-start!important;align-items:flex-start!important;gap:12px}
[class*="st-key-rqrow_"] button [data-testid="stMarkdownContainer"],[class*="st-key-v2case_"] button [data-testid="stMarkdownContainer"],[class*="st-key-v2sym_"] button [data-testid="stMarkdownContainer"]{flex:1}

.vc.brand{display:flex;align-items:center;gap:10px;line-height:1}
.vc.brand svg{flex:none}
.vc.brand .word{font-size:1.28rem;font-weight:500;letter-spacing:-.025em}
.vc.brand .word b{font-weight:750;color:#4f7cf7}
</style>
"""

ACR = {"BMW", "GMC", "MG", "FIAT"}


def _part(w: str) -> str:
    return w if (any(c.isdigit() for c in w) or len(w) <= 2 or w in ACR) else w[:1] + w[1:].lower()


def nice(s: str) -> str:
    import re
    return "".join(p if re.fullmatch(r"[\s/-]+", p) else _part(p) for p in re.split(r"([\s/-]+)", str(s or "")))


def vlabel(mk: str, md: str) -> str:
    return f"{nice(mk)} {nice(md)}"


def esc(x) -> str:
    return html.escape(str(x if x is not None else ""))


def nf(n) -> str:
    return "–" if n is None or pd.isna(n) else f"{int(round(float(n))):,}"


def dt(s) -> str:
    return "–" if not s else pd.Timestamp(s).strftime("%b %Y")


def dfull(s) -> str:
    return "–" if not s else pd.Timestamp(s).strftime("%b %d, %Y").replace(" 0", " ")


def pill(st_: str) -> str:
    c, l = STATUS.get(st_, ("gray", st_))
    return f'<span class="pill {c}">{l}</span>'


def H(markup: str) -> None:
    """Render HTML inside the .vc scope. Lines are stripped so Markdown never sees an indented code block."""
    body = "".join(line.strip() for line in markup.strip().splitlines())
    st.markdown(f'<div class="vc">{body}</div>', unsafe_allow_html=True)


def go_to(page: str, make: str | None = None, model: str | None = None) -> None:
    st.session_state.page, st.session_state.make, st.session_state.model = page, make, model
    st.query_params.clear()
    st.query_params["p"] = page
    if make:
        st.query_params["make"], st.query_params["model"] = make, model


# ------------------------------------------------------------------ data
@st.cache_data(ttl=900, show_spinner=False)
def d_overview():
    return ui.overview()


@st.cache_data(ttl=1800, show_spinner=False)
def d_vehicles():
    return pd.DataFrame(ui.vehicles())


@st.cache_data(ttl=900, show_spinner=False)
def d_vehicle(mk, md):
    return ui.vehicle(mk.upper(), md.upper())


@st.cache_data(ttl=900, show_spinner=False)
def d_cluster(cid):
    return ui.cluster(cid)


@st.cache_data(ttl=1800, show_spinner=False)
def d_proof():
    return ui.proof()


# ------------------------------------------------------------------ charts
def timeline(monthly: list[dict], events: list[dict], months_back: int | None, expected=None, height=300):
    df = pd.DataFrame(monthly)
    if df.empty:
        return go.Figure()
    df["month"] = pd.to_datetime(df["month"]).dt.tz_localize(None)
    df = df.set_index("month")["n"].asfreq("MS", fill_value=0).reset_index()
    if months_back:
        df = df.tail(months_back)
    lo, hi = df.month.min(), df.month.max()
    fig = go.Figure()
    fig.add_bar(x=df.month, y=df.n, marker_color=BLUE, name="Complaints", hovertemplate="%{x|%b %Y}: %{y} complaints<extra></extra>")
    ymax = max(4, float(df.n.max()))
    if expected:
        e = pd.DataFrame(expected)
        e["month"] = pd.to_datetime(e["month"]).dt.tz_localize(None)
        e = e[(e.month >= lo) & (e.month <= hi)]
        fig.add_scatter(x=e.month, y=e.v, mode="lines", name="Expected level", line=dict(color="#8a93a1", dash="dot", width=2),
                        hovertemplate="expected %{y:.1f}<extra></extra>")
        ymax = max(ymax, float(e.v.max()) if len(e) else 0)
    cfg = {"recall": (GREEN, "Recall issued"), "probe": (VIOLET, "NHTSA investigation"), "alert": (AMBER, "Vroomcheck alert")}
    lane = {"alert": 1.08, "probe": 1.18, "recall": 1.28}
    for kind, (col, name) in cfg.items():
        ev = [x for x in events if x["kind"] == kind and lo <= pd.Timestamp(x["month"]).tz_localize(None) <= hi]
        if not ev:
            continue
        xs = [pd.Timestamp(x["month"]).tz_localize(None) for x in ev]
        top = ymax * lane[kind]
        lx, ly = [], []
        for x in xs:
            lx += [x, x, None]
            ly += [0, top, None]
        dense = len(xs) > 12
        fig.add_scatter(x=lx, y=ly, mode="lines", hoverinfo="skip", showlegend=False,
                        line=dict(color=col, width=1 if dense else 1.5, dash="dot" if kind == "probe" else "solid"), opacity=.4 if dense else .75)
        fig.add_scatter(x=xs, y=[ymax * lane[kind]] * len(xs), mode="markers", name=name, marker=dict(color=col, size=11, line=dict(color="white", width=1.5)),
                        text=[x["label"] for x in ev], hovertemplate="%{text}<extra></extra>")
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=10, b=0), bargap=.2, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      showlegend=False, dragmode=False, hovermode="closest",
                      xaxis=dict(showgrid=False, fixedrange=True),
                      yaxis=dict(gridcolor="rgba(128,128,128,.18)", range=[0, ymax * 1.4], fixedrange=True))
    return fig


FLAG_COLORS = ["#4f7cf7", "#a855f7", "#0ea5a4", "#e08a1e", "#ec4899", "#64748b"]


def flagged_timeline(d: dict, recalls: list[dict], height=330):
    """Only the complaint patterns we flagged before their recall: bars per pattern, alert and recall markers, head-start band."""
    fm = pd.DataFrame(d["flagged_monthly"])
    fig = go.Figure()
    if fm.empty or not recalls:
        return fig
    fm["month"] = pd.to_datetime(fm["month"]).dt.tz_localize(None)
    lo, hi, ymax, seen = None, None, 4.0, set()
    for i, r in enumerate(recalls):
        g = fm[fm.cluster_id == r["cluster_id"]]
        if g.empty:
            continue
        col = FLAG_COLORS[i % len(FLAG_COLORS)]
        info = d["flagged_info"].get(r["cluster_id"], {})
        name = f"{nice(r['component_tops'].split('|')[0])}: {', '.join(str(info.get('keywords', '')).split(',')[:2])}"
        if r["cluster_id"] not in seen:      # several recalls can share one complaint pattern: draw its bars once
            seen.add(r["cluster_id"])
            fig.add_bar(x=g.month, y=g.n, name=name, marker_color=col, hovertemplate=name + "<br>%{x|%b %Y}: %{y} complaints<extra></extra>")
        a, rc = pd.Timestamp(r["first_alert_month"]).tz_localize(None), pd.Timestamp(r["recall_date"]).tz_localize(None)
        fig.add_vrect(x0=a, x1=rc, fillcolor=AMBER, opacity=.08, line_width=0)
        fig.add_vline(x=a, line_color=AMBER, line_width=1.5)
        fig.add_vline(x=rc, line_color=GREEN, line_width=1.5)
        fig.add_scatter(x=[a], y=[0], mode="markers", marker=dict(color=AMBER, size=12, line=dict(color="white", width=1.5)), showlegend=False,
                        hovertemplate=f"We would have alerted {dt(r['first_alert_month'])}<br>{round(r['lead_months'])} months before the recall<extra></extra>")
        fig.add_scatter(x=[rc], y=[0], mode="markers", marker=dict(color=GREEN, size=12, line=dict(color="white", width=1.5)), showlegend=False,
                        hovertemplate=f"Recall {r['campno']} issued {dfull(r['recall_date'])}<extra></extra>")
        lo = min(lo, a) if lo is not None else a
        hi = max(hi, rc) if hi is not None else rc
        ymax = max(ymax, float(g[(g.month >= a - pd.DateOffset(months=6)) & (g.month <= rc + pd.DateOffset(months=6))].n.max() or 0))
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=10, b=0), barmode="stack", bargap=.2, plot_bgcolor="rgba(0,0,0,0)",
                      paper_bgcolor="rgba(0,0,0,0)", showlegend=len(seen) > 1, legend=dict(orientation="h", y=-0.2, x=0, font=dict(size=11)), dragmode=False,
                      xaxis=dict(showgrid=False, fixedrange=True, range=[lo - pd.DateOffset(months=8), hi + pd.DateOffset(months=8)]),
                      yaxis=dict(gridcolor="rgba(128,128,128,.18)", range=[0, ymax * 1.2], fixedrange=True))
    return fig


def legend_panel(focused: bool) -> str:
    def item(color, shape, title, text):
        sh = f'<span style="flex:none;width:12px;height:12px;border-radius:{"50%" if shape == "dot" else "3px"};background:{color};margin-top:4px"></span>'
        return f'<div style="display:flex;gap:10px;margin-bottom:12px">{sh}<div><b style="font-size:.88rem">{title}</b><div style="opacity:.7;font-size:.82rem">{text}</div></div></div>'
    items = [item(BLUE, "sq", "Complaints per month", "Reports owners filed with NHTSA that month.")]
    if focused:
        items += [item(AMBER, "dot", "Our alert (back-test)", "First month our detector would have fired, replaying history."),
                  item(GREEN, "dot", "Recall issued", "The date NHTSA published the recall."),
                  item("rgba(224,138,30,.25)", "sq", "Head start", "Time between our alert and the recall.")]
    else:
        items += [item(AMBER, "dot", "Vroomcheck alert", "A month our detector flagged unusually fast growth."),
                  item(VIOLET, "dot", "NHTSA investigation", "The agency opened a formal probe."),
                  item(GREEN, "dot", "Recall issued", "The date NHTSA published a recall.")]
    return '<div class="card" style="padding:14px 16px"><div class="eyebrow" style="margin-bottom:10px">How to read this</div>' + "".join(items) + '</div>'


def chart(fig, key=None, target=None):
    """Axis charts: mouse-wheel zoom and drag-to-pan along the time (x) axis, with zoom in, zoom out and reset buttons always shown."""
    fig.update_layout(dragmode="pan")
    fig.update_xaxes(fixedrange=False)
    fig.update_yaxes(fixedrange=True)
    cfg = {"displayModeBar": True, "scrollZoom": True, "displaylogo": False, "doubleClick": "reset+autosize",
           "modeBarButtons": [["pan2d", "zoomIn2d", "zoomOut2d", "resetScale2d"]]}
    (target or st).plotly_chart(fig, width="stretch", config=cfg, key=key)


def ring(pct: float, height=190):
    fig = go.Figure(go.Pie(values=[pct, 100 - pct], hole=.74, sort=False, direction="clockwise", marker_colors=[GREEN, "rgba(128,128,128,.2)"],
                           textinfo="none", hoverinfo="skip", showlegend=False))
    fig.add_annotation(text=f"<b>{pct:.0f}%</b>", showarrow=False, font=dict(size=30))
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def spark_fig(vals):
    fig = go.Figure(go.Scatter(y=vals, mode="lines", line=dict(color=RED, width=2.2), hoverinfo="skip"))
    fig.update_layout(height=44, margin=dict(l=0, r=0, t=2, b=2), xaxis=dict(visible=False), yaxis=dict(visible=False),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    return fig


# ------------------------------------------------------------------ pages


def page_vehicles():
    v = d_vehicles()
    H(f"""<div class="eyebrow">Every vehicle line</div><h1>All vehicles</h1>
    <p class="lede">{nf(len(v))} makes and models, MY2015 and newer. Vehicles with no alert are included: knowing a pattern is <em>not</em> there is part of the picture.</p>""")
    c1, c2, c3 = st.columns([3, 2, 2])
    flt = c1.segmented_control("Show", ["All", "Emerging", "Watch", "No alerts"], default="All", label_visibility="collapsed")
    q = c2.text_input("Filter", placeholder="Filter by make or model", label_visibility="collapsed")
    sort = c3.selectbox("Sort", ["Most complaints", "Most recalls"], label_visibility="collapsed")
    if flt == "Emerging":
        v = v[v.emerging > 0]
    elif flt == "Watch":
        v = v[(v.watch > 0) & (v.emerging == 0)]
    elif flt == "No alerts":
        v = v[(v.watch == 0) & (v.emerging == 0)]
    for t in q.lower().split():
        v = v[(v.make + " " + v.model).str.lower().str.contains(t, regex=False)]
    v = v.sort_values("complaints" if sort == "Most complaints" else "recalls", ascending=False).reset_index(drop=True)
    view = pd.DataFrame({
        "Vehicle": [vlabel(a, b) for a, b in zip(v.make, v.model)],
        "Status": ["🔴 Emerging" if e else "🟠 Watch" if w else "No alerts" for e, w in zip(v.emerging, v.watch)],
        "Model years": [f"{a}–{b}" for a, b in zip(v.min_my, v.max_my)],
        "Complaints": v.complaints.astype(int), "Crashes": v.crashes.astype(int), "Fires": v.fires.astype(int),
        "Recalls": v.recalls.astype(int)})
    st.caption(f"{len(view):,} vehicles. Select a row to open it.")
    ev = st.dataframe(view, hide_index=True, width="stretch", height=560, on_select="rerun", selection_mode="single-row",
                      column_config={"Complaints": st.column_config.ProgressColumn(format="%d", min_value=0, max_value=int(max(1, view.Complaints.max())))})
    if ev.selection.rows:
        r = v.iloc[ev.selection.rows[0]]
        go_to("vehicle", r.make, r.model)
        st.rerun()


def verdict_html(d) -> str:
    em = [a for a in d["alerts"] if a["status"] == "EMERGING"]
    wt = [a for a in d["alerts"] if a["status"] == "WATCH"]
    name = vlabel(d["make"], d["model"])
    if em:
        kw = " and ".join(em[0]["keywords"].split(",")[:2])
        return (f'<div class="verdict red"><div class="ic">!</div><div><h3>{len(em)} emerging pattern{"s" if len(em) > 1 else ""} with no recall yet</h3>'
                f'<p>Owners of the {esc(name)} are reporting {esc(kw)} problems at a rate rising faster than the fleet explains. Review the evidence below.</p></div></div>')
    if wt:
        return (f'<div class="verdict amber"><div class="ic">i</div><div><h3>Worth watching: {len(wt)} pattern{"s" if len(wt) > 1 else ""} showing early activity</h3>'
                f'<p>Nothing has crossed the alert line for the {esc(name)}, but {esc(wt[0]["keywords"].split(",")[0])} complaints are being tracked.</p></div></div>')
    return (f'<div class="verdict green"><div class="ic">✓</div><div><h3>No unusual complaint patterns detected</h3>'
            f'<p>Complaint volume for the {esc(name)} is in line with what we would expect. This is a statistical signal, not a guarantee of safety: '
            f'it only reflects what owners have reported to NHTSA.</p></div></div>')


def page_vehicle(mk: str, md: str):
    d = d_vehicle(mk, md)
    st.button("← All vehicles", on_click=go_to, args=("vehicles",), key="back")
    if not d:
        st.warning("No complaint data for that vehicle line.")
        return
    t = d["totals"]
    H(f"""<h1>{esc(vlabel(d['make'], d['model']))}</h1>
    <span style="opacity:.6">Model years {t['min_my']}–{t['max_my']} · data through {dfull(d['data_through'])}</span>{verdict_html(d)}
    <div class="grid" style="grid-template-columns:repeat(6,1fr)">{''.join(
        f'<div class="card stat"><div class="v">{nf(v)}</div><div class="l">{l}</div></div>' for l, v in
        [("Complaints", t["complaints"]), ("Crashes", t["crashes"]), ("Fires", t["fires"]), ("Injuries", t["injured"]), ("Deaths", t["deaths"]), ("Recalls", t["recalls"])])}</div>""")

    # timeline
    events = [{"month": r["recall_date"], "kind": "recall", "label": f"Recall {r['campno']} ({dfull(r['recall_date'])}): {nice(r['component_tops'].split('|')[0])}"} for r in d["recalls"]]
    events += [{"month": i["opened_date"], "kind": "probe", "label": f"NHTSA {i['investigation_type']} opened {dfull(i['opened_date'])}"} for i in d["investigations"] if i.get("opened_date")]
    events += [{"month": a["first_spike_month"], "kind": "alert", "label": f"Vroomcheck alert: {', '.join(a['keywords'].split(',')[:2])} ({dt(a['first_spike_month'])})"} for a in d["alerts"] if a.get("first_spike_month")]
    flagged = sorted([r for r in d["recalls"] if r.get("flagged") and (r.get("lead_months") or 0) > 0 and r.get("cluster_id")],
                     key=lambda r: -r["lead_months"])
    H('<h2>What owners have reported over time</h2><p class="sub">Complaints per month. Scroll to zoom, drag to pan sideways, and use the buttons on the chart to zoom or reset.</p>')
    c1, c2 = st.columns([1.2, 1])
    view = c1.segmented_control("View", ["All complaints", "Only issues we flagged before a recall"], default="All complaints",
                                label_visibility="collapsed", disabled=not flagged) or "All complaints"
    if not flagged:
        c2.caption("No issue on this vehicle was flagged ahead of a recall in the back-test.")
    chart_col, side_col = st.columns([3.2, 1.1])
    if view.startswith("Only") and flagged:
        labels = {"All flagged issues": None} | {f"{nice(r['component_tops'].split('|')[0])} · recall {r['campno']} ({dt(r['recall_date'])})": r for r in flagged}
        which = c2.selectbox("Issue", list(labels), index=1 if len(labels) > 1 else 0, label_visibility="collapsed")
        chosen = flagged if labels[which] is None else [labels[which]]
        with chart_col:
            chart(flagged_timeline(d, chosen), key="ft")
        with side_col:
            H(legend_panel(True))
    else:
        rng = c2.segmented_control("Range", ["5 years", "10 years", "All"], default="5 years", label_visibility="collapsed") or "5 years"
        with chart_col:
            chart(timeline(d["monthly"], events, {"5 years": 60, "10 years": 120}.get(rng)), key="tl")
        with side_col:
            H(legend_panel(False))

    if flagged:
        H(f"""<h2>Issues we flagged before the recall</h2>
        <p class="sub">{len(flagged)} on this vehicle. These come from a <b>back-test</b>: the complaints and recall dates are real records, but Vroomcheck was not running at the time.
        We replayed the complaints in date order and recorded the first month our detector would have fired.</p>""")
        cols = st.container(key="v2top_flagged").columns(2)
        for i, r in enumerate(flagged):
            info = d["flagged_info"].get(r["cluster_id"], {})
            with cols[i % 2]:
                H(f"""<div class="card" style="margin-bottom:12px"><span class="pill green">{round(r['lead_months'])} months before the recall</span>
                <h3 style="margin:8px 0 2px;font-size:1.02rem">{esc(nice(r['component_tops'].split('|')[0]))}</h3>
                <div style="opacity:.6;font-size:.85rem;margin-bottom:8px">{esc(', '.join(str(info.get('keywords', '')).split(',')[:4]))}</div>
                <div style="font-size:.9rem"><b>Our alert:</b> {dt(r['first_alert_month'])} after {nf(r['pre_recall_complaints'])} complaints<br>
                <b>Recall {esc(r['campno'])}:</b> {dt(r['recall_date'])}</div>
                <p style="opacity:.75;font-size:.85rem;margin:8px 0 0">{esc((r.get('defect_summary') or '')[:170])}…</p></div>""")
        H('<p class="sub" style="font-size:.82rem">Known limit: the pattern groups use the full complaint history, including some filed after the recall, so the grouping has seen slightly more than a live system would. The alert test itself only uses data up to each month.</p>')

    left, right = st.columns(2)
    mx = max([c["complaints"] for c in d["components"]] or [1])
    with left:
        H('<h2>What owners complain about</h2><p class="sub">Complaints by component. Dark bar = last 12 months.</p>')
        H('<div class="card bars">' + "".join(
            f'<div class="b"><span>{esc(nice(c["component"]))}</span><div class="track"><div class="f1" style="width:{100*c["complaints"]/mx:.1f}%"></div>'
            f'<div class="f2" style="width:{100*c["last_12m"]/mx:.1f}%"></div></div><span style="text-align:right">{nf(c["complaints"])}</span></div>' for c in d["components"]) + "</div>")
    with right:
        H('<h2>By model year</h2><p class="sub">Which years generate the most complaints.</p>')
        my = pd.DataFrame(d["model_years"])
        fig = go.Figure(go.Bar(x=my.model_year.astype(str), y=my.complaints, marker_color=BLUE, hovertemplate="MY%{x}: %{y:,} complaints<extra></extra>"))
        fig.update_layout(height=250, margin=dict(l=0, r=0, t=6, b=0), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                          yaxis=dict(gridcolor="rgba(128,128,128,.18)"), bargap=.25)
        chart(fig)

    # patterns
    H('<h2>Patterns we are tracking</h2>')
    if not d["alerts"]:
        H('<p class="sub">No complaint clusters met the minimum size for this vehicle line.</p>')
    else:
        H('<p class="sub">Each is a group of similar complaints. Pick one for the evidence and an AI summary.</p>')
        opts = {f"{STATUS.get(a['status'], ('', a['status']))[1]} · {', '.join(a['keywords'].split(',')[:3])} · {nice(a['top_component'])} ({a['size']})": a for a in d["alerts"]}
        pick = st.selectbox("Pattern", list(opts), label_visibility="collapsed")
        show_cluster(opts[pick])

    # recalls
    H(f'<h2>Recalls on record</h2><p class="sub">{nf(t["recalls"])} recall campaigns, most recent first.</p>')
    for r in d["recalls"][:12]:
        tag = f" · flagged {round(r['lead_months'])} months early" if r.get("flagged") and (r.get("lead_months") or 0) > 0 else ""
        with st.expander(f"{r['campno']} · {nice(r['component_tops'].split('|')[0])} · {dfull(r['recall_date'])}{tag}"):
            st.markdown(f"**Defect.** {r['defect_summary']}\n\n**Risk.** {r['consequence_summary']}\n\n**Fix.** {r['remedy_summary']}")
            st.caption(f"MY{r['my_from']}–{r['my_to']} · {nf(r['potentially_affected'])} vehicles potentially affected")
    if not d["recalls"]:
        H('<p class="sub">No recalls on record for this line.</p>')

    H('<h2>Latest owner complaints</h2>' + "".join(
        f'<div class="quote"><small>{dfull(c["received_date"])} · MY{c["model_year"]} · {esc(nice(c["primary_component"]))}'
        f'{" · crash" if c["is_crash"] else ""}{" · fire" if c["is_fire"] else ""}{f" · {c['injured']} injured" if c["injured"] else ""}</small>{esc(c["narrative"])}…</div>'
        for c in d["recent_complaints"]))


def show_cluster(a: dict):
    c = d_cluster(a["cluster_id"])
    if not c:
        return
    k, b = c["cluster"], c["brief"]
    yrs = k.get("affected_model_years") or f"{k['min_model_year']}–{k['max_model_year']}"
    H(f"""<div class="card"><div style="display:flex;gap:10px;align-items:center">{pill(k['status'])}<b>{esc(', '.join(k['keywords'].split(',')[:3]))}</b><span style="opacity:.6">· {esc(nice(k['top_component']))}</span></div>
    <div class="kv"><div><small>Complaints</small><b>{nf(k['size'])}</b></div><div><small>Crashes / fires</small><b>{nf(k['n_crash'])} / {nf(k['n_fire'])}</b></div>
    <div><small>Injuries / deaths</small><b>{nf(k['n_injured'])} / {nf(k['n_deaths'])}</b></div><div><small>Affected model years</small><b>{esc(yrs)}</b></div></div>
    <p style="margin:0;opacity:.8">{f"Linked to <b>recall {esc(k['matched_campno'])}</b> ({dt(k['matched_recall_date'])})." if k.get('matched_campno') else "No recall matched to this pattern yet."}</p></div>""")
    ev = []
    sp = [m for m in c["monthly"] if m.get("is_spike")]
    if sp:
        ev.append({"month": sp[0]["month"], "kind": "alert", "label": f"First alert {dt(sp[0]['month'])}"})
    if k.get("matched_recall_date"):
        ev.append({"month": k["matched_recall_date"], "kind": "recall", "label": f"Recall {k['matched_campno']} {dfull(k['matched_recall_date'])}"})
    exp = [{"month": m["month"], "v": (m.get("expected_3m") or 0) / 3} for m in c["monthly"]]
    chart(timeline(c["monthly"], ev, 72, expected=exp, height=250), key="cl" + a["cluster_id"])
    if b:
        rej = len(b.get("rejected_claims") or [])
        claims = "".join(f"<li>{esc(x['text'])} <small style='opacity:.55'>{esc(', '.join(x.get('citations', [])))}</small></li>" for x in b.get("claims", []))
        H(f"""<div class="brief"><b>AI summary</b> <span class="pill {'amber' if rej else 'green'}">{len(b.get('claims', []))} claims verified · {rej} rejected</span>
        <p>{esc(b.get('summary'))}</p><ul>{claims}</ul>{f"<p><b>Suggested action:</b> {esc(b['recommended_action'])}</p>" if b.get('recommended_action') else ''}</div>""")
    else:
        H('<div class="brief" style="opacity:.7">No AI summary generated for this pattern yet.</div>')
    H('<h3 style="margin:16px 0 0;font-size:1rem">Representative complaints</h3>' + "".join(
        f'<div class="quote"><small>{dfull(x["received_date"])} · MY{x["model_year"]}{" · crash" if x["is_crash"] else ""}{" · fire" if x["is_fire"] else ""}'
        f'{" · high harm" if x["why"] == "highest harm" else ""}</small>{esc((x["narrative"] or "")[:420])}…</div>' for x in c["complaints"][:4]))


def page_proof(inline: bool = False):
    p = d_proof()
    s = p["summary"]
    names = {"poisson": ("Balanced", "Default. Fewest false alarms."), "either": ("Sensitive", "Catches the most recalls."),
             "paper": ("Fleet-normalised", "The research-paper method alone.")}
    order = [k for k in ["poisson", "either", "paper"] if any(r["detector"] == k for r in p["detectors"])]
    H(f"""<div class="eyebrow">Proof</div><{"h2" if inline else "h1"}>If we had been running, we would have flagged {nf(s['flagged_early'])} recalls before they happened</{"h2" if inline else "h1"}>
    <p class="lede">We replayed {nf(s['recalls_in_scope'])} real recalls since 2017. For the {nf(s['recalls_detectable'])} with enough complaint history to detect,
    we checked whether our alert fired before NHTSA's recall did.</p>""")
    mode = st.segmented_control("Detector", order, default="poisson", format_func=lambda k: names[k][0], label_visibility="collapsed") or "poisson"
    r = next(x for x in p["detectors"] if x["detector"] == mode)
    how = {
        "poisson": ("Compares a complaint pattern with its own recent past: the last 3 months against a 12-month baseline, adjusted for how fast the rest of that vehicle line is growing, then runs a statistical test. It fires when a pattern grows faster than normal.",
                    "Our default. It raises the fewest alerts, so analysts have the least to review, but it catches fewer recalls than the wider modes."),
        "either": ("Raises an alert if either Balanced or Fleet-normalised fires. It casts the widest net.",
                   "Catches the most recalls, but roughly twelve times as many alerts need review, so most of them will not turn into recalls."),
        "paper": ("The research method from NHTSA paper ESV26-289. It compares a vehicle's share of complaints for one component with the rest of the fleet, and only fires after the share stays high for about six months. A best-seller is not flagged just for having many complaints.",
                  "Catches more recalls and earlier than Balanced, but it keeps flagging vehicle-and-component pairs that stay elevated for years, so alert volume is high."),
    }[mode]
    H(f"""<div class="card" style="margin:6px 0 14px"><div class="eyebrow" style="margin-bottom:6px">What {esc(names[mode][0])} does</div>
    <p style="margin:0 0 8px">{how[0]}</p><p style="margin:0 0 8px;opacity:.8"><b>Trade-off.</b> {how[1]}</p>
    <div style="opacity:.65;font-size:.85rem">In the back-test: caught {nf(r['flagged_early'])} of {nf(r['recalls_detectable'])} detectable recalls early, median {r['median_lead_months']:.0f} months ahead, {r['alert_months_per_1000']:.0f} alert-months per 1,000.</div></div>""")
    c1, c2, c3 = st.columns([1.3, 1, 1])
    with c1:
        with st.container(border=True):
            a, b = st.columns([1, 1.2])
            a.plotly_chart(ring(r["pct_flagged_of_detectable"]), width="stretch", config={"displayModeBar": False})
            b.markdown(f"<div class='vc'><div class='eyebrow'>Caught early</div><div class='stat'><div class='v'>{nf(r['flagged_early'])} of {nf(r['recalls_detectable'])}</div>"
                       f"<div class='l'>detectable recalls flagged before the recall date</div></div><p class='sub' style='margin-top:10px;font-size:.85rem'>{names[mode][1]}</p></div>", unsafe_allow_html=True)
    with c2:
        H(f"""<div class="card stat" style="height:100%"><div class="eyebrow">Typical head start</div><div class="v">{r['median_lead_months']:.0f} months</div>
        <div class="l">median time between our alert and the recall</div></div>""")
    with c3:
        H(f"""<div class="card stat" style="height:100%"><div class="eyebrow">Alert volume</div><div class="v">{r['alert_months_per_1000']:.0f}</div>
        <div class="l">alert-months per 1,000 vehicle-months. Lower means less to review.</div></div>""")

    H('<h2>How early did we catch them?</h2><p class="sub">Recalls we flagged in advance, by months of warning (Balanced mode).</p>')
    h = pd.DataFrame(p["histogram"])
    fig = go.Figure(go.Bar(x=h.bucket, y=h.n, marker_color=BLUE, text=h.n, textposition="outside", hovertemplate="%{y} recalls flagged %{x} months early<extra></extra>"))
    fig.update_layout(height=280, margin=dict(l=0, r=0, t=20, b=0), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", bargap=.25,
                      xaxis_title="months before the recall", yaxis=dict(visible=False))
    chart(fig)

    H('<h2>Real examples</h2><p class="sub">Large recalls where owners were already reporting the problem long before the announcement.</p>')
    cols = st.container(key="v2top_examples").columns(2)
    for i, b in enumerate(p["best_catches"]):
        with cols[i % 2].container(border=True):
            H(f"""<span class="pill green">{round(b['lead_months'])} months early</span>
            <h3 style="margin:8px 0 4px;font-size:1.05rem">{esc(vlabel(b['make'], b['model']))}: {esc(nice(b['component_tops'].split('|')[0]))}</h3>
            <p class="sub" style="font-size:.9rem;margin:0 0 6px">{esc((b.get('consequence_summary') or '')[:150])}</p>
            <div style="opacity:.6;font-size:.85rem">Alert {dt(b['first_alert_month'])} → recall {dt(b['recall_date'])} · {nf(b['potentially_affected'])} vehicles</div>""")
            st.button("Open vehicle", key=f"ex{i}", on_click=go_to, args=("vehicle", b["make"], b["model"]))

    H("""<p class="sub" style="margin-top:12px">Known limits: clusters use full-history complaints, so grouping has seen some post-recall data (the spike test itself is strictly causal),
    and only about 28% of complaints land in a cluster. Every AI-written claim must cite a real record, enforced by a verifier.</p>""")



# ------------------------------------------------------------------ extra business cases
@st.cache_data(ttl=600, show_spinner=False)
def d_vin(vin: str):
    return q.vin_check(vin)


@st.cache_data(ttl=600, show_spinner=False)
def d_q(fn: str, *args):
    return getattr(q, fn)(*args)


def valid_vin(v: str) -> bool:
    import re
    return bool(re.fullmatch(r"[A-HJ-NPR-Z0-9]{17}", v))


def page_vin():
    H("""<div class="eyebrow">Business case: check a car you own or are about to buy</div><h1>Check any car by VIN</h1>
    <p class="lede">Enter a 17-character VIN. We decode it with NHTSA, list the recalls issued for that model year, and show what other owners of the same
    model year report that no recall covers yet.</p>""")
    with st.form("vinform", border=False):
        c1, c2 = st.columns([4, 1])
        vin = c1.text_input("VIN", value=st.session_state.get("vin", ""), placeholder="e.g. 5YJ3E1EA7KF000000", label_visibility="collapsed", max_chars=17)
        submitted = c2.form_submit_button("Check VIN", type="primary", width="stretch")
    if submitted:
        st.session_state.vin = vin.strip().upper()
    vin = st.session_state.get("vin", "")
    if not vin:
        H('<div class="card" style="opacity:.8">Try the example <b>5YJ3E1EA7KF000000</b> (a 2019 Tesla Model 3), or paste the VIN from a dashboard plate, a registration or an insurance card.</div>')
        return
    if not valid_vin(vin):
        st.warning("A VIN has 17 letters and digits, and never uses I, O or Q. Check it and try again.")
        return
    try:
        with st.spinner("Decoding the VIN with NHTSA…"):
            r = d_vin(vin)
    except Exception:
        st.error("Couldn't reach NHTSA to decode that VIN. Check your connection and try again.")
        return
    v = r["vehicle"]
    if "error" in r:
        st.error(f"{r['error']}. NHTSA said: {v.get('error_text')}")
        return
    rec, pats, comp = r["recalls"], r["unrecalled_patterns"], r["complaints_by_component"]
    live, wh = r["live_recall_count"], len(rec)
    em = pats[pats.status == "EMERGING"] if len(pats) else pats
    name = f"{v['model_year']} {vlabel(v['make'], v.get('warehouse_model') or v['model'])}"
    if len(em):
        tone, ic, head = "red", "!", f"{len(em)} complaint pattern{'s' if len(em) > 1 else ''} on this model year with no recall yet"
        body = f"Owners of the {esc(name)} report {esc(' and '.join(str(em.iloc[0].keywords).split(',')[:2]))} problems at a rate rising faster than the fleet explains."
    elif wh:
        tone, ic, head = "amber", "i", f"{wh} recall{'s' if wh > 1 else ''} issued for this model year"
        body = "Recalls are issued per model year, not per car. Confirm whether this exact VIN has an open recall on NHTSA's recall lookup or with a dealer."
    else:
        tone, ic, head = "green", "✓", "No recalls and no unusual complaint patterns on record"
        body = "This reflects public NHTSA data only. It is not a guarantee of safety."
    sync = ('<span class="pill green">Matches live NHTSA</span>' if live == wh else f'<span class="pill amber">Live NHTSA lists {live}</span>')
    H(f"""<h2 style="margin-top:1.4rem">{esc(name)}</h2><span style="opacity:.65">{esc(v.get('body_class') or '')} · VIN {esc(v['vin'])}</span>
    <div class="verdict {tone}"><div class="ic">{ic}</div><div><h3>{head}</h3><p>{body}</p></div></div>
    <div class="grid" style="grid-template-columns:repeat(4,1fr)">
    <div class="card stat"><div class="v">{wh}</div><div class="l">recalls on record {sync}</div></div>
    <div class="card stat"><div class="v">{len(pats)}</div><div class="l">patterns no recall covers yet</div></div>
    <div class="card stat"><div class="v">{nf(comp.complaints.sum() if len(comp) else 0)}</div><div class="l">complaints for this model year</div></div>
    <div class="card stat"><div class="v">{nf(comp.injured.sum() if len(comp) else 0)}</div><div class="l">injuries reported</div></div></div>""")
    left, right = st.columns([1.15, 1])
    with left:
        H('<h2>Recalls for this model year</h2>')
        if not wh:
            H('<p class="sub">None on record.</p>')
        for t in rec.itertuples():
            flag = " · DO NOT DRIVE" if str(t.do_not_drive).lower() in ("yes", "true", "y") else ""
            with st.expander(f"{t.campno} · {nice(str(t.component_tops).split('|')[0])} · {dfull(t.recall_date)}{flag}"):
                st.markdown(f"**Defect.** {t.defect_summary}\n\n**Risk.** {t.consequence_summary}\n\n**Fix.** {t.remedy_summary}")
    with right:
        H('<h2>What owners of this model year report</h2><p class="sub">Complaints by component.</p>')
        if len(comp):
            c = comp.head(10).iloc[::-1]
            fig = go.Figure(go.Bar(y=[nice(x) for x in c.component], x=c.complaints, orientation="h", marker_color=BLUE,
                                   hovertemplate="%{y}: %{x} complaints<extra></extra>"))
            fig.update_layout(height=380, margin=dict(l=0, r=0, t=4, b=0), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                              dragmode=False, xaxis=dict(gridcolor="rgba(128,128,128,.18)", fixedrange=True), yaxis=dict(fixedrange=True))
            chart(fig)
    H('<h2>Reported by owners, not covered by a recall</h2><p class="sub">Complaint patterns on this model year that have not been matched to a recall.</p>')
    if not len(pats):
        H('<p class="sub">No patterns on record.</p>')
    for t in pats.itertuples():
        H(f"""<div class="card" style="margin-bottom:10px;display:flex;gap:14px;align-items:center">{pill(t.status)}
        <div style="flex:1"><b>{esc(', '.join(str(t.keywords).split(',')[:3]))}</b>
        <div style="opacity:.65;font-size:.88rem">{esc(nice(t.top_component))} · {t.size} complaints · {t.n_crash} crashes · {t.n_fire} fires · {t.n_injured} injured</div></div></div>""")
    st.button("Open the full vehicle page", on_click=go_to, args=("vehicle", v["make"], v.get("warehouse_model") or v["model"]))






# ------------------------------------------------------------------ AI agents: Agent Console, Review queue, Evaluation
# The same features as the original dashboard's agent pages, drawn in this dashboard's style.

def Hs(markup: str) -> None:
    """Like H, but keeps a space where a line breaks, so wrapped sentences stay readable."""
    body = " ".join(line.strip() for line in markup.strip().splitlines())
    st.markdown(f'<div class="vc">{body}</div>', unsafe_allow_html=True)

INVESTIGATION_TYPES = {"PE": "Preliminary evaluation", "EA": "Engineering analysis", "RQ": "Recall query",
                       "DP": "Defect petition", "AQ": "Audit query"}
EVIDENCE_KINDS = [("R-", "Similar recalls", "No similar recall was found."),
                  ("T-", "Service bulletins", "No matching manufacturer bulletin was found."),
                  ("I-", "NHTSA investigations", "No NHTSA investigation was found for this vehicle.")]
STEP_INFO = {   # pill colour, name, what the step does
    "investigator": ("blue", "Investigator", "Reads the alert and its typical complaints."),
    "plan": ("blue", "Plan", "Decides which tool to use first, and why."),
    "reflect": ("blue", "Reflect", "Reads the last result and decides the next tool, or to stop."),
    "replan": ("blue", "Re-plan", "Looks for evidence that would settle the rejected claims, or stops."),
    "tool": ("violet", "Tool", "Runs one read-only tool on the warehouse or Pinecone."),
    "writer": ("amber", "Writer", "Writes the brief from the gathered evidence, citing every claim."),
    "revise": ("amber", "Revise", "Sends the rejected claims back to the planner with the verifier's reasons."),
    "verifier_agent": ("green", "Verifier", "Checks each claim against its cited evidence."),
    "publish": ("gray", "Publish", "Saves the verified brief."),
    "signal_agent": ("blue", "Signal", "Collects the alert's statistics and key complaints."),
    "retrieval_agent": ("violet", "Retrieval", "Finds similar past recalls, bulletins and investigations."),
    "drafting_agent": ("amber", "Drafting", "Writes the brief, citing evidence for every claim."),
}
STEP_STATUS = {"ok": ("green", "ok"), "retry": ("amber", "sent back"), "rejected_claims": ("amber", "claims rejected"),
               "bad_input": ("red", "bad input"), "error": ("red", "error"), "stopped": ("gray", "stopped"),
               "duplicate": ("gray", "repeat skipped"), "guardrail": ("amber", "guardrail")}
RISK = {"HIGH": "red", "MEDIUM": "amber", "LOW": "green"}
REVIEW = {"waiting": ("blue", "Waiting for review"), "approved": ("green", "Approved · published"),
          "rejected": ("red", "Rejected"), "sent_back": ("violet", "Sent back")}
EVAL_COLORS = {"light": ("#257de0", "#f47230"), "dark": ("#338ced", "#e76624")}   # validated categorical pair


def _plain(v) -> str | None:
    s = "" if v is None else str(v).strip()
    return None if s in ("", "None", "nan", "NaT", "False") else s


def _pc(colour: str, text) -> str:
    return f'<span class="pill {colour}">{esc(text)}</span>'


@st.cache_data(ttl=600, show_spinner=False)
def d_alerts():
    return q.list_alerts("EMERGING", None, 500)


def _demo() -> dict | None:
    try:
        return json.loads((Path(__file__).resolve().parent / "demo_run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _load_run(run_id: str, demo: dict | None):
    if demo and run_id == demo["run_id"]:
        return pd.DataFrame(demo["steps"]), demo["brief"]
    return q.run_steps(run_id), q.load_run_brief(run_id)


def _evidence_line(rid: str, e: dict) -> tuple[str, str]:
    if rid.startswith("R-"):
        n = _plain(e.get("vehicles_affected"))
        bits = [dfull((_plain(e.get("date")) or "")[:10] or None), nice(_plain(e.get("makes")) or ""),
                nice(_plain(e.get("component")) or ""), f"{int(float(n)):,} vehicles" if n else None]
        desc = _plain(e.get("defect")) or _plain(e.get("text")) or ""
    elif rid.startswith("T-"):
        bits = [dfull((_plain(e.get("date")) or "")[:10] or None), nice(_plain(e.get("component")) or "")]
        desc = _plain(e.get("text")) or ""
    else:
        from vroomcheck.agents.graph import investigation_status
        recall = _plain(e.get("led_to_recall") or e.get("recall"))
        recall = recall[2:] if recall and recall.startswith("R-") else recall
        status = investigation_status(_plain(e.get("opened")), _plain(e.get("closed")), recall)
        bits = [INVESTIGATION_TYPES.get(rid[2:4], "Investigation"), nice(_plain(e.get("component")) or ""), status]
        desc = (_plain(e.get("subject")) or _plain(e.get("text")) or "").replace(status, "").strip(" .")
    desc = desc if len(desc) <= 160 else desc[:157].rstrip() + "…"
    return " · ".join(b for b in bits if b and b != "–"), desc


def _record_popover(rid: str, e: dict, label: str, width="content"):
    with st.popover(label, width=width):
        st.caption(" · ".join(f"{k.replace('_', ' ')}: {v}" for k, v in e.items()
                              if k not in ("text", "type", "selected_as") and _plain(v)))
        st.write(_plain(e.get("text")) or "No text stored for this record.")


def ag_timeline(steps: pd.DataFrame) -> None:
    rows = []
    for s in steps.itertuples():
        colour, name, purpose = STEP_INFO.get(s.agent, ("gray", s.agent, ""))
        sc, sl = STEP_STATUS.get(s.status, ("gray", s.status))
        summary, error, raw = (v if isinstance(v, str) else "" for v in (s.output_summary, s.error, s.input))
        inp = json.loads(raw) if raw else {}
        tool = esc(s.tool) if s.agent == "tool" else f'<code>{esc(s.tool)}</code>'
        tokens = f"{int(s.tokens_in):,} in · {int(s.tokens_out):,} out tokens" if (s.tokens_in or s.tokens_out) else ""
        body = "".join(x for x in (
            f"<div>{esc(purpose)}</div>",
            f"<div style='margin-top:4px'>{esc(summary.split(': ', 1)[-1])}</div>" if summary else "",
            f"<div class='meta'>{tokens}</div>" if tokens else "",
            f"<div class='meta' style='color:#e5484d'>{esc(error)}</div>" if error else "",
            "<div class='meta'>Input: " + esc(" · ".join(f"{k} = {v}" for k, v in inp.items())) + "</div>" if inp else ""))
        rows.append(f"""<details class="sd" {"open" if s.status != "ok" else ""}><summary>{_pc(colour, name)}<b>{s.step}.</b> {tool}
        {_pc(sc, sl) if s.status != "ok" else ""}<span class="t">{s.seconds:.1f} s</span></summary><div class="body">{body}</div></details>""")
    Hs('<div class="card">' + "".join(rows) + "</div>")




def ag_compare(run_a: str, run_b: str, labels: dict, demo: dict | None) -> None:
    def facts(run_id, steps, b):
        b, none = b or {}, "brief not kept"
        return {"Agent": "Investigator" if run_id.startswith("investigate") else "Quick brief", "Steps": len(steps),
                "Tool calls": int((steps.agent == "tool").sum()), "Guardrail steps": int((steps.status == "guardrail").sum()),
                "Revisions": int((steps.agent == "revise").sum()),
                "Tokens": f"{int(steps.tokens_in.sum() + steps.tokens_out.sum()):,}", "Time": f"{steps.seconds.sum():.0f} s",
                "Risk level": b.get("risk_level") or (none if not b else "–"),
                "Model years": ", ".join(str(y) for y in b.get("affected_model_years") or []) or "–",
                "Verified claims": len(b.get("claims", [])) if b else none,
                "Rejected claims": len(b.get("rejected_claims", [])) if b else none}

    (sa, ba), (sb, bb) = _load_run(run_a, demo), _load_run(run_b, demo)
    fa, fb = facts(run_a, sa, ba), facts(run_b, sb, bb)
    rows = "".join(f'<tr class="{"me" if str(fa[k]) != str(fb[k]) else ""}"><td>{esc(k)}</td><td>{esc(fa[k])}</td><td>{esc(fb[k])}</td></tr>' for k in fa)
    Hs(f"""<p class="sub" style="font-size:.85rem"><b>This run:</b> {esc(labels.get(run_a, run_a))}<br><b>Compared run:</b> {esc(labels.get(run_b, run_b))}</p>
    <div class="card"><table class="cmp"><tr><th></th><th>This run</th><th>Compared run</th></tr>{rows}</table>
    <p class="sub" style="font-size:.8rem;margin:8px 0 0">Highlighted rows differ.</p></div>""")
    cols = st.container(key="v2top_compare").columns(2)
    for col, steps, b, name in ((cols[0], sa, ba, "This run"), (cols[1], sb, bb, "Compared run")):
        rows_, used = list(steps.itertuples()), []
        for j, s in enumerate(rows_):
            if s.agent == "tool":
                forced = j > 0 and rows_[j - 1].status == "guardrail"
                used.append(f"{len(used) + 1}. {esc(s.tool)}{' (guardrail)' if forced else ''}")
        claims = "".join(f"<li>{esc(c['text'])}</li>" for c in (b or {}).get("claims", []))
        with col:
            Hs(f"""<div class="card"><div class="eyebrow">{name}: tools, in order</div><p style="margin:6px 0 10px">{"<br>".join(used) or "No tool calls (the quick brief always retrieves the same evidence)."}</p>
            <div class="eyebrow">Verified claims</div><ul style="margin:6px 0 0">{claims or "<li>None kept.</li>"}</ul></div>""")






ROUND_NAMES = {"before vehicle_recalls tool": "Before the vehicle_recalls tool",
               "with vehicle_recalls tool (component as a ranking bonus)": "With the vehicle_recalls tool",
               "10 candidates, 0.25 cut-off": "10 candidates, 0.25 cut-off"}


def round_name(r: dict) -> str:
    """A recall round's display name, from the label saved with it."""
    label = str(r.get("label") or "earlier round")
    return ROUND_NAMES.get(label, label[:1].upper() + label[1:])


def eval_chart(labels, before, after, before_name, after_name, earlier=None):
    dark = getattr(getattr(st.context, "theme", None), "type", "dark") == "dark"
    cb, ca = EVAL_COLORS["dark" if dark else "light"]
    grey = "#7d8590" if dark else "#a3abb5"
    fig = go.Figure()
    series = [(n, v, grey) for n, v in (earlier or [])] + [(before_name, before, cb), (after_name, after, ca)]
    for name, vals, colour in series:
        fig.add_bar(name=name, x=labels, y=[v * 100 for v in vals], marker_color=colour, marker_cornerradius=4,
                    text=[f"{v:.0%}" for v in vals], textposition="outside", cliponaxis=False,
                    hovertemplate="%{x}<br>" + name + ": %{y:.0f}%<extra></extra>")
    fig.update_layout(barmode="group", bargap=.35, bargroupgap=.08, height=300, margin=dict(l=0, r=0, t=10, b=0),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h", y=-0.18),
                      yaxis=dict(range=[0, 115], ticksuffix="%", gridcolor="rgba(128,128,128,.18)", zeroline=False, fixedrange=True),
                      xaxis=dict(fixedrange=True), dragmode=False)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def _pct(v) -> str:
    return "–" if v is None or (isinstance(v, float) and pd.isna(v)) else f"{float(v):.0%}"









# ------------------------------------------------------------------ Agents, redesigned
# One idea runs through this section: an alert goes Detect -> Investigate -> Verify -> Decide.
# The strip at the top shows where everything stands; the tabs below are the places you act or look back.

AGENT_TABS = {"review": "Review", "investigations": "Investigations", "quality": "Quality"}
TAB_ALIAS = {"console": "investigations", "evaluation": "quality", "ask": "review"}      # older links keep working
RISK_ORDER = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
LANES = {"Investigator": "Planner", "Plan": "Planner", "Reflect": "Planner", "Re-plan": "Planner",
         "Tool": "Tools", "Retrieval": "Tools", "Signal": "Tools",
         "Writer": "Writer", "Revise": "Writer", "Drafting": "Writer", "Verifier": "Verifier", "Publish": "Publish"}
LANE_COLOURS = {"Planner": BLUE, "Tools": VIOLET, "Writer": AMBER, "Verifier": GREEN, "Publish": "#8a93a1"}


@st.cache_data(ttl=300, show_spinner=False)
def d_run_brief(run_id: str):
    return q.load_run_brief(run_id)


def go_agents(tab: str, cluster_id: str | None = None, run_id: str | None = None) -> None:
    """Jump to an Agents tab (used by buttons), optionally with an alert and run already chosen."""
    st.session_state["v2_agent_tab"] = tab
    if cluster_id:
        st.session_state["v2_console_alert"] = cluster_id
    if run_id:
        st.session_state["v2_console_run"] = run_id
    st.query_params["tab"] = tab


def ag_strip(queue: pd.DataFrame) -> None:
    """The whole pipeline in one line: how many alerts, how many investigated, how many claims checked, how many need a person."""
    waiting = int((queue.review_status == "waiting").sum())
    approved = int((queue.review_status == "approved").sum())
    rejected = int((queue.review_status == "rejected").sum())
    verified = int(queue.verified.fillna(0).sum())
    dropped = int(queue.rejected.fillna(0).sum())
    emerging = len(d_alerts())

    def stage(k, n, d, hot=False):
        return f'<div class="ag-stage{" hot" if hot else ""}"><div class="k">{k}</div><div class="n">{n}</div><div class="d">{d}</div></div>'

    Hs('<div class="ag-strip">'
       + stage("1 · Detect", nf(emerging), "alerts rising with no recall yet")
       + stage("2 · Investigate", nf(len(queue)), "alerts investigated by the agents, each with a cited brief")
       + stage("3 · Verify", nf(verified), f"claims passed the checker · {dropped} rejected")
       + stage("4 · Decide", nf(waiting), f"waiting for a person · {approved} approved · {rejected} rejected", hot=waiting > 0)
       + "</div>")


# ------------------------------------------------------------------ the brief, as a document
def ag_chips(cites: list, ev: dict) -> None:
    """One small 'sources' button per claim; it opens the records the claim cites."""
    if not cites:
        return
    with st.popover(f"{len(cites)} source{'s' if len(cites) > 1 else ''}", type="tertiary"):
        for cit in cites:
            rec = ev.get(cit, {})
            meta = " · ".join(f"{k.replace('_', ' ')}: {v}" for k, v in rec.items() if k not in ("text", "type", "selected_as") and _plain(v))
            st.markdown(f"**{cit}**")
            if meta:
                st.caption(meta)
            st.write(_plain(rec.get("text")) or "No text stored for this record.")
            st.divider()


def ag_brief(brief: dict) -> None:
    ev = brief.get("evidence") or {}
    sev = brief.get("severity") if isinstance(brief.get("severity"), dict) else {}
    years = " ".join(_pc("blue", y) for y in brief.get("affected_model_years") or [])
    if sev or years:
        Hs(('<div style="margin:2px 0 4px"><span class="eyebrow">Affected model years</span> ' + years + "</div>" if years else "")
           + ('<div class="kv">' + "".join(f"<div><small>{esc(k)}</small><b>{esc(v)}</b></div>" for k, v in sev.items()) + "</div>" if sev else ""))
    claims = brief.get("claims", [])
    with st.expander(f"What the evidence says ({len(claims)} claims)"):
        for cl in claims:
            Hs(f'<div class="ag-claim"><span class="tick">✓</span><div>{esc(cl["text"])}</div></div>')
            ag_chips(cl.get("citations", []), ev)
    if brief.get("rejected_claims"):
        Hs('<div class="eyebrow" style="margin:18px 0 2px">Left out: the checker rejected these</div>' + "".join(
            f'<div class="claim rej">{esc(r["text"])}<small>Why: {esc(r["reason"])}</small></div>' for r in brief["rejected_claims"]))
    if brief.get("recommended_action"):
        Hs(f'<div class="ag-action"><div class="eyebrow">Suggested action</div>{esc(brief["recommended_action"])}</div>')

    cited = {c for cl in brief.get("claims", []) for c in cl.get("citations", [])}

    def order(k):
        try:
            sim = float(ev[k].get("similarity") or 0)
        except (TypeError, ValueError):
            sim = 0.0
        return (k not in cited, -sim, k)

    groups = {pre: sorted((k for k in ev if k.startswith(pre)), key=order) for pre, _, _ in EVIDENCE_KINDS}
    total = sum(len(v) for v in groups.values())
    with st.expander(f"Evidence the agents found ({total})"):
        for tab, (pre, lab, empty) in zip(st.tabs([f"{lab} ({len(groups[pre])})" for pre, lab, _ in EVIDENCE_KINDS]), EVIDENCE_KINDS):
            with tab:
                if not groups[pre]:
                    Hs(f'<p class="sub">{empty}</p>')
                for rid in groups[pre]:
                    head, desc = _evidence_line(rid, ev[rid])
                    used = _pc("green", "cited") if rid in cited else _pc("gray", "found, not used")
                    Hs(f'<div class="ev">{used} <b>{esc(rid)}</b> <span class="meta">· {esc(head)}</span><div style="opacity:.8">{esc(desc)}</div></div>')
                    _record_popover(rid, ev[rid], f"Open {rid}")
    Hs(f'<p class="sub" style="font-size:.8rem;margin-top:8px">Written by <code>{esc(brief.get("generated_by"))}</code> · '
       f'checked by <code>{esc(brief.get("verified_by"))}</code></p>')


# ------------------------------------------------------------------ Review: an inbox with a reading pane
def _pick(run_id: str) -> None:
    st.session_state["rq_sel"] = run_id


def tab_review(queue: pd.DataFrame) -> None:
    for kind, text in st.session_state.pop("v2_review_messages", []):
        (st.success if kind == "ok" else st.error)(text)
    if queue.empty:
        Hs('<div class="card" style="text-align:center;padding:36px"><h3 style="margin:0 0 6px">Nothing to review yet</h3>'
           '<p class="sub" style="margin:0">Briefs appear here once the agents have investigated an alert.</p></div>')
        st.button("Start an investigation", on_click=go_agents, args=("investigations",), type="primary")
        return
    counts = {"Waiting": int((queue.review_status == "waiting").sum()), "Approved": int((queue.review_status == "approved").sum()),
              "Rejected": int((queue.review_status == "rejected").sum()), "All": len(queue)}
    f1, f2, f3 = st.columns([3, 2.6, 1.6])
    status_pick = f1.segmented_control("Status", list(counts), default="Waiting", key="v2_rq_status", label_visibility="collapsed",
                                       format_func=lambda k: f"{k} · {counts[k]}") or "Waiting"
    risk_pick = f2.segmented_control("Risk", ["All risk", "High", "Medium", "Low"], default="All risk", key="v2_rq_risk",
                                     label_visibility="collapsed") or "All risk"
    reviewer = f3.text_input("Reviewing as", key="v2_reviewer", placeholder="Reviewing as…", label_visibility="collapsed")

    shown = queue if status_pick == "All" else queue[queue.review_status == status_pick.lower()]
    if risk_pick != "All risk":
        shown = shown[shown.risk_level.str.upper() == risk_pick.upper()]
    shown = shown.assign(_o=shown.risk_level.str.upper().map(RISK_ORDER).fillna(3)).sort_values(["_o", "saved_at"], ascending=[True, False])
    if shown.empty:
        Hs('<div class="card" style="text-align:center;padding:30px"><b>Nothing here with these filters.</b>'
           '<p class="sub" style="margin:4px 0 0">Try another status or risk level.</p></div>')
        return
    sel = st.session_state.get("rq_sel")
    if sel not in set(shown.run_id):
        sel = shown.run_id.iloc[0]
        st.session_state["rq_sel"] = sel

    lcol, dcol = st.container(key="v2top_review").columns([1, 2.2], gap="large")
    with lcol:
        for i, r in enumerate(shown.head(40).itertuples()):
            risk = str(r.risk_level or "unknown").upper()
            dot = {"HIGH": ":red", "MEDIUM": ":orange", "LOW": ":green"}.get(risk, ":gray")
            state = {"waiting": "needs a decision", "approved": "approved", "rejected": "rejected", "sent_back": "sent back"}.get(r.review_status, r.review_status)
            label = (f"{dot}[●] **{nice(r.vehicle or r.cluster_id)}**\n\n{(r.title or '')[:64]}\n\n"
                     f"{risk.title()} risk · {state} · {pd.Timestamp(r.saved_at):%d %b}")
            with st.container(key=f"rqrow_{'on_' if r.run_id == sel else ''}{i}"):
                st.button(label, key=f"rqb_{i}", type="tertiary", on_click=_pick, args=(r.run_id,), width="stretch")
        with st.expander("Decision history"):
            hist = q.review_history()
            if hist.empty:
                Hs('<p class="sub">No decisions yet.</p>')
            else:
                st.dataframe(hist, hide_index=True, width="stretch")

    r = shown[shown.run_id == sel].iloc[0]
    brief = d_run_brief(r.run_id) or {}
    risk = str(r.risk_level or "unknown").upper()
    sc, sl = REVIEW.get(r.review_status, ("gray", r.review_status))
    with dcol:
        origin = ""
        if isinstance(r.requested_by, str) and r.requested_by.startswith("supervise"):
            origin = f'<div class="ag-note"><b>Why it was investigated.</b> The Supervisor picked this alert. {esc(r.guidance or "")}</div>'
        elif isinstance(r.requested_by, str) and r.requested_by.startswith("review"):
            origin = f'<div class="ag-note"><b>Why it was investigated.</b> An analyst sent the previous brief back. {esc(r.guidance or "")}</div>'
        Hs(f"""<div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">{_pc(RISK.get(risk, "gray"), risk.title() + " risk")}{_pc(sc, sl)}
        {_pc("green", f"{int(r.verified or 0)} claims verified")}{_pc("gray", f"{int(r.rejected or 0)} rejected") if r.rejected else ""}</div>
        <h2 style="margin:12px 0 2px;font-size:1.55rem">{esc(r.title or r.cluster_id)}</h2>
        <div class="meta">{esc(nice(r.vehicle or r.cluster_id))} · {"Investigator" if r.agent == "investigator" else "Quick brief"} · saved {pd.Timestamp(r.saved_at):%d %b %Y, %H:%M}</div>
        {origin}<p class="ag-sum">{esc(r.summary or "")}</p>""")
        if brief:
            ag_brief(brief)
        else:
            claims = "".join(f'<div class="ag-claim"><span class="tick">✓</span><div>{esc(c["text"])} <small style="opacity:.55">{esc(", ".join(c.get("citations", [])))}</small></div></div>'
                             for c in json.loads(r.claims or "[]"))
            Hs(f'<div class="eyebrow" style="margin:18px 0 2px">What the evidence says</div>{claims}'
               + (f'<div class="ag-action"><div class="eyebrow">Suggested action</div>{esc(r.recommended_action)}</div>' if r.recommended_action else ""))
        st.button("See how this brief was made", key=f"how_{r.run_id}", on_click=go_agents, args=("investigations", r.cluster_id, r.run_id))

        # the decision sits directly under what you have just read
        if r.review_status != "waiting":
            when = "" if pd.isna(r.reviewed_at) else f" on {pd.Timestamp(r.reviewed_at):%d %b %Y, %H:%M}"
            Hs(f'<div class="ag-decided {sc}"><b>{esc(sl)}</b> by {esc(r.reviewer)}{when}'
               + (f'<div style="margin-top:4px;opacity:.85">{esc(r.review_comment)}</div>' if isinstance(r.review_comment, str) else "") + "</div>")
            return
        with st.container(border=True):
            Hs('<div class="eyebrow">Your decision</div><p class="sub" style="margin:2px 0 6px;font-size:.88rem">An AI brief only counts as published once a person approves it.</p>')
            with st.form(key=f"v2_review_form_{r.run_id}", border=False):
                comment = st.text_area("Comment", height=72, key=f"v2_review_comment_{r.run_id}", label_visibility="collapsed",
                                       placeholder="Why you approve, reject or send it back (required to reject or send back)")
                b1, b2, b3 = st.columns(3)
                clicked = {"approve": b1.form_submit_button("Approve and publish", type="primary", width="stretch"),
                           "send_back": b2.form_submit_button("Send back", width="stretch", help="Runs the Investigator again with your comment (about two minutes)"),
                           "reject": b3.form_submit_button("Reject", width="stretch")}
            choice = next((k for k, v in clicked.items() if v), None)
            if choice:
                from api_client import ReviewError, decide, status_label
                try:
                    with st.spinner("Re-investigating with your comment … (about two minutes)" if choice == "send_back" else "Saving your decision …"):
                        rec = decide(r.run_id, r.cluster_id, choice, reviewer, comment)
                    text = f"{r.title}: {status_label(rec['decision'])}."
                    if rec.get("follow_up_run_id"):
                        text += f" The new brief, \"{rec.get('follow_up_title')}\", is waiting for review."
                    st.session_state["v2_review_messages"] = [("ok", text)]
                    st.rerun()
                except ReviewError as e:
                    st.error(str(e))


# ------------------------------------------------------------------ Investigations: start work, or look back at a run
def ag_waterfall(steps: pd.DataFrame) -> None:
    """Where an investigation spent its time, one lane per role."""
    t, lanes = 0.0, {}
    for s in steps.itertuples():
        _, name, _ = STEP_INFO.get(s.agent, ("gray", s.agent, ""))
        lane = LANES.get(name, "Tools")
        label = f"{s.step}. {name}" + (f" · {s.tool}" if s.agent == "tool" else "")
        d = lanes.setdefault(lane, {"x": [], "base": [], "text": []})
        d["x"].append(max(float(s.seconds), 0.05))
        d["base"].append(t)
        d["text"].append(label)
        t += float(s.seconds)
    fig = go.Figure()
    order = [lane for lane in LANE_COLOURS if lane in lanes]
    for lane in order:
        d = lanes[lane]
        fig.add_bar(y=[lane] * len(d["x"]), x=d["x"], base=d["base"], orientation="h", marker_color=LANE_COLOURS[lane],
                    marker_line=dict(color="rgba(0,0,0,0)", width=0), hovertext=d["text"], hovertemplate="%{hovertext}<br>%{x:.1f} s<extra></extra>", showlegend=False)
    fig.update_layout(height=60 + 46 * len(order), margin=dict(l=0, r=0, t=6, b=0), barmode="overlay", bargap=.35,
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      yaxis=dict(categoryorder="array", categoryarray=order[::-1], fixedrange=True),
                      xaxis=dict(ticksuffix=" s", gridcolor="rgba(128,128,128,.18)", range=[0, t * 1.01]))
    chart(fig)


def _problem(e: Exception, what: str) -> None:
    """A refused or failed agent run, said plainly (no traceback): a wait-and-retry case is a warning."""
    from api_client import explain
    level, text = explain(e, what)
    (st.warning if level == "warning" else st.error)(text)


def tab_investigations(queue: pd.DataFrame) -> None:
    from api_client import sup
    demo = _demo()
    alerts = d_alerts()
    labels = {r.cluster_id: f"{vlabel(r.make, r.model)} · {nice(r.top_component)} ({int(r.size)} complaints)" for r in alerts.itertuples()}
    if demo and demo["cluster_id"] not in labels:
        labels[demo["cluster_id"]] = demo["brief"].get("vehicle", demo["cluster_id"])
    for cid_, veh_ in zip(queue.cluster_id, queue.vehicle):
        labels.setdefault(cid_, nice(veh_ or cid_))

    left, right = st.container(key="v2top_inv").columns([1.25, 1], gap="large")
    with left.container(border=True):
        done_today = q.investigations_today()
        ranked = sup.rank_alerts(alerts, q.latest_brief_times())
        picks, cap_note = sup.choose(ranked, config.SUPERVISOR_BATCH, done_today)
        nxt = {p["rank"] for p in picks}
        cap = (f'Daily limit: {config.SUPERVISOR_DAILY_INVESTIGATIONS} investigations ({done_today} run today).'
               if config.SUPERVISOR_DAILY_INVESTIGATIONS > 0 else "")          # no cap set: no limit sentence
        Hs('<div class="eyebrow">Supervisor</div><h3 style="margin:2px 0 4px;font-size:1.1rem">Up next</h3>'
           f'<p class="sub" style="font-size:.86rem;margin:0 0 8px">Serious alerts first (deaths, fires, injuries), then by priority. '
           f'{cap}</p>')
        rows = "".join(
            f'<div class="ag-up{" next" if r["rank"] in nxt else ""}"><span class="no">{r["rank"]}</span>'
            f'<div style="flex:1;min-width:0"><b>{esc(nice(r["vehicle"]))}</b><div class="meta">{esc(nice(r["component"]))} · {esc(r["harm"])}</div></div>'
            f'{_pc("red" if r["tier"] == 1 else "amber" if r["tier"] == 2 else "gray", "tier " + str(r["tier"]))}'
            f'{_pc("gray", "fresh brief") if r["fresh_brief"] else ""}</div>' for r in ranked[:5])
        Hs(rows)
        if cap_note:
            Hs(f'<p class="sub" style="margin:6px 0 0">Paused: {esc(cap_note)}.</p>')
        a, b = st.columns([1, 2])
        n = a.number_input("How many", min_value=1, max_value=max(1, len(picks)), value=max(1, len(picks)), disabled=not picks, label_visibility="collapsed")
        if b.button("Investigate the next alerts", type="primary", disabled=not picks, width="stretch",
                    help="The Investigator works on each chosen alert (about a minute each, uses LLM credit). New briefs wait in Review."):
            try:
                with st.spinner(f"Ranking, briefing the Investigator and investigating {int(n)} alert(s) …"):
                    rep = sup.supervise(int(n))
            except Exception as e:                       # the run could not start or finish: say so plainly
                _problem(e, "supervisor")
                rep = {"results": []}
            for r in rep["results"]:
                (st.success if r["status"] == "ok" else st.error)(
                    f"{r['cluster_id']}: \"{r.get('title')}\", {r.get('verified')} verified claims" if r["status"] == "ok"
                    else f"{r['cluster_id']}: the investigation failed")
                if r.get("ai_limit"):                    # every AI provider at its limit during this run
                    from api_client import AI_LIMIT_MESSAGE
                    st.warning(f"{r['cluster_id']}: {AI_LIMIT_MESSAGE}")

    with right.container(border=True):
        Hs('<div class="eyebrow">By hand</div><h3 style="margin:2px 0 8px;font-size:1.1rem">Investigate one alert</h3>')
        cid = st.selectbox("Alert", list(labels), format_func=labels.get, key="v2_console_alert", label_visibility="collapsed")
        mode = st.segmented_control("Agent", ["Investigator", "Quick brief"], default="Investigator", key="v2_console_mode",
                                    label_visibility="collapsed", help="Investigator: chooses its own tools. Quick brief: four fixed steps.") or "Investigator"
        Hs('<p class="sub" style="font-size:.84rem;margin:2px 0 6px">' + (
            "Chooses its own tools, then writes and verifies a brief. About a minute." if mode == "Investigator"
            else "Four fixed steps: signal, retrieval, drafting, verifier. About 20 seconds.") + "</p>")
        if st.button("Run", type="primary", width="stretch", help="Runs a new investigation (uses LLM credit)."):
            try:
                with st.spinner("Planning, calling tools and reflecting … (about 1–3 minutes)" if mode != "Quick brief"
                                else "Signal → retrieval → drafting → verifier … (about 15–30 seconds)"):
                    if mode == "Quick brief":
                        from api_client import generate_brief
                        made = generate_brief(cid)
                    else:
                        from api_client import investigate
                        made = investigate(cid)
                    st.session_state["v2_console_run"] = made["run_id"]
                from api_client import AI_LIMIT_MESSAGE, hit_ai_limit
                if hit_ai_limit(made):                   # every AI provider at its limit during this run
                    st.warning(AI_LIMIT_MESSAGE)
            except Exception as e:                       # the run could not start or finish: say so plainly
                _problem(e, "investigation")

        def play_demo():
            st.session_state["v2_console_alert"] = demo["cluster_id"]
            st.session_state["v2_console_run"] = demo["run_id"]

        if demo:
            st.button(f"Replay a saved run: {demo['label']}", on_click=play_demo, type="tertiary",
                      help="Shown instantly from a file: no LLM tokens, no waiting.")

    # ---- the chosen alert's runs
    try:
        runs = q.list_runs(cid)
    except Exception:                       # the demo still replays if the run log cannot be read
        runs = pd.DataFrame(columns=["run_id"])
    run_labels = {r.run_id: f"{'Investigation' if r.run_id.startswith('investigate') else 'Quick brief'} · "
                            f"{r.started_at:%d %b %Y %H:%M} · {int(r.steps)} steps · {int(r.tokens):,} tokens · {r.seconds:.0f} s"
                  for r in runs.itertuples()}
    is_demo_alert = bool(demo) and cid == demo["cluster_id"]
    if is_demo_alert:
        run_labels = {demo["run_id"]: f"Saved run · {demo['label']}", **{k: v for k, v in run_labels.items() if k != demo["run_id"]}}
    Hs(f'<h2 style="margin-top:26px">{esc(labels.get(cid, cid))}</h2>')
    if not run_labels:
        Hs('<div class="card" style="text-align:center;padding:30px"><b>No investigations of this alert yet.</b>'
           '<p class="sub" style="margin:4px 0 0">Press Run to start one.</p></div>')
        return
    ids = list(run_labels)
    run_id = st.selectbox("Run", ids, index=ids.index(st.session_state["v2_console_run"]) if st.session_state.get("v2_console_run") in ids else 0,
                          format_func=run_labels.get, key="v2_console_runbox", label_visibility="collapsed")
    playing_demo = is_demo_alert and run_id == demo["run_id"]
    steps, brief = _load_run(run_id, demo if playing_demo else None)
    total_s = steps.seconds.sum()
    Hs(f"""<div class="grid" style="grid-template-columns:repeat(5,1fr);margin:6px 0 4px">
    <div class="card stat"><div class="v">{total_s:.0f} s</div><div class="l">from start to published brief</div></div>
    <div class="card stat"><div class="v">{int((steps.agent == "tool").sum())}</div><div class="l">tool calls</div></div>
    <div class="card stat"><div class="v">{int(steps.tokens_in.sum() + steps.tokens_out.sum()):,}</div><div class="l">tokens used</div></div>
    <div class="card stat"><div class="v">{len((brief or {}).get("claims", []))}</div><div class="l">claims verified</div></div>
    <div class="card stat"><div class="v">{int((steps.status == "retry").sum() + (steps.agent == "revise").sum())}</div><div class="l">revisions after the checker</div></div></div>
    <div class="eyebrow" style="margin:16px 0 0">Where the time went</div>""")
    ag_waterfall(steps)
    with st.expander(f"Every step, in order ({len(steps)})"):
        ag_timeline(steps)
    others = [r for r in ids if r != run_id]
    if others:
        with st.expander("Compare with another run of this alert"):
            other = st.selectbox("Compare with", others, format_func=run_labels.get, key="v2_compare_run")
            ag_compare(run_id, other, run_labels, demo)
    Hs('<div class="eyebrow" style="margin:18px 0 6px">The brief it wrote</div>')
    if not brief:
        brief = q.load_brief(cid)
        if brief and brief.get("run_id") != run_id:
            Hs('<p class="sub" style="font-size:.85rem">This run\'s own brief was not kept (runs before 2 Dec 2026 saved only the latest), so this is the alert\'s latest brief.</p>')
    if brief:
        Hs(f'<h3 style="margin:0 0 4px;font-size:1.3rem">{esc(brief.get("title"))}</h3><p class="ag-sum">{esc(brief.get("summary"))}</p>')
        ag_brief(brief)
    else:
        Hs('<div class="brief" style="opacity:.7">No brief saved for this alert yet.</div>')


# ------------------------------------------------------------------ Quality: can we trust the agents?
def tab_quality() -> None:
    try:
        ev = json.loads((Path(__file__).resolve().parent / "eval_results.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        Hs('<div class="card" style="text-align:center;padding:30px"><b>No evaluation yet.</b><p class="sub" style="margin:4px 0 0">'
           'Run <code>python scripts/evaluate_agents.py</code> to create app/eval_results.json.</p></div>')
        return
    jc, vc, ra = ev.get("judged_claims", {}), ev.get("verifier_catch", {}), ev.get("recalled_alerts", {})
    rb = ev.get("recalled_alerts_before", {})
    aj, bj = jc.get("after relevance check", {}), jc.get("before relevance check", {})
    catch = vc.get("OpenAI verifier") or next((v for k, v in vc.items() if k != "rows"), {})
    n = ra.get("sample", 0)
    found, found_before = round(ra.get("recall_found_rate", 0) * n), round(rb.get("recall_found_rate", 0) * n)
    cited = round(ra.get("recall_cited_rate", 0) * n)
    hist = ev.get("recalled_alerts_history", [])          # earlier recall rounds, oldest first
    found_first = round(hist[0].get("recall_found_rate", 0) * n) if hist else None
    was_found = f"was {found_before} of {n}" + (f", {found_first} at first" if found_first is not None else "")
    Hs(f"""<div class="ag-verdict"><div class="eyebrow">The short answer</div>
    <div class="line">{_pct(aj.get("supported_rate"))} of the claims the agents publish are backed by their evidence, the checker catches
    {_pct(catch.get("catch_rate"))} of mistakes planted to test it, and the Investigator found the recall that actually followed in {found} of {n} cases.</div>
    <p class="sub" style="margin:6px 0 0;font-size:.86rem">Scored by an independent, stronger model ({esc(jc.get("judge_model"))}) from saved results
    ({esc(ev.get("generated_at", "")[:10])}). This page reads a file: no LLM calls, no cost.</p></div>
    <div class="grid" style="grid-template-columns:repeat(4,1fr);margin:14px 0 6px">
    <div class="card stat"><div class="v">{_pct(aj.get("supported_rate"))}</div><div class="l">of claims backed by their evidence</div><div style="margin-top:6px">{_pc("gray", "was " + _pct(bj.get("supported_rate")))}</div></div>
    <div class="card stat"><div class="v">{_pct(aj.get("relevant_rate"))}</div><div class="l">of cited records about the alert's failure</div><div style="margin-top:6px">{_pc("gray", "was " + _pct(bj.get("relevant_rate")))}</div></div>
    <div class="card stat"><div class="v">{_pct(catch.get("catch_rate"))}</div><div class="l">of planted mistakes rejected</div><div style="margin-top:6px">{_pc("green", "verifier")}</div></div>
    <div class="card stat"><div class="v">{found} of {n}</div><div class="l">later recalls found by the agent</div><div style="margin-top:6px">{_pc("gray", was_found)}</div></div></div>""")

    # 1
    Hs(f"""<div class="ag-q"><span class="no">1</span><div><h2>Are the published claims true and on-topic?</h2>
    <p class="take">Adding the relevance check lifted on-topic citations from {_pct(bj.get("relevant_rate"))} to {_pct(aj.get("relevant_rate"))}.</p>
    <p class="sub">The judge re-read every published claim with the evidence it cites, and asked whether the evidence supports it and whether every cited recall,
    bulletin or investigation is about the alert's failure.</p></div></div>""")
    if aj and bj:
        eval_chart(["Claims supported by their evidence", "Cited records on-topic"],
                   [bj["supported_rate"], bj.get("relevant_rate") or 0], [aj["supported_rate"], aj.get("relevant_rate") or 0],
                   "Before the relevance check", "After the relevance check")
    with st.expander("See the numbers"):
        rows = "".join(f'<tr class="{"me" if k.startswith("after") else ""}"><td>{esc(k.capitalize())}</td><td>{v.get("briefs")}</td><td>{v.get("claims")}</td>'
                       f'<td>{_pct(v.get("supported_rate"))}</td><td>{v.get("record_claims")}</td><td>{_pct(v.get("relevant_rate"))}</td></tr>'
                       for k, v in jc.items() if isinstance(v, dict))
        Hs(f'<div class="card"><table class="cmp"><tr><th></th><th>Briefs</th><th>Claims</th><th>Supported</th><th>Claims citing records</th><th>On-topic</th></tr>{rows}</table></div>')
        bad = [c for c in jc.get("claims", []) if not c["supported"] or not c["relevant"]]
        if bad:
            Hs('<div class="eyebrow" style="margin:12px 0 4px">Claims the judge did not accept</div>')
            st.dataframe(pd.DataFrame(bad)[["era", "cluster_id", "claim", "supported", "relevant", "note"]], hide_index=True, width="stretch")

    # 2
    Hs("""<div class="ag-q"><span class="no">2</span><div><h2>Does the checker catch mistakes?</h2>
    <p class="take">Both checkers caught every planted mistake, but only the OpenAI one caught a subtle real case.</p>
    <p class="sub">Real verified claims were altered on purpose (a wrong number, an invented recall, an off-topic record) and given to the checker, with unaltered claims as controls.
    On the real case, the VW ID.4 brief citing <i>unwanted braking</i> bulletins for an <i>acceleration</i> defect, only the OpenAI checker rejected it, which is why it is the default.</p></div></div>""")
    with st.expander("See the numbers"):
        kinds = sorted({k for name, v in vc.items() if name != "rows" for k in (v.get("by_kind") or {})})
        rows = "".join(f'<tr><td>{esc(name)}</td><td>{v.get("planted")}</td><td>{_pct(v.get("catch_rate"))}</td>'
                       + "".join(f'<td>{_pct((v.get("by_kind") or {}).get(k))}</td>' for k in kinds)
                       + f'<td>{_pct(v.get("false_rejection_rate"))}</td></tr>' for name, v in vc.items() if name != "rows")
        Hs(f'<div class="card"><table class="cmp"><tr><th>Checker</th><th>Planted</th><th>Caught</th>{"".join(f"<th>{esc(k)}</th>" for k in kinds)}<th>Correct claims wrongly rejected</th></tr>{rows}</table></div>')

    # 3
    Hs(f"""<div class="ag-q"><span class="no">3</span><div><h2>Does the Investigator find the recall that actually followed?</h2>
    <p class="take">It found {found} of {n} later recalls ({was_found}) and cited {cited} of them in the brief.</p>
    <p class="sub">{n} alerts that NHTSA later recalled were investigated <b>without telling the agent which recall</b>. Did it find and cite that recall, and name the model years it covers?</p></div></div>""")
    if rb:
        rates = lambda r: [r.get("recall_found_rate", 0), r.get("recall_cited_rate", 0)]   # noqa: E731
        eval_chart(["Actual recall found", "Actual recall cited in the brief"], rates(rb), rates(ra), round_name(rb), round_name(ra),
                   earlier=[(round_name(h), rates(h)) for h in hist])
    with st.expander("See the numbers"):
        before_cases = {c["cluster_id"]: c for c in rb.get("cases", [])}
        yes = lambda b: _pc("green", "yes") if b else _pc("gray", "no")   # noqa: E731
        rows = "".join(f'<tr><td>{esc(c["cluster_id"])}<br><small style="opacity:.6">{esc(c["title"])}</small></td><td>{esc(c["campno"])}</td>'
                       f'<td>{yes(before_cases.get(c["cluster_id"], {}).get("recall_found"))}</td><td>{yes(c["recall_found"])}</td><td>{yes(c["recall_cited"])}</td>'
                       f'<td>{esc(", ".join(map(str, c["recall_years"])))}</td><td>{esc(", ".join(map(str, c["investigator"]["years"])))}</td></tr>'
                       for c in ra.get("cases", []))
        Hs(f'<div class="card"><table class="cmp"><tr><th>Alert</th><th>Recall</th><th>Found (previous round)</th><th>Found</th><th>Cited</th><th>Recall\'s years</th><th>Brief\'s years</th></tr>{rows}</table></div>')
        rows = "".join(f'<tr class="{"me" if key == "investigator" else ""}"><td>{name}</td><td>{ra.get(key, {}).get("years_named", 0):.1f}</td>'
                       f'<td>{_pct(ra.get(key, {}).get("precision"))}</td><td>{_pct(ra.get(key, {}).get("recall"))}</td><td>{_pct(ra.get(key, {}).get("jaccard"))}</td></tr>'
                       for key, name in (("cluster_span", "Whole year span of the pattern"), ("binomial", "Statistical test (ESV26-289)"), ("investigator", "Investigator brief")))
        Hs(f"""<h3 style="margin:16px 0 6px;font-size:1rem">Model years named, against the years the recall covers</h3>
        <div class="card"><table class="cmp"><tr><th>Method</th><th>Years named</th><th>Of those named, right</th><th>Of the true years, found</th><th>Overlap</th></tr>{rows}</table></div>
        <p class="sub" style="margin-top:10px">With 10 candidates and a 0.25 cut-off the Investigator found the actual recall for all {n} alerts. Owners describe symptoms
        ("stalls") while some recalls name the internal cause (connecting-rod bearings, piston oil rings), so those recalls had ranked 4th to 7th, below the old cut-off.
        In three briefs the writer cited the right recall but the verifier rejected the claim: for the Ram 2500 and the Hyundai Tucson it was not shown which model years
        and models a recall covers (fixed since; re-checked, the Ram claim now passes, while the Tucson claim is still rejected for not citing the complaints that report
        stalling). For the Kia Soul the writer chose an older Kia recall for other model years. The Investigator names the statistical test's years, so it scores the same
        as the test: far more precise than the whole span, but it misses some years the recall covers.</p>""")


# ------------------------------------------------------------------ the section
def page_agents():
    writer, checker = (llm.candidates(r)[:1] or [("offline", "template")] for r in ("draft", "verify"))
    queue = q.review_queue()
    Hs(f"""<div class="eyebrow">AI agents</div><h1>From alert to approved brief</h1>
    <p class="lede">The agents investigate each alert, write a brief where every claim cites its evidence, and a checker rejects any claim the evidence does not support.
    A person approves each brief before it counts as published.</p>""")
    ag_strip(queue)
    if st.session_state.get("v2_agent_tab") not in AGENT_TABS:
        t = TAB_ALIAS.get(st.query_params.get("tab"), st.query_params.get("tab"))
        st.session_state["v2_agent_tab"] = t if t in AGENT_TABS else "review"
    waiting = int((queue.review_status == "waiting").sum())

    def tab_changed():
        if st.session_state.get("v2_agent_tab"):
            st.query_params["tab"] = st.session_state["v2_agent_tab"]

    st.segmented_control("Section", list(AGENT_TABS), key="v2_agent_tab", on_change=tab_changed, label_visibility="collapsed",
                         format_func=lambda k: f"Review · {waiting}" if k == "review" and waiting else AGENT_TABS[k])
    sub = st.session_state.get("v2_agent_tab") or "review"
    if sub == "review":
        tab_review(queue)
    elif sub == "investigations":
        tab_investigations(queue)
    else:
        tab_quality()
    Hs(f'<p class="sub" style="font-size:.8rem;margin-top:26px">Models: writer <code>{esc(writer[0][1])}</code> ({esc(writer[0][0])}) · '
       f'checker <code>{esc(checker[0][1])}</code> ({esc(checker[0][0])})</p>')


# ------------------------------------------------------------------ Overview, Search and the floating chat (redesigned)
def open_proof() -> None:
    st.session_state["show_proof"] = True


def toggle_proof() -> None:
    st.session_state["show_proof"] = not st.session_state.get("show_proof")


def static_chart(fig, key=None) -> None:
    """A chart with nothing to zoom: bars and rings that only need hovering."""
    fig.update_layout(dragmode=False)
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key=key)


def page_home():
    o = d_overview()
    sc, bt, fr = o["status_counts"], o["backtest"], o["freshness"]
    H(f"""
    <div class="hero"><div class="eyebrow">Early warning for vehicle safety defects</div>
    <h1>Owners notice problems long before a recall does.</h1>
    <p class="lede">Vroomcheck reads every public owner complaint filed with NHTSA, spots failures rising faster than normal, and shows the evidence behind each one.</p>
    <div class="grid" style="grid-template-columns:repeat(4,1fr)">
    <div class="stat"><div class="v">{fr['complaints']/1000:.0f}k</div><div class="l">in-scope complaints analysed</div></div>
    <div class="stat hot"><div class="v">{nf(sc.get('EMERGING'))}</div><div class="l">patterns rising with no recall yet</div></div>
    <div class="stat"><div class="v">{bt['median_lead_months']:.0f} months</div><div class="l">typical head start before a recall</div></div>
    <div class="stat"><div class="v">{bt['median_lead_vs_investigation_months']:.0f} months</div><div class="l">typical lead over an NHTSA investigation</div></div></div>
    <div class="steps">
    <div class="step"><b>1</b><span><strong>Listen.</strong> We group similar complaints into patterns for every make and model.</span></div>
    <div class="step"><b>2</b><span><strong>Detect.</strong> A statistical test flags patterns growing faster than the fleet can explain.</span></div>
    <div class="step"><b>3</b><span><strong>Explain.</strong> An AI brief summarises the issue and a checker rejects any claim without evidence.</span></div></div></div>
    """)
    H('<div class="eyebrow" style="margin-top:28px">What you can do here</div>')
    cases = [("Check a car by VIN", "Recalls and complaint patterns for the exact model year.", "vin", go_to, ("vin",)),
             ("Find similar failures", "Describe a problem in plain words and see matching owner complaints.", "search", go_to, ("search",)),
             ("Look up any vehicle", "Every make and model has its own page, flagged or not.", "vehicles", go_to, ("vehicles",)),
             ("See the evidence", "How many past recalls we would have caught early, and how early.", "proof", open_proof, ())]
    for col, (t_, d_, pg, fn, args) in zip(st.columns(4), cases):
        with col.container(key=f"v2case_{pg}"):          # one fixed-size, fully clickable card each
            st.button(f"**{t_}**\n\n{d_}", key="case" + pg, on_click=fn, args=args, width="stretch")

    opened = bool(st.session_state.get("show_proof"))
    H(f"""<div class="eyebrow" style="margin-top:30px">Does it work?</div><h2 style="margin-top:4px">It would have caught {nf(bt['flagged_early'])} past recalls early</h2>
    <p class="sub">Back-tested on real recalls since 2017, including where it falls short.</p>""")
    st.button("Hide the proof" if opened else "See the proof", on_click=toggle_proof, type="secondary" if opened else "primary")
    if opened:
        page_proof(inline=True)

    H('<div class="eyebrow" style="margin-top:34px">Needs attention</div><h2 style="margin-top:4px">Highest-priority emerging patterns</h2>'
      '<p class="sub">Ranked by recent growth and harm. Open any one for the full story.</p>')
    with st.container(border=True):
        for a in o["top_emerging"]:
            c1, c2, c3, c4 = st.columns([5, 2, 2, 1.3])
            kw = ", ".join(a["keywords"].split(",")[:3])
            c1.markdown(f"**{vlabel(a['make'], a['model'])}**  \n<span style='opacity:.65;font-size:.88rem'>{nice(a['top_component'])} · {esc(kw)}</span>", unsafe_allow_html=True)
            c2.plotly_chart(spark_fig(a["spark"]), use_container_width=True, config={"displayModeBar": False}, key="sp" + a["cluster_id"])
            harm = (f'<span class="vc"><span class="pill red">{a["n_crash"]} crash · {a["n_fire"]} fire</span></span>'
                    if a["n_crash"] or a["n_fire"] or a["n_injured"] else '<span class="vc"><span class="pill gray">No harm reported</span></span>')
            c3.markdown(f"{harm}  \n<span style='opacity:.65;font-size:.85rem'>{a['size']} complaints</span>", unsafe_allow_html=True)
            c4.button("Open", key="o" + a["cluster_id"], on_click=go_to, args=("vehicle", a["make"], a["model"]), use_container_width=True)


SYMPTOMS = [("bolt", "Lost power on the highway", "car suddenly lost power on the highway and the screen went black"),
            ("emergency", "Brakes went soft", "brakes felt soft and the pedal went to the floor"),
            ("door_front", "Door won't open", "door would not open from the outside"),
            ("local_fire_department", "Burning smell", "smell of burning plastic coming from the dashboard")]


def run_symptom(text: str) -> None:
    st.session_state["sq_text"] = text
    st.session_state["sparams"] = (text, None, None, 10)


def page_search():
    H("""<div class="search-hero"><div class="eyebrow">Find similar failures</div><h1>Describe what is going wrong.</h1>
    <p class="lede">Say it the way an owner would. We read it for meaning, not keywords, and find the complaints that describe the same failure, whatever words they used.</p></div>""")
    with st.container(border=True, key="v2searchbox"):
        with st.form("sform", border=False):
            text = st.text_area("Describe the failure", key="sq_text", height=92, label_visibility="collapsed",
                                placeholder="e.g. the car lost power on the highway and the dashboard went dark")
            c1, c2, c3, c4 = st.columns([2, 2, 1.6, 1.1])
            mk = c1.text_input("Make", placeholder="Make (optional)", label_visibility="collapsed")
            md = c2.text_input("Model", placeholder="Model (optional)", label_visibility="collapsed")
            k = c3.selectbox("Number of complaints", [10, 20, 30], index=None, placeholder="Number of complaints", label_visibility="collapsed")
            submitted = c4.form_submit_button("Search", type="primary", width="stretch")
    if submitted:
        if text.strip():
            st.session_state["sparams"] = (text.strip(), mk.strip() or None, md.strip() or None, k or 10)
        else:
            st.info("Describe the failure first, or pick one of the examples below.")
    H('<div class="eyebrow" style="margin:18px 0 6px">Or start from a common problem</div>')
    for col, (icon, label, query) in zip(st.columns(4), SYMPTOMS):
        with col.container(key=f"v2sym_{icon}"):
            st.button(f"**{label}**\n\n{query}", key=f"sym_{label}", icon=f":material/{icon}:", on_click=run_symptom, args=(query,), width="stretch")

    params = st.session_state.get("sparams")
    if not params:
        H('<div class="search-empty">Results will appear here: the closest complaints, which vehicles they come from, and which components owners blame.</div>')
        return
    with st.spinner("Reading for meaning, not just keywords… (the first search loads the language model)"):
        res = d_q("search_complaints", *params)
    if res.empty:
        st.info("No matching complaints. Try describing the symptom differently.")
        return
    lines = res.groupby(["make", "model"]).size().sort_values(ascending=False)
    comps = res.primary_component.fillna("UNKNOWN").map(nice).value_counts()
    H(f"""<div class="grid" style="grid-template-columns:repeat(4,1fr);margin:22px 0 6px">
    <div class="card stat"><div class="v">{len(res)}</div><div class="l">closest complaints found</div></div>
    <div class="card stat"><div class="v">{len(lines)}</div><div class="l">vehicle lines they come from</div></div>
    <div class="card stat"><div class="v">{res.similarity.max()*100:.0f}%</div><div class="l">best match</div></div>
    <div class="card stat"><div class="v" style="font-size:1.25rem;line-height:1.3">{esc(comps.index[0])}</div><div class="l">component owners blame most</div></div></div>""")
    left, right = st.container(key="v2top_search").columns([1.7, 1], gap="large")
    with left:
        H('<h2 style="margin-top:14px">Closest complaints</h2>')
        for t in res.itertuples():
            H(f"""<div class="card" style="margin-bottom:10px"><div style="display:flex;gap:12px;align-items:center;flex-wrap:wrap">
            <div class="sim" title="{t.similarity*100:.0f}% match"><i style="width:{t.similarity*100:.0f}%"></i></div><span class="pill blue">{t.similarity*100:.0f}% match</span>
            <b>{esc(vlabel(t.make, t.model))}</b><span style="opacity:.6">MY{t.model_year} · {dfull(t.received_date)} · {esc(nice(t.primary_component))}</span></div>
            <p style="margin:8px 0 0;opacity:.85">{esc(t.narrative)}…</p></div>""")
    with right:
        H('<h2 style="margin-top:14px">Where they come from</h2>')
        top = lines.head(8).iloc[::-1]
        fig = go.Figure(go.Bar(y=[vlabel(a, b) for a, b in top.index], x=top.values, orientation="h", marker_color=BLUE,
                               hovertemplate="%{y}: %{x} matches<extra></extra>"))
        fig.update_layout(height=40 + 34 * len(top), margin=dict(l=0, r=0, t=4, b=0), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                          xaxis=dict(gridcolor="rgba(128,128,128,.18)", dtick=1))
        static_chart(fig, key="srch_veh")
        for (mk_, md_), n in lines.head(5).items():
            c1, c2 = st.columns([3, 1.2])
            c1.markdown(f"**{vlabel(mk_, md_)}** · {n} match{'es' if n != 1 else ''}")
            c2.button("Open", key=f"sv{mk_}{md_}", on_click=go_to, args=("vehicle", mk_, md_), width="stretch")
        H('<h2 style="margin-top:18px">What owners blame</h2>')
        c = comps.head(6).iloc[::-1]
        fig2 = go.Figure(go.Bar(y=list(c.index), x=c.values, orientation="h", marker_color=VIOLET, hovertemplate="%{y}: %{x}<extra></extra>"))
        fig2.update_layout(height=40 + 34 * len(c), margin=dict(l=0, r=0, t=4, b=0), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                           xaxis=dict(gridcolor="rgba(128,128,128,.18)", dtick=1))
        static_chart(fig2, key="srch_comp")


@st.fragment
def ask_chat_panel() -> None:
    page_ask(chat=True)


def chat_fab() -> None:
    """The chat bubble: fixed at the bottom right of every page; click it to open the chat."""
    with st.container(key="chatfab"):
        with st.popover("Ask", icon=":material/chat_bubble:", help="Ask Vroomcheck a question about the data"):
            ask_chat_panel()


# ------------------------------------------------------------------ shell
st.markdown(CSS, unsafe_allow_html=True)
inject_loader()          # the car-and-smoke screen, shown while any page is loading
qp = st.query_params
if "page" not in st.session_state:
    st.session_state.page = qp.get("p", "home")
    st.session_state.make, st.session_state.model = qp.get("make"), qp.get("model")


def search_changed():
    pick = st.session_state.get("vsearch")
    if pick:
        mk, md = pick
        go_to("vehicle", mk, md)
        st.session_state.vsearch = None


veh = d_vehicles()
choices = list(zip(veh.make, veh.model))
nav = {"Overview": "home", "Vehicles": "vehicles", "VIN check": "vin", "Search": "search", "Agents": "agents"}


def nav_changed():
    if st.session_state.get("nav"):
        go_to(nav[st.session_state["nav"]])


# keep the tab bar in step with the current page (must happen before the widget is created)
cur = st.session_state.page if st.session_state.page in nav.values() else ("vehicles" if st.session_state.page == "vehicle" else "home")
st.session_state["nav"] = next(k for k, v in nav.items() if v == cur)
with st.container(key="topbar"):
    b1, b2, b3 = st.columns([1.2, 4, 2.4])
    b1.markdown(
        '<div class="vc brand"><svg width="34" height="34" viewBox="0 0 34 34" aria-hidden="true">'
        '<rect width="34" height="34" rx="10" fill="#4f7cf7"/>'
        '<path d="M9 11.5 L15.2 23 L25 9.5" fill="none" stroke="#fff" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>'
        '<circle cx="26.5" cy="8" r="3.4" fill="#ffb02e" stroke="#4f7cf7" stroke-width="1.6"/></svg>'
        '<span class="word">Vroom<b>check</b></span></div>', unsafe_allow_html=True)
    b2.segmented_control("Navigate", list(nav), key="nav", on_change=nav_changed, label_visibility="collapsed")
    b3.selectbox("Search", choices, index=None, placeholder="Find a vehicle, e.g. F-150", format_func=lambda x: vlabel(*x),
                 key="vsearch", on_change=search_changed, label_visibility="collapsed")

page = st.session_state.page
if page == "proof":                       # the proof lives on the Overview now; old links open it there
    st.session_state["show_proof"] = True
    page = "home"
elif page == "method":
    page = "home"
if page == "vehicle" and st.session_state.make:
    page_vehicle(st.session_state.make, st.session_state.model)
elif page == "vehicles":
    page_vehicles()
elif page == "vin":
    page_vin()
elif page == "search":
    page_search()
elif page == "agents":
    page_agents()
else:
    page_home()
st.caption("Built on public NHTSA data. Alerts are statistical signals for analyst review, not safety verdicts.")
chat_fab()
