"""Vroomcheck, redesigned dashboard.   streamlit run app/streamlit_app_v2.py

Same stack as the original dashboard (Streamlit + Plotly + vroomcheck.services). Opens on an
overview, gives every vehicle line its own page, and has a Proof page for the back-test.
"""
from __future__ import annotations

import html
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from vroomcheck.services import ui_data as ui  # noqa: E402

st.set_page_config(page_title="Vroomcheck", page_icon="🚗", layout="wide", initial_sidebar_state="collapsed")

BLUE, GREEN, AMBER, VIOLET, RED = "#4f7cf7", "#12a06b", "#e08a1e", "#7c5ce6", "#e5484d"
STATUS = {"EMERGING": ("red", "Emerging"), "WATCH": ("amber", "Watch"), "RECALLED": ("green", "Recalled"),
          "NON-DEFECT": ("gray", "Non-defect")}

CSS = """
<style>
#MainMenu,footer,header[data-testid="stHeader"]{visibility:hidden;height:0}
.block-container{max-width:1120px;padding-top:1.2rem;padding-bottom:4rem}
.vc{--ink:var(--text-color);--card:var(--secondary-background-color);--line:rgba(128,128,128,.22);--mut:rgba(128,128,128,.95)}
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
div[data-testid="stHorizontalBlock"]{align-items:center}
@media(max-width:800px){.vc .steps,.vc .kv{grid-template-columns:1fr 1fr}}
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
    (target or st).plotly_chart(fig, use_container_width=True, config=cfg, key=key)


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
    cases = [("Check a car by VIN", "Recalls and unrecalled complaint patterns for the exact model year.", "VIN check", "vin"),
             ("Find similar failures", "Describe a problem in plain words and see matching owner complaints.", "Search complaints", "search"),
             ("Look up any vehicle", "Every make and model has its own page, flagged or not.", "Browse vehicles", "vehicles"),
             ("See the evidence", "How many past recalls we would have caught early, and how early.", "See the proof", "proof")]
    for col, (t_, d_, b_, pg) in zip(st.columns(4), cases):
        with col.container(border=True):
            H(f'<b>{t_}</b><p class="sub" style="font-size:.88rem;margin:4px 0 8px">{d_}</p>')
            st.button(b_, key="case" + pg, on_click=go_to, args=(pg,), use_container_width=True)
    H('<div class="eyebrow" style="margin-top:28px">Needs attention</div><h2 style="margin-top:4px">Highest-priority emerging patterns</h2>'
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
    H(f"""<h2>It would have caught {nf(bt['flagged_early'])} past recalls early</h2>
    <p class="sub">Back-tested on real recalls since 2017, including where it falls short.</p>""")
    st.button("See the proof", on_click=go_to, args=("proof",))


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
    ev = st.dataframe(view, hide_index=True, use_container_width=True, height=560, on_select="rerun", selection_mode="single-row",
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
        cols = st.columns(2)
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


def page_proof():
    p = d_proof()
    s = p["summary"]
    names = {"poisson": ("Balanced", "Default. Fewest false alarms."), "either": ("Sensitive", "Catches the most recalls."),
             "paper": ("Fleet-normalised", "The research-paper method alone."), "combined": ("Strict", "Both methods must agree.")}
    order = [k for k in ["poisson", "either", "paper", "combined"] if any(r["detector"] == k for r in p["detectors"])]
    H(f"""<div class="eyebrow">Proof</div><h1>If we had been running, we would have flagged {nf(s['flagged_early'])} recalls before they happened</h1>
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
        "combined": ("Raises an alert only when both Balanced and Fleet-normalised agree.",
                     "Very few alerts and a slightly better share of them end in a recall, but it misses most recalls. Best when review time is scarce."),
    }[mode]
    H(f"""<div class="card" style="margin:6px 0 14px"><div class="eyebrow" style="margin-bottom:6px">What {esc(names[mode][0])} does</div>
    <p style="margin:0 0 8px">{how[0]}</p><p style="margin:0 0 8px;opacity:.8"><b>Trade-off.</b> {how[1]}</p>
    <div style="opacity:.65;font-size:.85rem">In the back-test: caught {nf(r['flagged_early'])} of {nf(r['recalls_detectable'])} detectable recalls early, median {r['median_lead_months']:.0f} months ahead, {r['alert_months_per_1000']:.0f} alert-months per 1,000.</div></div>""")
    c1, c2, c3 = st.columns([1.3, 1, 1])
    with c1:
        with st.container(border=True):
            a, b = st.columns([1, 1.2])
            a.plotly_chart(ring(r["pct_flagged_of_detectable"]), use_container_width=True, config={"displayModeBar": False})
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
    cols = st.columns(2)
    for i, b in enumerate(p["best_catches"]):
        with cols[i % 2].container(border=True):
            H(f"""<span class="pill green">{round(b['lead_months'])} months early</span>
            <h3 style="margin:8px 0 4px;font-size:1.05rem">{esc(vlabel(b['make'], b['model']))}: {esc(nice(b['component_tops'].split('|')[0]))}</h3>
            <p class="sub" style="font-size:.9rem;margin:0 0 6px">{esc((b.get('consequence_summary') or '')[:150])}</p>
            <div style="opacity:.6;font-size:.85rem">Alert {dt(b['first_alert_month'])} → recall {dt(b['recall_date'])} · {nf(b['potentially_affected'])} vehicles</div>""")
            st.button("Open vehicle", key=f"ex{i}", on_click=go_to, args=("vehicle", b["make"], b["model"]))

    rows = "".join(
        f'<tr class="{"me" if k == mode else ""}"><td>{names[k][0]}</td><td>{nf(x["flagged_early"])} of {nf(x["recalls_detectable"])} ({x["pct_flagged_of_detectable"]:.0f}%)</td>'
        f'<td>{x["median_lead_months"]:.0f} months</td><td>{x["alert_months_per_1000"]:.0f}</td><td>{x["precision_proxy_pct"]:.0f}%</td></tr>'
        for k in order for x in p["detectors"] if x["detector"] == k)
    H(f"""<h2>The trade-off, honestly</h2><p class="sub">Catching more recalls means reviewing more alerts. Balanced is the default.</p>
    <div class="card"><table class="cmp"><tr><th>Mode</th><th>Recalls caught early</th><th>Median head start</th><th>Alert months per 1,000</th><th>Alerts later recalled</th></tr>{rows}</table></div>
    <p class="sub" style="margin-top:12px">Known limits: clusters use full-history complaints, so grouping has seen some post-recall data (the spike test itself is strictly causal),
    and only about 28% of complaints land in a cluster. Every AI-written claim must cite a real record, enforced by a verifier.</p>""")



# ------------------------------------------------------------------ extra business cases
@st.cache_data(ttl=600, show_spinner=False)
def d_vin(vin: str):
    from vroomcheck.services import queries as q
    return q.vin_check(vin)


@st.cache_data(ttl=600, show_spinner=False)
def d_q(fn: str, *args):
    from vroomcheck.services import queries as q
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
        submitted = c2.form_submit_button("Check VIN", type="primary", use_container_width=True)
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


def page_search():
    H("""<div class="eyebrow">Business case: find similar failures</div><h1>Search what owners are saying</h1>
    <p class="lede">Describe a failure in your own words. We find the owner complaints that mean the same thing, even when they use different words, and show which vehicles they come from.</p>""")
    examples = ["car suddenly lost power on the highway and the screen went black", "brakes felt soft and the pedal went to the floor",
                "door would not open from the outside", "smell of burning plastic coming from the dashboard"]
    st.session_state.setdefault("sq", examples[0])

    def pick_example():
        if st.session_state.get("ex"):
            st.session_state.sq = st.session_state.ex

    st.pills("Examples", examples, key="ex", label_visibility="collapsed", on_change=pick_example)
    with st.form("sform", border=False):
        text = st.text_area("Describe the failure", value=st.session_state.sq, height=80, label_visibility="collapsed")
        c1, c2, c3, c4 = st.columns([2, 2, 1.4, 1])
        mk = c1.text_input("Make", placeholder="Make (optional)", label_visibility="collapsed")
        md = c2.text_input("Model", placeholder="Model (optional)", label_visibility="collapsed")
        k = c3.selectbox("Results", [10, 20, 30], label_visibility="collapsed")
        submitted = c4.form_submit_button("Search", type="primary", use_container_width=True)
    if submitted:
        st.session_state.sq = text
        st.session_state.sparams = (text, mk.strip() or None, md.strip() or None, k)
    params = st.session_state.get("sparams")
    if not params:
        return
    with st.spinner("Searching meaning, not just keywords… (the first search loads the language model)"):
        res = d_q("search_complaints", *params)
    if res.empty:
        st.info("No matching complaints. Try describing the symptom differently.")
        return
    top = res.groupby(["make", "model"]).size().sort_values(ascending=False).head(5)
    H('<h2>Where these complaints come from</h2><p class="sub">Vehicles with the most matches among the top results.</p>')
    cols = st.columns(len(top))
    for col, ((mk_, md_), n) in zip(cols, top.items()):
        with col:
            H(f'<div class="card stat"><div class="v">{n}</div><div class="l">{esc(vlabel(mk_, md_))}</div></div>')
            st.button("Open", key=f"sv{mk_}{md_}", on_click=go_to, args=("vehicle", mk_, md_), use_container_width=True)
    H('<h2>Matching complaints</h2>')
    for t in res.itertuples():
        H(f"""<div class="card" style="margin-bottom:10px"><div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap">
        <span class="pill blue">{t.similarity*100:.0f}% match</span><b>{esc(vlabel(t.make, t.model))}</b><span style="opacity:.6">MY{t.model_year} · {dfull(t.received_date)} · {esc(nice(t.primary_component))}</span></div>
        <p style="margin:8px 0 0;opacity:.85">{esc(t.narrative)}…</p></div>""")


def page_method():
    H("""<div class="eyebrow">Business case: why the detection is trustworthy</div><h1>Two detectors, compared</h1>
    <p class="lede">Our first detector asks <i>"is this pattern growing faster than its own history?"</i> A research method (NHTSA paper ESV26-289) asks a different question:
    <i>"is this vehicle's share of complaints unusually high compared with the rest of the fleet?"</i> A best-seller isn't flagged just for selling a lot.</p>""")
    cmp = d_proof()["detectors"]
    names = {"poisson": "Before (our original)", "paper": "Research method", "combined": "Both must agree", "either": "Either one"}
    rows_ = "".join(f"<tr><td>{names.get(x['detector'], x['detector'])}</td><td>{nf(x['flagged_early'])} of {nf(x['recalls_detectable'])}</td><td>{x['median_lead_months']:.0f} months</td>"
                    f"<td>{x['alert_months_per_1000']:.0f}</td><td>{x['precision_proxy_pct']:.0f}%</td></tr>" for x in cmp)
    H(f"""<h2>Before and after, same recalls</h2><p class="sub">The same back-test run under each detector.</p>
    <div class="card"><table class="cmp"><tr><th>Detector</th><th>Recalls caught early</th><th>Median head start</th><th>Alert months per 1,000</th><th>Alerts later recalled</th></tr>{rows_}</table></div>
    <p class="sub" style="margin-top:10px">The research method catches more recalls and earlier, but raises about twelve times as many alerts, without a better share of alerts being followed by a recall.</p>""")

    H('<h2>Why normalise: raw counts versus the fleet-normalised signal</h2><p class="sub">Pick a component and compare vehicle lines. Raw counts reward big sellers; the indicator does not.</p>')
    comps = d_q("indicator_components")
    comp = st.selectbox("Component", comps, index=comps.index("ENGINE") if "ENGINE" in comps else 0, format_func=nice)
    veh_ = d_q("indicator_vehicles", comp)
    labels = [f"{r.make} {r.model}" for r in veh_.itertuples()]
    default = [f"{g.make.iat[0]} {g.model.iat[0]}" for g in (veh_[veh_.elevated_months == 0], veh_[veh_.elevated_months > 0]) if len(g)]
    pick = st.multiselect("Vehicle lines", labels, default=default, format_func=lambda x: nice(x))
    chosen = [tuple(veh_.iloc[labels.index(x)][["make", "model"]]) for x in pick]
    ser = d_q("indicator_series", comp, chosen) if chosen else pd.DataFrame()
    if len(ser):
        ser["vehicle"] = ser.make + " " + ser.model
        f1, f2 = go.Figure(), go.Figure()
        for i, (vn, g) in enumerate(ser.groupby("vehicle")):
            col = FLAG_COLORS[i % len(FLAG_COLORS)]
            f1.add_scatter(x=g.month, y=g.n_12m, name=nice(vn), line=dict(color=col, width=2))
            f2.add_scatter(x=g.month, y=g.p_indicator, name=nice(vn), line=dict(color=col, width=2), showlegend=False)
            e = g[g.is_elevated]
            f2.add_scatter(x=e.month, y=e.p_indicator, mode="markers", showlegend=False, marker=dict(color=RED, size=5), hoverinfo="skip")
        for f, t_ in ((f1, "Complaints in the trailing 12 months (raw)"), (f2, "Fleet-normalised indicator (red = sustained elevation flagged)")):
            f.update_layout(height=300, title=dict(text=t_, font=dict(size=13)), margin=dict(l=0, r=0, t=40, b=0), plot_bgcolor="rgba(0,0,0,0)",
                            paper_bgcolor="rgba(0,0,0,0)", dragmode=False, legend=dict(orientation="h", y=-0.2), xaxis=dict(fixedrange=True),
                            yaxis=dict(gridcolor="rgba(128,128,128,.18)", fixedrange=True))
        f2.update_yaxes(range=[-1, 1])
        a, b = st.columns(2)
        chart(f1, key="m1", target=a)
        chart(f2, key="m2", target=b)
    acc = d_q("model_year_accuracy")
    if len(acc):
        H('<h2>Which model years are affected?</h2><p class="sub">Scored against the model years each matched recall actually covered.</p>')
        nm = {"binomial": "Statistical test (after)", "cluster_span": "Whole span of the pattern (before)"}
        rows2 = "".join(f"<tr><td>{nm.get(t.method, t.method)}</td><td>{t.years_named:.1f}</td><td>{t.precision:.0%}</td><td>{t.recall:.0%}</td></tr>" for t in acc.itertuples())
        H(f'<div class="card"><table class="cmp"><tr><th>Method</th><th>Years named</th><th>Of those named, right</th><th>Of the true years, found</th></tr>{rows2}</table></div>'
          '<p class="sub" style="margin-top:10px">The statistical test is conservative: it names fewer model years, and more of them are right.</p>')


# ------------------------------------------------------------------ shell
st.markdown(CSS, unsafe_allow_html=True)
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
b1, b2, b3 = st.columns([1.2, 4, 2.2])
b1.markdown('<div class="vc"><b style="font-size:1.15rem">🚗 Vroomcheck</b></div>', unsafe_allow_html=True)
nav = {"Overview": "home", "Vehicles": "vehicles", "VIN check": "vin", "Search": "search", "Proof": "proof", "Method": "method"}


def nav_changed():
    go_to(nav[st.session_state["nav"]]) if st.session_state.get("nav") else None


# keep the tab bar in step with the current page (must happen before the widget is created)
cur = st.session_state.page if st.session_state.page in nav.values() else ("vehicles" if st.session_state.page == "vehicle" else "home")
st.session_state["nav"] = next(k for k, v in nav.items() if v == cur)
b2.segmented_control("Navigate", list(nav), key="nav", on_change=nav_changed, label_visibility="collapsed")
b3.selectbox("Search", choices, index=None, placeholder="Search any vehicle, e.g. Ford F-150", format_func=lambda x: vlabel(*x),
             key="vsearch", on_change=search_changed, label_visibility="collapsed")
st.divider()

page = st.session_state.page
if page == "vehicle" and st.session_state.make:
    page_vehicle(st.session_state.make, st.session_state.model)
elif page == "vehicles":
    page_vehicles()
elif page == "proof":
    page_proof()
elif page == "vin":
    page_vin()
elif page == "search":
    page_search()
elif page == "method":
    page_method()
else:
    page_home()
st.caption("Built on public NHTSA data. Alerts are statistical signals for analyst review, not safety verdicts.")
