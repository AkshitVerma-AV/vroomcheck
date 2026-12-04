"""Ask Vroomcheck page, shared by both dashboards.

    v1 (streamlit_app.py):     elif page == "Ask Vroomcheck": from ask_page import render; render()
    v2 (streamlit_app_v2.py):  a fourth section under Agents, styled with v2's .card / .pill / .kv / .cmp

A question costs two LLM calls (writing the SQL, then the sentence). The last answer to each question is
kept in st.session_state, so reruns and repeated questions never call the LLM again, and the recent
questions are read back from ML.AGENT_RUNS without the LLM.
"""
from __future__ import annotations

import html
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vroomcheck.agents import ask as asker  # noqa: E402
from vroomcheck.agents import llm  # noqa: E402

EXAMPLES = [   # from tests/ask_vroomcheck_questions.csv, all checked against the warehouse
    "Top 5 components by complaints for the Tesla Model Y",
    "Monthly complaints for the Honda CR-V in 2024",
    "Which recalls cover the 2020 Kia Telluride?",
    "Which EMERGING alerts involve at least one reported death?",
    "How many defect clusters are EMERGING, RECALLED, WATCH and NON-DEFECT?",
]
STATUS = {"answered": ("green", "Answered"), "unanswerable": ("amber", "The data can't answer this"),
          "refused": ("red", "Refused: Ask only reads data"), "failed": ("red", "Failed")}
SHORT = {"answered": "Answered", "unanswerable": "Can't answer", "refused": "Refused", "failed": "Failed"}
GUARDRAILS = "one SELECT · MARTS and ML only · at most 200 rows · read-only role"
COST_NOTE = "about $0.0065 per question on gpt-6.2-sol"
TABLE_ROWS_INLINE = 20          # v2 shows small results as a styled table, bigger ones as a dataframe


# ------------------------------------------------------------------ helpers
def _is_v2() -> bool:
    main = sys.modules.get("__main__")
    return Path(getattr(main, "__file__", "") or "").stem.endswith("_v2")


def _esc(x) -> str:
    # escape HTML, and $ so Streamlit's Markdown never reads an amount as LaTeX
    return html.escape(str(x if x is not None else "")).replace("$", "&#36;")


def _html(markup: str) -> None:
    """Like v2's H(): render inside the .vc scope, with lines joined so Markdown sees no code block."""
    body = " ".join(line.strip() for line in markup.strip().splitlines())
    st.markdown(f'<div class="vc">{body}</div>', unsafe_allow_html=True)


def _key(question: str) -> str:
    return " ".join(question.lower().split())


@st.cache_data(ttl=60, show_spinner=False)
def _recent() -> list[dict]:
    return asker.recent_runs(10)


def _model() -> tuple[str, str]:
    first = llm.candidates("draft")[:1]
    return first[0] if first else ("offline", "none")


def _fill() -> None:
    pick = st.session_state.get("ask_examples")
    if pick:
        st.session_state["ask_q"] = pick
        st.session_state["ask_examples"] = None


def _show_from_log(run: dict) -> None:
    st.session_state["ask_shown"] = {**run, "source": "log"}
    st.session_state["ask_q"] = run.get("question") or ""


# ------------------------------------------------------------------ result
def _status_line(r: dict, v2: bool) -> None:
    colour, label = STATUS.get(r["status"], ("gray", r["status"]))
    src = {"log": "from the run log, no LLM call", "session": "from this session, no LLM call"}.get(r.get("source"), "")
    attempts = f"{r['attempts']} attempt{'s' if r['attempts'] != 1 else ''}"
    if v2:
        extra = f' <span class="meta">· {attempts}{" · " + _esc(src) if src else ""}</span>'
        _html(f'<span class="pill {colour}">{_esc(label)}</span>{extra}')
    else:
        st.badge(label, color={"amber": "orange"}.get(colour, colour))
        st.caption(attempts + (f" · {src}" if src else ""))


def _table(r: dict, v2: bool) -> None:
    if not r.get("columns"):
        if (r.get("source") == "log" and r.get("sql") and
                st.button("Show the rows (re-runs the logged SQL on the read-only role; no LLM)",
                          key=f"ask_rerun_{r['run_id']}")):
            try:
                r["columns"], r["rows"] = asker.rerun_sql(r["sql"])
                st.rerun()
            except Exception as e:                     # the log is history; the data may have moved on
                st.error(f"Could not run the logged query again: {e}")
        return
    df = pd.DataFrame(r["rows"], columns=r["columns"])
    if v2 and 0 < len(df) <= TABLE_ROWS_INLINE and len(df.columns) <= 6:
        head = "".join(f"<th>{_esc(c)}</th>" for c in df.columns)
        body = "".join("<tr>" + "".join(f"<td>{_esc('' if v is None else v)}</td>" for v in row) + "</tr>"
                       for row in df.itertuples(index=False))
        _html(f'<div class="card" style="padding:6px 14px"><table class="cmp"><tr>{head}</tr>{body}</table></div>')
    else:
        st.dataframe(df, hide_index=True, width="stretch")
    st.download_button("Download CSV", df.to_csv(index=False).encode("utf-8"), file_name=f"{r['run_id']}.csv",
                       mime="text/csv", key=f"ask_csv_{r['run_id']}")


def _show(r: dict, v2: bool) -> None:
    if v2:
        _html(f'<div class="card" style="margin:10px 0 8px"><div class="eyebrow">{_esc(r.get("question", ""))}</div>'
              f'<div style="font-size:1.35rem;font-weight:600;line-height:1.4;margin-top:6px">{_esc(r["answer"])}</div></div>')
    else:
        with st.container(border=True):
            st.caption(r.get("question", ""))
            st.markdown(f'<div style="font-size:1.35rem;font-weight:600;line-height:1.4">{_esc(r["answer"])}</div>',
                        unsafe_allow_html=True)
    _status_line(r, v2)
    _table(r, v2)
    if r.get("sql") or r.get("explanation"):
        with st.expander("The SQL and the model's explanation"):
            if r.get("sql"):
                st.code(r["sql"], language="sql")
            st.markdown(r.get("explanation") or "_No explanation was kept for this run._")
    st.caption(f"🔒 Guardrails: {GUARDRAILS}")
    st.caption(f"Run ID `{r['run_id']}` · logged in ML.AGENT_RUNS")


# ------------------------------------------------------------------ recent questions
def _recent_list(v2: bool) -> None:
    try:
        runs = _recent()
    except Exception as e:
        st.caption(f"The run log could not be read ({type(e).__name__}).")
        return
    if not runs:
        st.caption("No questions asked yet.")
        return
    for run in runs:
        colour = STATUS.get(run["status"], ("gray", ""))[0]
        label = SHORT.get(run["status"], run["status"])
        when = pd.Timestamp(run["asked_at"]).strftime("%d %b %H:%M") if run.get("asked_at") is not None else ""
        c1, c2, c3 = st.columns([4.4, 1.6, 1.5])
        c1.button(run["question"] or "(no question)", key=f"ask_recent_{run['run_id']}", type="tertiary",
                  on_click=_show_from_log, args=(run,), help="Show this answer again from the run log (no LLM call)")
        if v2:
            with c2:
                _html(f'<span class="pill {colour}">{_esc(label)}</span>')
            with c3:
                _html(f'<span class="meta">{_esc(when)} · {run["tokens"]:,} tok</span>')
        else:
            c2.badge(label, color={"amber": "orange"}.get(colour, colour))
            c3.caption(f"{when} · {run['tokens']:,} tokens")


# ------------------------------------------------------------------ page
def render() -> None:
    v2 = _is_v2()
    provider, model = _model()
    offline = llm.active_provider() == "offline"
    intro = ("Ask a question about the NHTSA complaints, recalls, investigations and Vroomcheck's alerts in plain English. "
             "An LLM writes one read-only SQL query, the guardrails check it, the read-only role runs it, and the answer "
             "uses only the numbers that came back. If the data cannot answer, it says so instead of guessing.")
    cost = f"Model: {model} ({provider}) · {COST_NOTE} · repeats and past questions are free"
    if v2:
        _html(f'<h2 style="margin-top:6px">Ask Vroomcheck</h2><p class="sub">{_esc(intro)}</p>'
              f'<p class="meta" style="margin:-4px 0 10px">{_esc(cost)}</p>')
    else:
        st.header("Ask Vroomcheck")
        st.write(intro)
        st.caption(cost)

    st.session_state.setdefault("ask_q", "")
    st.session_state.setdefault("ask_cache", {})
    st.pills("Try an example", EXAMPLES, key="ask_examples", on_change=_fill,
             help="Fills the question box; press Ask to run it")
    with st.form("ask_form", border=False):
        c1, c2 = st.columns([6, 1])
        c1.text_input("Question", key="ask_q", placeholder="e.g. How many complaints report a fire for the 2021 Ford Explorer?",
                      label_visibility="collapsed")
        asked = c2.form_submit_button("Ask", type="primary", width="stretch", disabled=offline)
    if offline:
        st.warning(asker.NO_KEY_MESSAGE)

    question = st.session_state["ask_q"].strip()
    if asked and question:
        cached = st.session_state["ask_cache"].get(_key(question))
        if cached:
            st.session_state["ask_shown"] = {**cached, "source": "session"}
        else:
            with st.spinner("Writing the query, checking it and running it on the read-only role …"):
                res = {**asker.ask(question), "question": question}
            st.session_state["ask_cache"][_key(question)] = res
            st.session_state["ask_shown"] = res
            _recent.clear()
    elif asked:
        st.info("Type a question first, or pick an example.")

    shown = st.session_state.get("ask_shown")
    if shown:
        _show(shown, v2)
        if shown.get("source") == "session" and st.button("Ask again (new LLM call)", key="ask_again"):
            st.session_state["ask_cache"].pop(_key(shown["question"]), None)
            with st.spinner("Asking again …"):
                res = {**asker.ask(shown["question"]), "question": shown["question"]}
            st.session_state["ask_cache"][_key(shown["question"])] = res
            st.session_state["ask_shown"] = res
            _recent.clear()
            st.rerun()

    if v2:
        _html('<div class="eyebrow" style="margin:22px 0 4px">Recent questions</div>')
    else:
        st.subheader("Recent questions")
    st.caption("The last 10 questions from the run log, by anyone. Click one to see its answer again; no LLM call.")
    _recent_list(v2)
