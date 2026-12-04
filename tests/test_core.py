"""Unit tests for the parts of Vroomcheck that must not silently regress:
the causal spike test, the ESV26-289 indicator and model-year test, narrative
cleaning and the verifier guardrail."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vroomcheck.agents import graph  # noqa: E402
from vroomcheck.detection.indicator import merge_events, score_indicator  # noqa: E402
from vroomcheck.detection.model_years import elevated_years  # noqa: E402
from vroomcheck.detection.spike import combine_flags, score_cluster  # noqa: E402
from vroomcheck.detection.text import clean_narrative  # noqa: E402

MONTHS = pd.date_range("2020-01-01", periods=36, freq="MS")
COMPONENTS = ["BRAKES", "ENGINE", "STEERING", "ELECTRICAL"]


def _fleet(bad_from: int | None = None) -> pd.DataFrame:
    """A fleet with an even complaint mix: one big seller, twenty small lines.
    From month bad_from, line SMALL_0 gets a surge of brake complaints. (With only a
    handful of lines, one surge shifts every other component's baseline, because the
    shares sum to one: a known limitation of the paper's normalisation.)"""
    rows = []
    for v, per in [("BIG", 100)] + [(f"SMALL_{i}", 4) for i in range(20)]:
        for comp in COMPONENTS:
            for i, m in enumerate(MONTHS):
                n = 20 if (v == "SMALL_0" and comp == "BRAKES" and bad_from is not None and i >= bad_from) else per
                rows.append(("MAKE", v, comp, m, n))
    return pd.DataFrame(rows, columns=["make", "model", "component", "month", "n"])


def test_indicator_ignores_volume_when_the_mix_is_normal():
    ind = score_indicator(_fleet(), MONTHS)
    big = ind[ind.model == "BIG"]
    assert big.n_12m.max() > 1000          # by far the most complaints ...
    assert not ind.is_elevated.any()       # ... but nobody's mix differs from the fleet
    assert big.p_indicator.abs().max() < 0.2


def test_indicator_flags_a_sustained_abnormal_share_causally():
    ind = score_indicator(_fleet(bad_from=20), MONTHS)
    bad = ind[(ind.model == "SMALL_0") & (ind.component == "BRAKES")].set_index("month")
    first = bad.index[bad.is_elevated][0]
    # the 6-month test window has to fill with elevated months first, as with the paper's 180 days
    assert first >= MONTHS[20] and first <= MONTHS[26]
    assert not ind[ind.model == "BIG"].is_elevated.any()
    # causal: scoring only the first 28 months gives the same flags for those months
    short = score_indicator(_fleet(bad_from=20).query("month < @MONTHS[28]"), MONTHS[:28])
    short = short[(short.model == "SMALL_0") & (short.component == "BRAKES")].set_index("month")
    assert short.is_elevated.any()
    assert short.is_elevated.equals(bad.is_elevated.iloc[:28])


def test_flags_less_than_a_year_apart_merge_into_one_event():
    months = pd.date_range("2020-01-01", periods=40, freq="MS")
    flagged = [0, 1, 2, 10, 11, 30]       # gap of 8 months merges; gap of 19 starts a new event
    ind = pd.DataFrame({"make": "M", "model": "X", "component": "BRAKES", "month": months, "n": 5.0,
                        "p_indicator": 0.9, "is_elevated": [i in flagged for i in range(40)]})
    ev = merge_events(ind)
    assert len(ev) == 2
    assert ev.start_month.tolist() == [months[0], months[30]]
    assert ev.flagged_months.tolist() == [5, 1]


def test_binomial_names_only_the_overrepresented_model_year():
    years = elevated_years(pd.Series({2018: 10, 2019: 60, 2020: 12, 2021: 9}))
    assert years.loc[years.is_elevated, "model_year"].tolist() == [2019]


def test_combine_flags_for_each_detector():
    p, q = pd.Series([True, True, False]), pd.Series([True, False, False])
    assert combine_flags(p, q, "poisson").tolist() == [True, True, False]
    assert combine_flags(p, q, "paper").tolist() == [True, False, False]
    assert combine_flags(p, q, "combined").tolist() == [True, False, False]
    assert combine_flags(p, q, "either").tolist() == [True, True, False]


def test_flat_series_never_spikes():
    counts = pd.Series(3.0, index=MONTHS)
    line = pd.Series(60.0, index=MONTHS)
    assert not score_cluster(counts, line).is_spike.any()


def test_sudden_rise_spikes_and_is_causal():
    counts = pd.Series(1.0, index=MONTHS)
    counts.iloc[24:] = 12.0
    line = pd.Series(80.0, index=MONTHS)
    s = score_cluster(counts, line)
    first = s.index[s.is_spike][0]
    assert first >= MONTHS[24]           # cannot fire before the rise happens
    assert first <= MONTHS[26]           # fires within a quarter of the rise
    # causal: truncating the future must not change past scores
    s_trunc = score_cluster(counts.iloc[:26], line.iloc[:26])
    assert s_trunc.is_spike.equals(s.is_spike.iloc[:26])


def test_fleet_growth_is_not_a_spike():
    # whole vehicle line grows 4x (new model launch) and the cluster grows with it
    ramp = np.linspace(1, 4, 36)
    counts = pd.Series(2.0 * ramp, index=MONTHS)
    line = pd.Series(100.0 * ramp, index=MONTHS)
    assert not score_cluster(counts, line).is_spike.any()


def test_clean_narrative_strips_boilerplate():
    t = ("THE CONTACT OWNS A 2019 FORD EXPLORER. THE CONTACT STATED THAT THE REAR SUSPENSION "
         "TOE LINK FRACTURED. THE MANUFACTURER WAS NOT NOTIFIED.")
    out = clean_narrative(t)
    assert "contact owns" not in out and "manufacturer was not notified" not in out
    assert "toe link fractured" in out


def test_verifier_rejects_uncited_and_unknown_ids(monkeypatch):
    monkeypatch.setattr(graph.llm, "active_provider", lambda: "offline")
    state = {
        "evidence": {"C-11111111": {"type": "complaint", "text": "steering locked"},
                     "R-23V100000": {"type": "recall", "text": "steering column"}},
        "draft": {"claims": [
            {"text": "Steering locks while driving.", "citations": ["C-11111111"]},
            {"text": "This affects 2 million cars.", "citations": []},
            {"text": "Matches recall R-99V999000.", "citations": ["R-99V999000"]},
        ]},
        "trace": [],
    }
    v = graph.verifier_agent(state)["verification"]["claims"]
    assert [c["verdict"] for c in v] == ["verified", "rejected", "rejected"]


def test_investigation_status_says_closed_and_outcome():
    assert graph.investigation_status("2026-03-06", "2026-08-04", None) == \
        "Opened 2026-03-06; closed 2026-08-04 without a recall."
    assert graph.investigation_status("2024-01-10", "2024-09-01", "24V500000") == \
        "Opened 2024-01-10; closed 2024-09-01 led to recall 24V500000."
    assert graph.investigation_status("2026-05-01", pd.NaT, None) == "Opened 2026-05-01; still open."
    assert graph.investigation_status("2026-05-01", None, "") == "Opened 2026-05-01; still open."


def test_verifier_sees_status_and_dates_not_just_text(monkeypatch):
    """A claim that a closed investigation is active must be checkable: the verifier gets its status."""
    seen = {}

    def fake_chat_json(system, user, temperature=0.1, role="draft"):
        seen["payload"] = user
        return {"results": [{"index": 0, "verdict": "unsupported", "reason": "investigation is closed"}]}

    monkeypatch.setattr(graph.llm, "active_provider", lambda: "groq")
    monkeypatch.setattr(graph.llm, "chat_json", fake_chat_json)
    state = {
        "evidence": {"I-DP26001": {"type": "investigation", "opened": "2026-03-06", "closed": "2026-08-04",
                                   "status": "closed", "recall": None, "similarity": 0.4,
                                   "text": "All wheel drive allegation. Opened 2026-03-06; closed 2026-08-04 "
                                           "without a recall."}},
        "draft": {"claims": [{"text": "The issue is under active NHTSA investigation.", "citations": ["I-DP26001"]}]},
        "trace": [],
    }
    v = graph.verifier_agent(state)["verification"]["claims"]
    assert v[0]["verdict"] == "rejected"
    assert '"status": "closed"' in seen["payload"] and '"closed": "2026-08-04"' in seen["payload"]
    assert "similarity" not in seen["payload"]          # scoring fields are not evidence


def test_unsupported_summary_is_retried_then_replaced(monkeypatch):
    """The summary is published too, so it is verified; an unsupported one never reaches the brief."""
    def fake_chat_json(system, user, temperature=0.1, role="draft"):
        return {"results": [{"index": 0, "verdict": "supported", "reason": "ok"},
                            {"index": 1, "verdict": "unsupported", "reason": "says active; DP26001 is closed"}]}

    monkeypatch.setattr(graph.llm, "active_provider", lambda: "groq")
    monkeypatch.setattr(graph.llm, "chat_json", fake_chat_json)
    state = {
        "evidence": {"C-11111111": {"type": "complaint", "text": "transfer case shaft sheared"}},
        "draft": {"summary": "The issue is under active NHTSA investigation.",
                  "claims": [{"text": "The transfer-case shaft shears.", "citations": ["C-11111111"]}]},
        "trace": [], "attempts": 1,
    }
    out = graph.verifier_agent(state)
    assert out["verification"]["summary"]["verdict"] == "rejected"
    assert "summary:" in out["feedback"]
    assert graph.route_after_verify({**state, **out}) == "retry"            # first attempt: redraft

    saved = {}
    monkeypatch.setattr(graph.q, "save_brief", lambda cid, b: saved.update(b))
    final = {**state, **out, "attempts": graph.MAX_ATTEMPTS, "cluster_id": "X",
             "cluster": {"min_model_year": 2022, "max_model_year": 2023, "make": "ACURA", "model": "MDX",
                         "status": "EMERGING"}}
    assert graph.route_after_verify(final) == "publish"                      # out of attempts
    brief = graph.publish(final)["brief"]
    assert brief["summary"] == "The transfer-case shaft shears."             # rebuilt from verified claims
    assert "active" not in brief["summary"] and brief["summary_replaced"]


def test_verifier_record_derives_status_for_investigator_records():
    """The Investigator's tool records carry dates and led_to_recall but no status; the verifier still gets one."""
    closed = graph._verifier_record({"type": "investigation", "opened": "2026-03-06", "closed": "2026-08-04",
                                     "led_to_recall": None, "subject": "All wheel drive allegation",
                                     "text": "Summary of the probe", "similarity": 0.4})
    assert closed["status"] == "closed"
    assert closed["status_detail"] == "Opened 2026-03-06; closed 2026-08-04 without a recall."
    assert closed["subject"] == "All wheel drive allegation" and "similarity" not in closed

    led = graph._verifier_record({"type": "investigation", "opened": "2024-01-10", "closed": "2024-09-01",
                                  "led_to_recall": "R-24V500000", "text": "x"})
    assert led["led_to_recall"] == "R-24V500000" and led["status_detail"].endswith("led to recall R-24V500000.")

    still_open = graph._verifier_record({"type": "investigation", "opened": "2026-05-01", "closed": None, "text": "x"})
    assert still_open["status"] == "open" and still_open["status_detail"] == "Opened 2026-05-01; still open."

    quick = graph._verifier_record({"type": "investigation", "status": "closed", "closed": "2026-08-04", "text": "x"})
    assert quick["status"] == "closed" and "status_detail" not in quick      # quick-brief records keep theirs


def test_investigator_publish_never_publishes_unverified_summary(monkeypatch):
    from vroomcheck.agents import investigator as inv

    saved = {}
    monkeypatch.setattr(inv.q, "save_brief", lambda cid, b: saved.update(b))
    state = {
        "run_id": "investigate-test", "cluster_id": "ACURA__MDX__000",
        "alert": {"min_model_year": 2022, "max_model_year": 2023, "make": "ACURA", "model": "MDX",
                  "status": "EMERGING"},
        "draft": {"title": "t", "summary": "The issue is under active NHTSA investigation.", "claims": []},
        "verification": {"claims": [{"text": "The transfer-case shaft shears.", "citations": ["C-1"],
                                     "verdict": "verified", "reason": "ok"}],
                         "reject_rate": 0.0,
                         "summary": {"verdict": "rejected", "reason": "DP26001 is closed"}},
        "evidence": {}, "findings": {}, "history": [], "tool_calls": 0, "attempts": 2,
    }
    brief = inv.publish(state)["brief"]
    assert brief["summary"] == "The transfer-case shaft shears."
    assert brief["summary_replaced"] == "DP26001 is closed" and saved["summary"] == brief["summary"]


def test_graph_retries_when_too_many_claims_rejected():
    assert graph.route_after_verify({"verification": {"reject_rate": 0.6}, "attempts": 1}) == "retry"
    assert graph.route_after_verify({"verification": {"reject_rate": 0.6}, "attempts": 2}) == "publish"
    assert graph.route_after_verify({"verification": {"reject_rate": 0.0}, "attempts": 1}) == "publish"


def _verify_with(monkeypatch, results, claims, evidence, cluster=None):
    seen = {}

    def fake_chat_json(system, user, temperature=0.1, role="draft"):
        seen["payload"] = json.loads(user)
        return {"results": results}

    monkeypatch.setattr(graph.llm, "active_provider", lambda: "groq")
    monkeypatch.setattr(graph.llm, "chat_json", fake_chat_json)
    state = {"evidence": evidence, "draft": {"claims": claims}, "trace": [], **({"cluster": cluster} if cluster else {})}
    return graph.verifier_agent(state)["verification"], seen["payload"]


def test_an_accurate_but_off_topic_claim_is_rejected(monkeypatch):
    """The VW ID.4 case: bulletins about unwanted braking cited for a defect of unwanted acceleration."""
    ev = {"C-1": {"type": "complaint", "selected_as": "representative",
                  "text": "car accelerated on its own while parking with the brake pressed"},
          "T-1": {"type": "service_bulletin", "text": "unwanted autonomous emergency braking"}}
    claims = [{"text": "Owners report acceleration while parking.", "citations": ["C-1"]},
              {"text": "Bulletins document unwanted emergency braking.", "citations": ["T-1"]}]
    v, payload = _verify_with(monkeypatch, [
        {"index": 0, "verdict": "supported", "relevant": True, "reason": "matches"},
        {"index": 1, "verdict": "supported", "relevant": False, "reason": "braking, not acceleration"}],
        claims, ev, cluster={"make": "VOLKSWAGEN", "model": "ID.4", "min_model_year": 2021, "max_model_year": 2025,
                             "top_component": "FORWARD COLLISION AVOIDANCE", "keywords": "accelerated, parking"})
    assert [c["verdict"] for c in v["claims"]] == ["verified", "rejected"]
    assert v["claims"][1]["reason"].startswith("Off-topic:") and v["claims"][1]["off_topic"]
    assert v["off_topic"] == 1
    # the verifier was told what the failure is, from the cluster and its representative complaints
    assert payload["alert"]["vehicle"] == "2021-2025 VOLKSWAGEN ID.4"
    assert "accelerated on its own" in payload["alert"]["owner_reports"][0]
    assert [c["index"] for c in payload["claims"]] == [0, 1]


def test_missing_relevance_answer_does_not_reject_a_supported_claim(monkeypatch):
    ev = {"C-1": {"type": "complaint", "text": "door handle snapped"}}
    v, _ = _verify_with(monkeypatch, [{"index": 0, "verdict": "supported", "reason": "ok"}],
                        [{"text": "Door handles snap.", "citations": ["C-1"]}], ev)
    assert v["claims"][0]["verdict"] == "verified" and v["off_topic"] == 0


def test_verifier_sees_complaint_mileage_and_harm():
    rec = graph._verifier_record({"type": "complaint", "text": "fuel pressure warning then fire",
                                  "vehicle": "2017 FORD F-250 SD", "miles": 65000, "injured": 1, "fire": True,
                                  "similarity": 0.56, "cluster_id": None})
    assert rec["miles"] == 65000 and rec["injured"] == 1 and rec["fire"] is True
    assert "similarity" not in rec and "cluster_id" not in rec
