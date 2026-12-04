"""Human approval step: an analyst decides on each AI brief before it counts as published.

    approve     the brief is published (the Emerging page and the MCP tools show it as approved)
    reject      the brief stays unpublished; the reason is required and kept
    send back   the reason is required, and the Investigator runs again with it as guidance, so the new
                brief addresses what the analyst objected to; it then waits in the Review queue

Every decision is a row in ML.BRIEF_REVIEWS and a step in ML.AGENT_RUNS (agent "human_review"), so the
full chain can be traced: Supervisor -> Investigator -> analyst -> follow-up investigation.
"""
from __future__ import annotations

import logging
import time

from vroomcheck.agents import runlog
from vroomcheck.services import queries as q

log = logging.getLogger(__name__)
DECISIONS = {"approve": "approved", "reject": "rejected", "send_back": "sent_back"}
NEEDS_COMMENT = {"reject", "send_back"}
MIN_COMMENT = 5


class ReviewError(ValueError):
    """The decision cannot be recorded (unknown decision, missing reviewer or comment)."""


def status_label(decision: str | None) -> str:
    return {"approved": "approved and published", "rejected": "rejected", "sent_back": "sent back for a new investigation",
            None: "waiting for review", "waiting": "waiting for review"}.get(decision, str(decision))


def decide(run_id: str, cluster_id: str, decision: str, reviewer: str, comment: str = "") -> dict:
    """Record an analyst's decision on the brief from one run. For "send_back", also run the
    Investigator again with the comment as guidance (about two minutes) and link the new run."""
    if decision not in DECISIONS:
        raise ReviewError(f"unknown decision {decision!r}; use one of {', '.join(DECISIONS)}")
    reviewer = " ".join(str(reviewer or "").split())[:60]
    comment = str(comment or "").strip()[:1000]
    if not reviewer:
        raise ReviewError("enter your name before deciding")
    if decision in NEEDS_COMMENT and len(comment) < MIN_COMMENT:
        raise ReviewError("say why: a reason is required to reject a brief or send it back")

    review_id = runlog.new_run_id("review")
    record = {"review_id": review_id, "run_id": run_id, "cluster_id": cluster_id, "decision": DECISIONS[decision],
              "comment": comment or None, "reviewer": reviewer, "follow_up_run_id": None}
    q.save_review(record)
    t0 = time.perf_counter()
    if decision == "send_back":
        from vroomcheck.agents.investigator import investigate

        guidance = (f"An analyst ({reviewer}) sent the previous brief for this alert back. Their comment: "
                    f"\"{comment}\". Address it: look for the evidence they ask for, and do not repeat what they "
                    f"objected to.")
        b = investigate(cluster_id, guidance=guidance, requested_by=review_id)
        record["follow_up_run_id"] = b["run_id"]
        record["follow_up_title"] = b.get("title")
        q.set_review_follow_up(review_id, b["run_id"])
    # "alert" rather than "cluster_id": the Agent Console lists an alert's runs by a first step's cluster_id,
    # and a review is not an agent run of that alert
    runlog.log_step(review_id, "human_review", tool="analyst",
                    input={"brief_run": run_id, "alert": cluster_id, "decision": record["decision"],
                           "reviewer": reviewer, "follow_up_run": record["follow_up_run_id"]},
                    output_summary=f"{reviewer}: {status_label(record['decision'])}" + (f": {comment[:300]}" if comment else ""),
                    seconds=time.perf_counter() - t0)
    log.info("review %s: %s %s by %s", review_id, record["decision"], run_id, reviewer)
    return record
