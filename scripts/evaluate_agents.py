"""Evaluate the AI agents and save the results to app/eval_results.json (shown on the Evaluation page).

    python scripts/evaluate_agents.py                  # all measures, running the Investigator on 8 recalled alerts
    python scripts/evaluate_agents.py --no-new-runs    # only measures on existing runs and briefs (cheap)
    python scripts/evaluate_agents.py --recalled 4     # a smaller recalled-alert sample

Costs money when OPENAI_API_KEY is set: about $0.06-0.10 per new investigation, plus the judge's checks.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vroomcheck.evaluation.agent_eval import RESULTS_PATH, evaluate  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-new-runs", action="store_true", help="don't run new investigations")
    ap.add_argument("--recalled", type=int, default=8, help="recalled alerts to evaluate (default 8)")
    ap.add_argument("--rerun-recalled", action="store_true",
                    help="investigate the recalled alerts again after an agent change; keeps the old results as 'before'")
    ap.add_argument("--label", help="a name for this round, e.g. 'with vehicle_recalls tool'")
    ap.add_argument("--rerun-only", nargs="*", default=None, metavar="CLUSTER_ID",
                    help="investigate only these recalled alerts again, reusing the latest runs for the rest")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    r = evaluate(new_runs=not args.no_new_runs, recalled_n=args.recalled, rerun_recalled=args.rerun_recalled,
                 label=args.label, rerun_only=args.rerun_only)
    summary = {
        "cost_speed": {k: v for k, v in r["cost_speed"].items() if k != "runs"},
        "judged_claims": {k: v for k, v in r["judged_claims"].items() if k != "claims"},
        "verifier_catch": {k: v for k, v in r["verifier_catch"].items() if k != "rows"},
        "recalled_alerts": {k: v for k, v in r["recalled_alerts"].items() if k != "cases"},
        "recalled_alerts_before": {k: v for k, v in r.get("recalled_alerts_before", {}).items() if k != "cases"},
        "evaluation_cost": {k: v for k, v in r["evaluation_cost"].items() if k != "calls"},
    }
    print(json.dumps(summary, indent=1, default=str))
    print(f"saved to {RESULTS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
