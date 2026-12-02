"""Save one agent run as the presentation's demo run.

The run's steps (ML.AGENT_RUNS) and its brief (ML.BRIEF_RUNS) are written to app/demo_run.json. The
Agent Console replays the demo from that file, so it shows instantly, spends no LLM tokens and works
even when Groq is rate-limited or busy during the presentation.

    python scripts/save_demo_run.py investigate-20261202T060726-196753 --label "VW ID.4: unintended acceleration"
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vroomcheck.services import queries as q  # noqa: E402

DEMO_PATH = ROOT / "app" / "demo_run.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_id")
    ap.add_argument("--label", required=True, help="short name shown on the replay button")
    args = ap.parse_args()

    brief = q.load_run_brief(args.run_id)
    steps = q.run_steps(args.run_id)
    if brief is None or steps.empty:
        print(f"run {args.run_id} not found (it needs steps in ML.AGENT_RUNS and a brief in ML.BRIEF_RUNS)")
        return 1
    steps = steps.drop(columns=["created_at"], errors="ignore")
    demo = {"run_id": args.run_id, "cluster_id": brief["cluster_id"], "label": args.label,
            "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "steps": json.loads(steps.to_json(orient="records")), "brief": brief}
    DEMO_PATH.write_text(json.dumps(demo, indent=1, default=str) + "\n", encoding="utf-8")
    print(f"saved {len(demo['steps'])} steps and the brief of {args.run_id} to {DEMO_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
