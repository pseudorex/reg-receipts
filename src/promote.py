import json
from pathlib import Path
import sys

from src.config import RagConfig
from src.eval_run import REPORTS_DIR, run_eval
from src.experiments import EXPERIMENTS
from src.gate import check_gate
from src.releases import get_active, load_release, save_release, set_active

def promote(version, experiment_name, max_avg_input_tokens = 1000):

    if experiment_name not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment '{experiment_name}'. Choices: {', '.join(EXPERIMENTS)}")

    report_path = REPORTS_DIR / f"{experiment_name}.json"
    if report_path.exists():
        print(f"Using saved report: {report_path}")
        report = json.loads(report_path.read_text(encoding="utf-8"))
    else:
        print(f"No saved report for '{experiment_name}' -> running eval...")
        report = run_eval(experiment_name, EXPERIMENTS[experiment_name])
    
    active = get_active()
    active_metrics = active["metrics"] if active else None

    gate = check_gate(
        candidate_metrics=report["metrics"],
        active_metrics=active_metrics,
        max_avg_input_tokens=max_avg_input_tokens,
    )

    candidate_config = RagConfig(**report["config"])
    status = "promoted" if gate.passed else "rejected"
    reasons = gate.reasons if not gate.passed else ["Passed all quality and budget gates"]

    path = save_release(version, candidate_config, report["metrics"], status=status, reasons=reasons)
    print(f"\nSaved {path} -> status: {status.upper()}")
    for r in reasons:
        print(f"  - {r}")

    if gate.passed:
        set_active(version)
        print(f"ACTIVE release is now '{version}'.")
    else:
        current = active["version"] if active else "none"
        print(f"BLOCKED! ACTIVE release stays '{current}'.")

def rollback(version: str) -> None:
    target = load_release(version)
    if target["status"] != "promoted":
        raise ValueError(f"Refusing to roll back to '{version}' because its status is '{target['status']}'.")
    set_active(version)
    print(f"ROLLED BACK! ACTIVE release is now '{version}'.")

if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "rollback":
        rollback(sys.argv[2])
    elif len(sys.argv) == 3:
        promote(sys.argv[1], sys.argv[2])
    elif len(sys.argv) == 4 and sys.argv[3] == "--no-budget":
        promote(sys.argv[1], sys.argv[2], max_avg_input_tokens=None)
    else:
        print("Usage:")
        print("  python -m src.promote <version> <experiment_name> [--no-budget]")
        print("  python -m src.promote rollback <version>")
        raise SystemExit(1)