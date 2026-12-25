import json
from pathlib import Path

REPORTS_DIR = Path("eval/reports")

def compare_reports(reports_dir = REPORTS_DIR):
    files = sorted(reports_dir.glob("*.json"))
    if not files:
        print(f"No reports found in {reports_dir}")
        return
    
    reports = [json.loads(f.read_text(encoding="utf-8")) for f in files]

    header = (
        f"{'Config':<18} | {'Hit@k':>7} | {'MRR':>6} | "
        f"{'RefusalAcc':>10} | {'CiteRate':>8} | {'Faithful':>8} | "
        f"{'AvgTok':>6} | {'AvgMs':>6}"
    )
    print("\n" + header)
    print("-" * len(header))

    for r in reports:
        m = r["metrics"]
        print(
            f"{r['name']:<18} | "
            f"{m['hit_rate_at_k']:>6.1%} | "
            f"{m['mrr']:>6.4f} | "
            f"{m['refusal_accuracy']:>9.1%} | "
            f"{m['citation_rate']:>7.1%} | "
            f"{m['faithfulness_rate']:>7.1%} | "
            f"{m['avg_input_tokens']:>6} | "
            f"{m['avg_latency_ms']:>6}"
        )
    print()


if __name__ == "__main__":
    compare_reports()