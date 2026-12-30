from dataclasses import dataclass

@dataclass(frozen=True)
class GateResult:
    passed: bool
    reasons: list[str]

def check_gate(candidate_metrics, active_metrics, min_faithfulness = 0.95, min_citation_rate = 0.85, max_avg_input_tokens = 1000):
    reasons = []

    if candidate_metrics["faithfulness_rate"] < min_faithfulness:
        reasons.append(
            f"Faithfulness {candidate_metrics['faithfulness_rate']:.1%} < floor {min_faithfulness:.1%}"
        )
    
    if candidate_metrics["citation_rate"] < min_citation_rate:
        reasons.append(
            f"Citation rate {candidate_metrics['citation_rate']:.1%} < floor {min_citation_rate:.1%}"
        )

    if max_avg_input_tokens is not None and candidate_metrics["avg_input_tokens"] > max_avg_input_tokens:
        reasons.append(
            f"Avg input tokens {candidate_metrics['avg_input_tokens']} > budget {max_avg_input_tokens}"
        )

    if active_metrics is not None:
        if candidate_metrics["faithfulness_rate"] < active_metrics["faithfulness_rate"]:
            reasons.append(
                f"Faithfulness regressed: {candidate_metrics['faithfulness_rate']:.1%} < active {active_metrics['faithfulness_rate']:.1%}"
            )
        if candidate_metrics["refusal_accuracy"] < active_metrics["refusal_accuracy"]:
            reasons.append(
                f"Refusal accuracy regressed: {candidate_metrics['refusal_accuracy']:.1%} < active {active_metrics['refusal_accuracy']:.1%}"
            )
        if candidate_metrics["hit_rate_at_k"] < active_metrics["hit_rate_at_k"]:
            reasons.append(
                f"Hit Rate@k regressed: {candidate_metrics['hit_rate_at_k']:.1%} < active {active_metrics['hit_rate_at_k']:.1%}"
            )

    return GateResult(passed=(len(reasons) == 0), reasons=reasons)