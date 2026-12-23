"""Example usage demonstrating Member 4 FastAPI backend integration."""

from __future__ import annotations

import json
from pathlib import Path

from generative_ai.evaluation_pipeline import run_summary_evaluation
from generative_ai.factual_checks import check_factual_consistency
from generative_ai.hallucination_detector import detect_hallucinations
from generative_ai.llm_judge import evaluate_summary
from generative_ai.summary_generator import generate_summary


def main() -> None:
    mock_path = Path(__file__).parent / "mock_predictions.json"
    sample = json.loads(mock_path.read_text(encoding="utf-8"))["valid_examples"][0]

    print("=== 1. generate_summary ===")
    summary_res = generate_summary(sample)
    print(json.dumps(summary_res, indent=2))

    print("\n=== 2. check_factual_consistency ===")
    print(json.dumps(check_factual_consistency(sample, summary_res["summary"]), indent=2))

    print("\n=== 3. detect_hallucinations ===")
    print(json.dumps(detect_hallucinations(sample, summary_res["summary"]), indent=2))

    print("\n=== 4. evaluate_summary ===")
    print(json.dumps(evaluate_summary(sample, summary_res["summary"]), indent=2))

    print("\n=== 5. run_summary_evaluation (combined endpoint helper) ===")
    print(json.dumps(run_summary_evaluation(sample), indent=2))


if __name__ == "__main__":
    main()
