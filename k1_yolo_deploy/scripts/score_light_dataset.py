from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate light source scoring dataset.")
    parser.add_argument("--dataset", default="testdata/light_source_scoring_cases.json")
    parser.add_argument("--tolerance", type=float, default=0.001)
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    weights = data["weights"]
    failures: list[str] = []

    for case in data["cases"]:
        scored = []
        for candidate in case["candidates"]:
            score = (
                weights["class_confidence"] * candidate["class_confidence"]
                + weights["light_strength"] * candidate["light_strength"]
                + weights["temporal_stability"] * candidate["temporal_stability"]
                + weights["position_continuity"] * candidate["position_continuity"]
                + weights["pv_output_gain"] * candidate["pv_output_gain"]
            )
            candidate["actual_score"] = round(score, 4)
            expected = candidate.get("expected_score")
            if expected is not None and abs(score - expected) > args.tolerance:
                failures.append(
                    f"{case['case_id']}:{candidate['target_id']} expected {expected:.4f}, got {score:.4f}"
                )
            scored.append(candidate)

        min_select_score = case.get("min_select_score", 0.0)
        winner = max(scored, key=lambda item: item["actual_score"]) if scored else None
        actual_target_id = None
        if winner is not None and winner["actual_score"] >= min_select_score:
            actual_target_id = winner["target_id"]
        if actual_target_id != case["expected_target_id"]:
            failures.append(f"{case['case_id']} expected winner {case['expected_target_id']}, got {actual_target_id}")

    print(json.dumps({"ok": not failures, "failures": failures, "cases": len(data["cases"])}, ensure_ascii=False, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
