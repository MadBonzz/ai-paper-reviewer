"""Analyze saved baseline results without rerunning model calls."""

from __future__ import annotations

import argparse
import bisect
import json
import math
import re
import statistics
from pathlib import Path


EVALS_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS = EVALS_DIR / "baseline_results.jsonl"
DEFAULT_POOLS = EVALS_DIR / "cache" / "venue_score_pools.json"


def tag(raw: str, name: str) -> float | None:
    match = re.search(rf"<{name}>\s*([^<]+?)\s*</{name}>", raw or "", re.I | re.S)
    if not match:
        return None
    try:
        return float(match.group(1).strip())
    except ValueError:
        return None


def metrics(diffs: list[float]) -> dict:
    return {
        "n": len(diffs),
        "mae": statistics.mean(abs(x) for x in diffs),
        "rmse": math.sqrt(statistics.mean(x * x for x in diffs)),
        "bias": statistics.mean(diffs),
        "median_abs": statistics.median(abs(x) for x in diffs),
        "max_abs": max(abs(x) for x in diffs),
    }


def pava_calibrator(points: list[tuple[float, bool]]):
    by_score: dict[float, list[float]] = {}
    for score, accept in points:
        item = by_score.setdefault(float(score), [0.0, 0.0])
        item[0] += 1.0 if accept else 0.0
        item[1] += 1.0

    blocks = []
    for score in sorted(by_score):
        pos, weight = by_score[score]
        blocks.append({"lo": score, "hi": score, "pos": pos, "weight": weight, "p": pos / weight})
        while len(blocks) >= 2 and blocks[-2]["p"] > blocks[-1]["p"]:
            b = blocks.pop()
            a = blocks.pop()
            merged = {
                "lo": a["lo"],
                "hi": b["hi"],
                "pos": a["pos"] + b["pos"],
                "weight": a["weight"] + b["weight"],
            }
            merged["p"] = merged["pos"] / merged["weight"]
            blocks.append(merged)

    xs = [block["hi"] for block in blocks]

    def predict(score: float) -> float:
        i = bisect.bisect_left(xs, float(score))
        if i >= len(blocks):
            i = len(blocks) - 1
        return blocks[i]["p"]

    return predict, blocks


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def round_nested(value):
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, dict):
        return {k: round_nested(v) for k, v in value.items()}
    if isinstance(value, list):
        return [round_nested(v) for v in value]
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze saved baseline results.")
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--pools", type=Path, default=DEFAULT_POOLS)
    args = parser.parse_args()

    records = load_jsonl(args.results)
    preds = [r for r in records if r.get("event") == "baseline_prediction"]
    errors = [r for r in records if r.get("event") == "baseline_error"]
    pools = json.loads(args.pools.read_text(encoding="utf-8"))

    calibrators = {}
    calibration_pools = {}
    for conf, pool in pools.items():
        points = [(paper["weighted_mean_overall"], paper["accept"]) for paper in pool["papers"]]
        calibrators[conf], blocks = pava_calibrator(points)
        calibration_pools[conf] = {
            "pool_n": len(points),
            "blocks": len(blocks),
            "first_blocks": [
                (round(b["lo"], 4), round(b["hi"], 4), round(b["p"], 3), int(b["weight"]))
                for b in blocks[:5]
            ],
            "last_blocks": [
                (round(b["lo"], 4), round(b["hi"], 4), round(b["p"], 3), int(b["weight"]))
                for b in blocks[-5:]
            ],
        }

    rows = []
    for record in preds:
        raw = record.get("raw_response", "")
        overall_score = tag(raw, "overall_score")
        paper_percentile = tag(raw, "paper_percentile")
        accept_conf = tag(raw, "confidence")
        prediction = record.get("prediction")
        pred_accept_prob = None
        if accept_conf is not None and prediction in ("ACCEPT", "REJECT"):
            c = max(0.0, min(100.0, accept_conf)) / 100.0
            pred_accept_prob = c if prediction == "ACCEPT" else 1.0 - c

        gt_score = float(record["weighted_mean_overall"])
        gt_percentile_0_100 = float(record["score_percentile_within_venue"]) * 100.0
        gt_percentile_1_10 = float(record["score_percentile_1_10"])
        gt_calibrated_prob = calibrators[record["conference"]](gt_score)
        gt_calibrated_1_10 = 1.0 + 9.0 * gt_calibrated_prob
        rows.append(
            {
                "record": record,
                "overall_score": overall_score,
                "paper_percentile": paper_percentile,
                "pred_accept_prob": pred_accept_prob,
                "gt_percentile_0_100": gt_percentile_0_100,
                "gt_percentile_1_10": gt_percentile_1_10,
                "gt_calibrated_prob": gt_calibrated_prob,
                "gt_calibrated_1_10": gt_calibrated_1_10,
            }
        )

    def valid(items, expr):
        return [expr(item) for item in items if expr(item) is not None]

    out = {
        "completed": len(preds),
        "errors": len(errors),
        "correct": sum(1 for r in preds if r.get("correct") is True),
        "accuracy": sum(1 for r in preds if r.get("correct") is True) / len(preds),
        "calibration_pools": calibration_pools,
        "overall": {
            "paper_percentile_vs_full_venue_percentile_0_100": metrics(
                valid(rows, lambda x: x["paper_percentile"] - x["gt_percentile_0_100"])
            ),
            "overall_score_vs_percentile_1_10": metrics(
                valid(rows, lambda x: x["overall_score"] - x["gt_percentile_1_10"])
            ),
            "accept_confidence_probability_vs_calibrated_accept_probability_percentage_points": metrics(
                valid(rows, lambda x: (x["pred_accept_prob"] * 100.0) - (x["gt_calibrated_prob"] * 100.0))
            ),
            "overall_score_vs_calibrated_accept_1_10": metrics(
                valid(rows, lambda x: x["overall_score"] - x["gt_calibrated_1_10"])
            ),
            "accept_confidence_probability_vs_actual_label_percentage_points": metrics(
                valid(
                    rows,
                    lambda x: (x["pred_accept_prob"] * 100.0)
                    - (100.0 if x["record"]["accept_reject"] == "accept" else 0.0),
                )
            ),
        },
        "by_conference": {},
    }

    for conf in sorted({row["record"]["conference"] for row in rows}):
        sub = [row for row in rows if row["record"]["conference"] == conf]
        out["by_conference"][conf] = {
            "n": len(sub),
            "accuracy": sum(1 for row in sub if row["record"].get("correct") is True) / len(sub),
            "paper_percentile_vs_full_venue_percentile_0_100": metrics(
                valid(sub, lambda x: x["paper_percentile"] - x["gt_percentile_0_100"])
            ),
            "overall_score_vs_percentile_1_10": metrics(
                valid(sub, lambda x: x["overall_score"] - x["gt_percentile_1_10"])
            ),
            "accept_confidence_probability_vs_calibrated_accept_probability_percentage_points": metrics(
                valid(sub, lambda x: (x["pred_accept_prob"] * 100.0) - (x["gt_calibrated_prob"] * 100.0))
            ),
            "overall_score_vs_calibrated_accept_1_10": metrics(
                valid(sub, lambda x: x["overall_score"] - x["gt_calibrated_1_10"])
            ),
        }

    print(json.dumps(round_nested(out), indent=2))

    print("\nWorst percentile target errors:")
    for row in sorted(rows, key=lambda x: abs(x["paper_percentile"] - x["gt_percentile_0_100"]), reverse=True)[:8]:
        record = row["record"]
        print(
            round(abs(row["paper_percentile"] - row["gt_percentile_0_100"]), 2),
            "pred_pct",
            row["paper_percentile"],
            "gt_pct",
            round(row["gt_percentile_0_100"], 2),
            record["conference"],
            record["accept_reject"],
            record["title"][:70],
        )

    print("\nWorst calibrated accept-probability errors:")
    for row in sorted(
        rows,
        key=lambda x: abs((x["pred_accept_prob"] * 100.0) - (x["gt_calibrated_prob"] * 100.0)),
        reverse=True,
    )[:8]:
        record = row["record"]
        print(
            round(abs(row["pred_accept_prob"] * 100.0 - row["gt_calibrated_prob"] * 100.0), 2),
            "pred_prob",
            round(row["pred_accept_prob"] * 100.0, 1),
            "gt_cal_prob",
            round(row["gt_calibrated_prob"] * 100.0, 1),
            record["prediction"],
            record["conference"],
            record["accept_reject"],
            record["title"][:70],
        )


if __name__ == "__main__":
    main()
