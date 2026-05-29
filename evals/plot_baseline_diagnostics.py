"""Plot baseline GT vs model percentile and confidence distributions."""

from __future__ import annotations

import argparse
import bisect
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt


EVALS_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS = EVALS_DIR / "baseline_results.jsonl"
DEFAULT_POOLS = EVALS_DIR / "cache" / "venue_score_pools.json"
DEFAULT_OUT_DIR = EVALS_DIR / "diagnostic_plots"


GT_SERIES = [
    ("gt_accept", "#2ca02c", "GT accept"),
    ("gt_reject", "#d62728", "GT reject"),
]

MODEL_SERIES = [
    ("model_accept", "#1f77b4", "Model accept"),
    ("model_reject", "#ff7f0e", "Model reject"),
]


def tag(raw: str, name: str) -> float | None:
    match = re.search(rf"<{name}>\s*([^<]+?)\s*</{name}>", raw or "", re.I | re.S)
    if not match:
        return None
    try:
        return float(match.group(1).strip())
    except ValueError:
        return None


def pava_calibrator(points: list[tuple[float, bool]]):
    by_score: dict[float, list[float]] = {}
    for score, accept in points:
        item = by_score.setdefault(float(score), [0.0, 0.0])
        item[0] += 1.0 if accept else 0.0
        item[1] += 1.0

    blocks = []
    for score in sorted(by_score):
        pos, weight = by_score[score]
        blocks.append({"hi": score, "pos": pos, "weight": weight, "p": pos / weight})
        while len(blocks) >= 2 and blocks[-2]["p"] > blocks[-1]["p"]:
            b = blocks.pop()
            a = blocks.pop()
            merged = {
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

    return predict


def load_rows(results_path: Path, pools_path: Path) -> list[dict]:
    records = [json.loads(line) for line in results_path.open(encoding="utf-8") if line.strip()]
    preds = [record for record in records if record.get("event") == "baseline_prediction"]
    pools = json.loads(pools_path.read_text(encoding="utf-8"))
    calibrators = {
        conf: pava_calibrator([(paper["weighted_mean_overall"], paper["accept"]) for paper in pool["papers"]])
        for conf, pool in pools.items()
    }

    rows = []
    for record in preds:
        confidence = tag(record.get("raw_response", ""), "confidence")
        paper_percentile = tag(record.get("raw_response", ""), "paper_percentile")
        if confidence is None or paper_percentile is None:
            continue

        model_accept_prob = confidence if record["prediction"] == "ACCEPT" else 100.0 - confidence
        gt_accept_prob = calibrators[record["conference"]](float(record["weighted_mean_overall"])) * 100.0
        rows.append(
            {
                "conference": record["conference"],
                "gt_accept": record["accept_reject"] == "accept",
                "model_accept": record["prediction"] == "ACCEPT",
                "gt_percentile": float(record["score_percentile_within_venue"]) * 100.0,
                "model_percentile": paper_percentile,
                "gt_confidence": gt_accept_prob,
                "model_confidence": model_accept_prob,
            }
        )
    return rows


def bucket_counts(values: list[float], bucket_width: int) -> list[int]:
    n_bins = 100 // bucket_width
    counts = [0] * n_bins
    for value in values:
        clipped = min(max(value, 0.0), 100.0)
        index = min(int(clipped // bucket_width), n_bins - 1)
        counts[index] += 1
    return counts


def plot_metric(rows: list[dict], metric: str, subset: str, bucket_width: int, out_path: Path) -> None:
    if metric == "percentile":
        gt_key = "gt_percentile"
        model_key = "model_percentile"
        xlabel = "Percentile bucket"
        title_metric = "Venue percentile"
        gt_title = "Ground truth venue percentile"
        model_title = "Model predicted percentile"
    elif metric == "confidence":
        gt_key = "gt_confidence"
        model_key = "model_confidence"
        xlabel = "Accept probability/confidence bucket"
        title_metric = "Accept confidence"
        gt_title = "Ground truth calibrated accept probability"
        model_title = "Model accept probability from confidence"
    else:
        raise ValueError(metric)

    gt_values = {
        "gt_accept": [row[gt_key] for row in rows if row["gt_accept"]],
        "gt_reject": [row[gt_key] for row in rows if not row["gt_accept"]],
    }
    model_values = {
        "model_accept": [row[model_key] for row in rows if row["model_accept"]],
        "model_reject": [row[model_key] for row in rows if not row["model_accept"]],
    }
    gt_counts = {name: bucket_counts(vals, bucket_width) for name, vals in gt_values.items()}
    model_counts = {name: bucket_counts(vals, bucket_width) for name, vals in model_values.items()}
    n_bins = 100 // bucket_width
    centers = [bucket_width * i + bucket_width / 2 for i in range(n_bins)]
    labels = [f"{bucket_width*i}-{bucket_width*(i+1)}" for i in range(n_bins)]
    bar_width = bucket_width * 0.32
    offsets = [-0.5 * bar_width, 0.5 * bar_width]

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    panels = [
        (axes[0], gt_counts, GT_SERIES, gt_title),
        (axes[1], model_counts, MODEL_SERIES, model_title),
    ]
    for ax, counts, series, panel_title in panels:
        for series_index, (name, color, label) in enumerate(series):
            ax.bar(
                [center + offsets[series_index] for center in centers],
                counts[name],
                width=bar_width,
                color=color,
                alpha=0.82,
                label=label,
                edgecolor="black",
                linewidth=0.35,
            )

        ax.set_xlabel(xlabel)
        ax.set_title(panel_title)
        ax.set_xticks(centers)
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_xlim(0, 100)
        ax.legend(loc="upper left")
        ax.grid(axis="y", alpha=0.3)

    axes[0].set_ylabel("count")
    fig.suptitle(f"{title_metric} distribution - {subset} - buckets={bucket_width} - n={len(rows)}")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot baseline percentile/confidence diagnostics.")
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--pools", type=Path, default=DEFAULT_POOLS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--bucket-widths", type=int, nargs="+", default=[10, 5])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_rows(args.results, args.pools)
    subsets = {
        "combined": rows,
        "iclr2025": [row for row in rows if row["conference"] == "iclr2025"],
        "neurips2025": [row for row in rows if row["conference"] == "neurips2025"],
    }

    outputs = []
    for bucket_width in args.bucket_widths:
        for metric in ("percentile", "confidence"):
            for subset_name, subset_rows in subsets.items():
                out_path = args.out_dir / f"baseline_{metric}_{subset_name}_buckets{bucket_width}.png"
                plot_metric(subset_rows, metric, subset_name, bucket_width, out_path)
                outputs.append(out_path)

    print(f"generated {len(outputs)} plots")
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()
