"""Build a DOCX report for the baseline paper-review experiment."""

from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt

import analyze_baseline_results as analysis


REPO_ROOT = Path(__file__).resolve().parents[1]
EVALS_DIR = Path(__file__).resolve().parent
RESULTS_PATH = EVALS_DIR / "baseline_results.jsonl"
PAPERS_CSV = EVALS_DIR / "data" / "papers.csv"
POOLS_PATH = EVALS_DIR / "cache" / "venue_score_pools.json"
OUT_DIR = EVALS_DIR / "reports"
OUT_PATH = OUT_DIR / "baseline_experiment_report.docx"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def load_papers(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def money(value: float) -> str:
    return f"${value:,.2f}"


def fmt(value, digits: int = 4) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def add_table(document: Document, headers: list[str], rows: list[list[object]]) -> None:
    table = document.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    for i, header in enumerate(headers):
        hdr[i].text = header
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = fmt(value)
    document.add_paragraph()


def add_metric_table(document: Document, metrics: dict[str, dict]) -> None:
    labels = {
        "paper_percentile_vs_full_venue_percentile_0_100": "Model percentile vs full-venue percentile",
        "overall_score_vs_percentile_1_10": "Model score vs percentile mapped to 1-10",
        "accept_confidence_probability_vs_calibrated_accept_probability_percentage_points": (
            "Model accept probability vs calibrated accept probability"
        ),
        "overall_score_vs_calibrated_accept_1_10": "Model score vs calibrated accept probability mapped to 1-10",
        "accept_confidence_probability_vs_actual_label_percentage_points": (
            "Model accept probability vs final binary label"
        ),
    }
    rows = []
    for key, label in labels.items():
        if key not in metrics:
            continue
        item = metrics[key]
        rows.append(
            [
                label,
                item["n"],
                round(item["mae"], 4),
                round(item["rmse"], 4),
                round(item["bias"], 4),
                round(item["median_abs"], 4),
                round(item["max_abs"], 4),
            ]
        )
    add_table(document, ["Metric", "n", "MAE", "RMSE", "Bias", "Median abs.", "Max abs."], rows)


def compute_analysis(records: list[dict], pools: dict) -> dict:
    preds = [r for r in records if r.get("event") == "baseline_prediction"]
    errors = [r for r in records if r.get("event") == "baseline_error"]

    calibrators = {}
    calibration_pools = {}
    for conf, pool in pools.items():
        points = [(paper["weighted_mean_overall"], paper["accept"]) for paper in pool["papers"]]
        calibrators[conf], blocks = analysis.pava_calibrator(points)
        calibration_pools[conf] = {"pool_n": len(points), "blocks": len(blocks)}

    rows = []
    for record in preds:
        raw = record.get("raw_response", "")
        overall_score = analysis.tag(raw, "overall_score")
        paper_percentile = analysis.tag(raw, "paper_percentile")
        accept_conf = analysis.tag(raw, "confidence")
        pred_accept_prob = None
        if accept_conf is not None and record.get("prediction") in ("ACCEPT", "REJECT"):
            c = max(0.0, min(100.0, accept_conf)) / 100.0
            pred_accept_prob = c if record["prediction"] == "ACCEPT" else 1.0 - c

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
        values = []
        for item in items:
            value = expr(item)
            if value is not None:
                values.append(value)
        return values

    output = {
        "completed": len(preds),
        "errors": len(errors),
        "correct": sum(1 for r in preds if r.get("correct") is True),
        "accuracy": sum(1 for r in preds if r.get("correct") is True) / len(preds),
        "calibration_pools": calibration_pools,
        "overall": {
            "paper_percentile_vs_full_venue_percentile_0_100": analysis.metrics(
                valid(rows, lambda x: x["paper_percentile"] - x["gt_percentile_0_100"])
            ),
            "overall_score_vs_percentile_1_10": analysis.metrics(
                valid(rows, lambda x: x["overall_score"] - x["gt_percentile_1_10"])
            ),
            "accept_confidence_probability_vs_calibrated_accept_probability_percentage_points": analysis.metrics(
                valid(rows, lambda x: (x["pred_accept_prob"] * 100.0) - (x["gt_calibrated_prob"] * 100.0))
            ),
            "overall_score_vs_calibrated_accept_1_10": analysis.metrics(
                valid(rows, lambda x: x["overall_score"] - x["gt_calibrated_1_10"])
            ),
            "accept_confidence_probability_vs_actual_label_percentage_points": analysis.metrics(
                valid(
                    rows,
                    lambda x: (x["pred_accept_prob"] * 100.0)
                    - (100.0 if x["record"]["accept_reject"] == "accept" else 0.0),
                )
            ),
        },
        "by_conference": {},
        "rows": rows,
        "errors_list": errors,
    }

    for conf in sorted({row["record"]["conference"] for row in rows}):
        sub = [row for row in rows if row["record"]["conference"] == conf]
        output["by_conference"][conf] = {
            "n": len(sub),
            "correct": sum(1 for row in sub if row["record"].get("correct") is True),
            "accuracy": sum(1 for row in sub if row["record"].get("correct") is True) / len(sub),
            "paper_percentile_vs_full_venue_percentile_0_100": analysis.metrics(
                valid(sub, lambda x: x["paper_percentile"] - x["gt_percentile_0_100"])
            ),
            "overall_score_vs_percentile_1_10": analysis.metrics(
                valid(sub, lambda x: x["overall_score"] - x["gt_percentile_1_10"])
            ),
            "accept_confidence_probability_vs_calibrated_accept_probability_percentage_points": analysis.metrics(
                valid(sub, lambda x: (x["pred_accept_prob"] * 100.0) - (x["gt_calibrated_prob"] * 100.0))
            ),
            "overall_score_vs_calibrated_accept_1_10": analysis.metrics(
                valid(sub, lambda x: x["overall_score"] - x["gt_calibrated_1_10"])
            ),
        }

    return output


def add_picture_if_exists(document: Document, path: Path, caption: str, width: float = 6.6) -> None:
    if not path.exists():
        return
    document.add_picture(str(path), width=Inches(width))
    paragraph = document.add_paragraph(caption)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in paragraph.runs:
        run.italic = True


def add_plot_section(document: Document) -> None:
    document.add_heading("Figures", level=1)
    document.add_paragraph(
        "The percentile figures compare actual full-venue percentile distributions against the model's "
        "reported paper_percentile field. The confidence figures compare calibrated ground-truth accept "
        "probability against the model accept probability derived from the confidence field. In all diagnostic "
        "figures, the left panel is ground truth and the right panel is model output."
    )

    sample_plots = [
        (EVALS_DIR / "baseline_sample_distribution.png", "Baseline sample by percentile-normalized score and acceptance."),
        (EVALS_DIR / "baseline_sample_iclr_raw_distribution.png", "ICLR sample by raw ICLR overall score and acceptance."),
        (
            EVALS_DIR / "baseline_sample_neurips_raw_distribution.png",
            "NeurIPS sample by raw NeurIPS overall score and acceptance.",
        ),
    ]
    for path, caption in sample_plots:
        add_picture_if_exists(document, path, caption)

    for bucket_width in (10, 5):
        document.add_heading(f"Bucket width {bucket_width}", level=2)
        for metric in ("percentile", "confidence"):
            for subset in ("combined", "iclr2025", "neurips2025"):
                path = EVALS_DIR / "diagnostic_plots" / f"baseline_{metric}_{subset}_buckets{bucket_width}.png"
                caption = f"{metric.title()} distribution for {subset}, bucket width {bucket_width}."
                add_picture_if_exists(document, path, caption)


def build_report() -> Path:
    records = load_jsonl(RESULTS_PATH)
    papers = load_papers(PAPERS_CSV)
    pools = json.loads(POOLS_PATH.read_text(encoding="utf-8"))
    result = compute_analysis(records, pools)

    predictions = [r for r in records if r.get("event") == "baseline_prediction"]
    errors = [r for r in records if r.get("event") == "baseline_error"]
    paper_by_id = {paper["paper_id"]: paper for paper in papers}

    def field(record: dict, name: str, default: str = "") -> str:
        if name in record and record[name] not in (None, ""):
            return record[name]
        paper = paper_by_id.get(record.get("paper_id", ""))
        if paper and paper.get(name):
            return paper[name]
        return default

    selected = predictions + errors
    selected_by_conf = Counter(field(r, "conference") for r in selected)
    selected_by_label = Counter(field(r, "accept_reject") for r in selected)
    completed_by_conf = Counter(field(r, "conference") for r in predictions)
    completed_by_label = Counter(field(r, "accept_reject") for r in predictions)
    all_by_conf = Counter(p["conference"] for p in papers)
    all_by_label = Counter(p["accept_reject"] for p in papers)

    input_tokens = sum(int(r.get("input_tokens") or 0) for r in predictions)
    output_tokens = sum(int(r.get("output_tokens") or 0) for r in predictions)
    total_tokens = input_tokens + output_tokens
    standard_cost = (input_tokens / 1_000_000 * 5.0) + (output_tokens / 1_000_000 * 25.0)
    bedrock_plus_10 = standard_cost * 1.10

    document = Document()
    section = document.sections[0]
    section.top_margin = Inches(0.7)
    section.bottom_margin = Inches(0.7)
    section.left_margin = Inches(0.7)
    section.right_margin = Inches(0.7)

    styles = document.styles
    styles["Normal"].font.name = "Aptos"
    styles["Normal"].font.size = Pt(10)

    title = document.add_heading("Baseline LLM Paper Evaluation Experiment Report", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle = document.add_paragraph(f"Generated {datetime.now(UTC).date().isoformat()}")
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER

    document.add_heading("Executive Summary", level=1)
    document.add_paragraph(
        "This report summarizes the baseline experiment that evaluates whether an LLM can predict paper "
        "acceptance and paper quality from anonymized conference submissions. The experiment used a random "
        "sample of 50 papers from the local ICLR 2025 and NeurIPS 2025 datasets. The baseline completed 48 "
        "model calls; 2 ICLR papers failed because the PDF payload was too long for the Bedrock model endpoint."
    )
    document.add_paragraph(
        f"The completed baseline achieved {result['correct']}/{result['completed']} correct accept/reject "
        f"predictions, or {result['accuracy']:.2%} accuracy. The model used {input_tokens:,} input tokens and "
        f"{output_tokens:,} output tokens across completed calls."
    )

    document.add_heading("Dataset Structure", level=1)
    document.add_paragraph(
        "The repository contains data_pipeline for anonymization, evals for experiments and analysis, and two "
        "conference datasets: iclr-2025-dataset and neurips-2025-dataset-v2. Each dataset contains original "
        "papers, anonymized papers, raw OpenReview review data, quantized reviewer scores, ground-truth labels, "
        "and distribution figures."
    )
    document.add_paragraph(
        "Ground-truth paper score is the confidence-weighted reviewer score average: sum(confidence_i * "
        "rating_i) divided by sum(confidence_i). The ground-truth accept/reject label is taken from the final "
        "conference decision metadata."
    )
    add_table(
        document,
        ["Dataset split", "Total", "Accept", "Reject", "ICLR", "NeurIPS"],
        [
            [
                "All available papers",
                len(papers),
                all_by_label["accept"],
                all_by_label["reject"],
                all_by_conf["iclr2025"],
                all_by_conf["neurips2025"],
            ],
            [
                "Selected sample",
                len(selected),
                selected_by_label["accept"],
                selected_by_label["reject"],
                selected_by_conf["iclr2025"],
                selected_by_conf["neurips2025"],
            ],
            [
                "Completed model calls",
                len(predictions),
                completed_by_label["accept"],
                completed_by_label["reject"],
                completed_by_conf["iclr2025"],
                completed_by_conf["neurips2025"],
            ],
        ],
    )

    document.add_heading("Normalization and Calibration", level=1)
    document.add_paragraph(
        "ICLR and NeurIPS use different scoring scales and different score cultures, so raw reviewer averages "
        "are not directly comparable. The analysis therefore uses two cross-conference targets."
    )
    document.add_paragraph(
        "First, each paper has a full-venue percentile computed against all fetched OpenReview 2025 submissions "
        "for the same venue. ICLR used 8,726 scored submissions and NeurIPS used 5,540 scored submissions. This "
        "target is reported on a 0-100 scale and also mapped to 1-10 as 1 + 9 * percentile."
    )
    document.add_paragraph(
        "Second, each paper has an acceptance-calibrated target. A monotonic PAVA calibrator maps weighted mean "
        "review score to empirical probability of acceptance within the same venue. This gives a probability "
        "target on 0-100 and a 1-10 version as 1 + 9 * P(accept)."
    )
    add_table(
        document,
        ["Venue", "Calibration pool n", "PAVA blocks"],
        [
            ["ICLR 2025", result["calibration_pools"]["iclr2025"]["pool_n"], result["calibration_pools"]["iclr2025"]["blocks"]],
            [
                "NeurIPS 2025",
                result["calibration_pools"]["neurips2025"]["pool_n"],
                result["calibration_pools"]["neurips2025"]["blocks"],
            ],
        ],
    )

    document.add_heading("Experiment Setup", level=1)
    document.add_paragraph(
        "The baseline was run with evals/run_baseline.py. It samples 50 papers using seed 42, sends the "
        "anonymized PDFs to the Bedrock model configured by the ANTHROPIC_MODEL value in .env, and writes one "
        "JSONL record per completed prediction or per error to evals/baseline_results.jsonl. The recorded "
        "fields include paper metadata, model raw response, parsed accept/reject decision, parsed score, parsed "
        "percentile, confidence, correctness, and input/output token counts."
    )
    add_table(
        document,
        ["Setting", "Value"],
        [
            ["Sample size", 50],
            ["Random seed", 42],
            ["Workers used in final run", 2],
            ["Completed predictions", result["completed"]],
            ["Errored predictions", result["errors"]],
            ["Model transport", "AWS Bedrock InvokeModel"],
            ["Input artifact", "Anonymized PDF"],
            ["Output artifact", "evals/baseline_results.jsonl"],
        ],
    )

    document.add_heading("Classification Results", level=1)
    add_table(
        document,
        ["Scope", "Completed", "Correct", "Accuracy"],
        [
            ["Combined", result["completed"], result["correct"], f"{result['accuracy']:.2%}"],
            [
                "ICLR 2025",
                result["by_conference"]["iclr2025"]["n"],
                result["by_conference"]["iclr2025"]["correct"],
                f"{result['by_conference']['iclr2025']['accuracy']:.2%}",
            ],
            [
                "NeurIPS 2025",
                result["by_conference"]["neurips2025"]["n"],
                result["by_conference"]["neurips2025"]["correct"],
                f"{result['by_conference']['neurips2025']['accuracy']:.2%}",
            ],
        ],
    )

    document.add_heading("Score, Percentile, and Confidence Error", level=1)
    document.add_paragraph(
        "Bias is computed as model prediction minus target. Negative bias means the model predicted a lower "
        "percentile, score, or acceptance probability than the target; in this experiment that usually means "
        "the model is stricter than the ground truth."
    )
    document.add_heading("Combined", level=2)
    add_metric_table(document, result["overall"])
    document.add_heading("ICLR 2025", level=2)
    add_metric_table(document, result["by_conference"]["iclr2025"])
    document.add_heading("NeurIPS 2025", level=2)
    add_metric_table(document, result["by_conference"]["neurips2025"])

    document.add_heading("Bias Summary", level=1)
    add_table(
        document,
        ["Metric", "Combined bias", "ICLR bias", "NeurIPS bias", "Interpretation"],
        [
            [
                "Paper percentile",
                round(result["overall"]["paper_percentile_vs_full_venue_percentile_0_100"]["bias"], 4),
                round(result["by_conference"]["iclr2025"]["paper_percentile_vs_full_venue_percentile_0_100"]["bias"], 4),
                round(result["by_conference"]["neurips2025"]["paper_percentile_vs_full_venue_percentile_0_100"]["bias"], 4),
                "Stricter overall and on ICLR; slightly more generous on NeurIPS.",
            ],
            [
                "Accept probability from confidence",
                round(
                    result["overall"][
                        "accept_confidence_probability_vs_calibrated_accept_probability_percentage_points"
                    ]["bias"],
                    4,
                ),
                round(
                    result["by_conference"]["iclr2025"][
                        "accept_confidence_probability_vs_calibrated_accept_probability_percentage_points"
                    ]["bias"],
                    4,
                ),
                round(
                    result["by_conference"]["neurips2025"][
                        "accept_confidence_probability_vs_calibrated_accept_probability_percentage_points"
                    ]["bias"],
                    4,
                ),
                "Stricter on both conferences.",
            ],
        ],
    )

    document.add_heading("Token Usage and Cost Estimate", level=1)
    document.add_paragraph(
        "Cost is estimated from Anthropic Claude Opus 4.6 public pricing of $5 per million input tokens and "
        "$25 per million output tokens. The Bedrock-plus-10 percent estimate is included as a rough regional "
        "or platform premium sensitivity, not as a confirmed bill."
    )
    add_table(
        document,
        ["Input tokens", "Output tokens", "Total tokens", "Standard estimate", "Estimate +10%"],
        [[f"{input_tokens:,}", f"{output_tokens:,}", f"{total_tokens:,}", money(standard_cost), money(bedrock_plus_10)]],
    )

    if errors:
        document.add_heading("Errored Papers", level=1)
        rows = []
        for record in errors:
            rows.append(
                [
                    record.get("conference"),
                    field(record, "accept_reject", "unknown"),
                    record.get("title"),
                    record.get("error_type"),
                    str(record.get("error", ""))[:180],
                ]
            )
        add_table(document, ["Conference", "GT label", "Title", "Error type", "Error"], rows)

    document.add_heading("Highest Error Cases", level=1)
    pct_rows = sorted(
        result["rows"],
        key=lambda x: abs(x["paper_percentile"] - x["gt_percentile_0_100"]),
        reverse=True,
    )[:8]
    add_table(
        document,
        ["Abs error", "Model pct.", "GT pct.", "Conference", "GT label", "Title"],
        [
            [
                round(abs(row["paper_percentile"] - row["gt_percentile_0_100"]), 2),
                round(row["paper_percentile"], 2),
                round(row["gt_percentile_0_100"], 2),
                row["record"]["conference"],
                row["record"]["accept_reject"],
                row["record"]["title"][:90],
            ]
            for row in pct_rows
        ],
    )

    conf_rows = sorted(
        result["rows"],
        key=lambda x: abs((x["pred_accept_prob"] * 100.0) - (x["gt_calibrated_prob"] * 100.0)),
        reverse=True,
    )[:8]
    add_table(
        document,
        ["Abs error", "Model accept prob.", "GT accept prob.", "Prediction", "Conference", "GT label", "Title"],
        [
            [
                round(abs((row["pred_accept_prob"] * 100.0) - (row["gt_calibrated_prob"] * 100.0)), 2),
                round(row["pred_accept_prob"] * 100.0, 1),
                round(row["gt_calibrated_prob"] * 100.0, 1),
                row["record"]["prediction"],
                row["record"]["conference"],
                row["record"]["accept_reject"],
                row["record"]["title"][:80],
            ]
            for row in conf_rows
        ],
    )

    add_plot_section(document)

    document.add_heading("Files Produced", level=1)
    add_table(
        document,
        ["File", "Purpose"],
        [
            ["evals/data/papers.csv", "Unified metadata and normalization table for all local papers."],
            ["evals/baseline_results.jsonl", "Per-paper baseline outputs, errors, and token counts."],
            ["evals/analyze_baseline_results.py", "Analysis script for accuracy, score errors, and bias."],
            ["evals/plot_baseline_diagnostics.py", "Graph generation script for percentile and confidence distributions."],
            ["evals/diagnostic_plots/*.png", "Bucketed diagnostic plots embedded in this report."],
            ["evals/reports/baseline_experiment_report.docx", "This report."],
        ],
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    document.save(OUT_PATH)
    return OUT_PATH


def main() -> None:
    print(build_report())


if __name__ == "__main__":
    main()
