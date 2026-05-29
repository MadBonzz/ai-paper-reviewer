"""Build the Hugging Face dataset export for anonymized papers and reviews."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "hf_dataset_export"

DATASETS = {
    "iclr2025": REPO_ROOT / "iclr-2025-dataset",
    "neurips2025": REPO_ROOT / "neurips-2025-dataset-v2",
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def merge_metadata(
    *,
    conference: str,
    slug: str,
    paper_meta: dict,
    review_raw: dict,
) -> dict:
    merged = {
        "paper_id": paper_meta.get("paper_id") or review_raw.get("paper_id"),
        "conference": conference,
        "slug": slug,
        "title": paper_meta.get("title") or review_raw.get("title"),
        "venue": paper_meta.get("venue") or review_raw.get("venue"),
        "decision": paper_meta.get("decision") or review_raw.get("decision"),
        "accept": paper_meta.get("accept"),
        "openreview_url": paper_meta.get("openreview_url") or review_raw.get("openreview_url"),
    }

    for key, value in paper_meta.items():
        if key in merged:
            if merged[key] in (None, ""):
                merged[key] = value
            continue
        merged[key] = value

    for key, value in review_raw.items():
        if key in merged:
            if merged[key] in (None, ""):
                merged[key] = value
            continue
        merged[key] = value

    return {key: value for key, value in merged.items() if value is not None}


def build_export(out_dir: Path) -> list[dict]:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    manifest_rows = []
    missing = []
    for conference, dataset_dir in DATASETS.items():
        raw_dir = dataset_dir / "open-reviews-raw"
        papers_dir = dataset_dir / "papers"
        anon_dir = dataset_dir / "papers-anonymized"

        for raw_path in sorted(raw_dir.glob("*.json")):
            slug = raw_path.stem
            paper_meta_path = papers_dir / f"{slug}.meta.json"
            anon_pdf_path = anon_dir / f"{slug}_anon.pdf"
            if not paper_meta_path.exists() or not anon_pdf_path.exists():
                missing.append(
                    {
                        "conference": conference,
                        "slug": slug,
                        "paper_meta_exists": paper_meta_path.exists(),
                        "anon_pdf_exists": anon_pdf_path.exists(),
                    }
                )
                continue

            paper_id = read_json(paper_meta_path).get("paper_id") or slug
            paper_dir = out_dir / "data" / conference / str(paper_id)
            paper_dir.mkdir(parents=True, exist_ok=True)
            out_pdf = paper_dir / "paper_anonymized.pdf"
            out_json = paper_dir / "metadata.json"
            shutil.copy2(anon_pdf_path, out_pdf)

            merged = merge_metadata(
                conference=conference,
                slug=slug,
                paper_meta=read_json(paper_meta_path),
                review_raw=read_json(raw_path),
            )
            write_json(out_json, merged)

            manifest_rows.append(
                {
                    "paper_id": merged.get("paper_id"),
                    "conference": conference,
                    "slug": slug,
                    "title": merged.get("title"),
                    "decision": merged.get("decision"),
                    "accept": merged.get("accept"),
                    "openreview_url": merged.get("openreview_url"),
                }
            )

    manifest_path = out_dir / "metadata.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for row in manifest_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    if missing:
        write_json(out_dir / "missing_files.json", {"missing": missing})

    readme = out_dir / "README.md"
    readme.write_text(
        "\n".join(
            [
                "---",
                'pretty_name: "Meta-Reviewer Papers"',
                "language:",
                "- en",
                "tags:",
                "- papers",
                "- peer-review",
                "- openreview",
                "- pdf",
                "- llm-evaluation",
                "---",
                "",
                "# Meta-Reviewer Papers",
                "",
                "This dataset contains anonymized ICLR 2025 and NeurIPS 2025 paper PDFs with merged OpenReview metadata and raw reviews.",
                "",
                "Each paper has:",
                "",
                "- `paper_anonymized.pdf`: the anonymized PDF used for model evaluation.",
                "- `metadata.json`: merged paper metadata plus raw OpenReview reviews. Duplicate top-level fields from the source paper metadata and raw review JSON are kept only once.",
                "",
                "`metadata.jsonl` is a lightweight manifest with one row per paper. Paper files are organized as `data/<conference>/<paper_id>/paper_anonymized.pdf` and `data/<conference>/<paper_id>/metadata.json`.",
                "",
                "The original source data was collected from OpenReview. Use this dataset for research on paper evaluation, peer-review prediction, and model-based meta-reviewing. Users should verify the applicable OpenReview and conference terms before redistributing derived copies.",
                "",
                "## Structure",
                "",
                "```text",
                "metadata.jsonl",
                "data/",
                "  iclr2025/",
                "    <paper_id>/",
                "      paper_anonymized.pdf",
                "      metadata.json",
                "  neurips2025/",
                "    <paper_id>/",
                "      paper_anonymized.pdf",
                "      metadata.json",
                "```",
                "",
            ]
        ),
        encoding="utf-8",
    )

    return manifest_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Hugging Face dataset export.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    rows = build_export(args.out)
    by_conf = {}
    for row in rows:
        by_conf[row["conference"]] = by_conf.get(row["conference"], 0) + 1
    print(f"exported {len(rows)} papers to {args.out}")
    print(json.dumps(by_conf, indent=2))


if __name__ == "__main__":
    main()
