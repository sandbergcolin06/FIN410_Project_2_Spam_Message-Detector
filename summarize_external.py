"""Aggregate real external benchmark metrics into a machine-readable CSV and Markdown report.

Usage:
    python summarize_external.py
    python summarize_external.py --results-dir results/external
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import pandas as pd

def summarize(results_dir: str | Path = "results/external") -> pd.DataFrame:
    """Read all dataset summary.json and metrics.csv files without changing measurements."""
    root = Path(results_dir)
    rows = []
    for path in sorted(root.glob("*/summary.json")):
        file = path.parent / "metrics.csv"
        if not file.exists():
            raise FileNotFoundError(f"Missing metrics.csv for {path}")
        summary = json.loads(path.read_text(encoding="utf-8"))
        df = pd.read_csv(file)
        needed = {"model", "precision", "recall", "f1", "average_precision", "fp", "fn"}
        if not needed.issubset(df.columns):
            raise ValueError(f"Missing columns in {file}: {sorted(needed - set(df.columns))}")
        counts = summary["class_counts_after_filter"]
        overlap = summary["overlap_audit"]
        for _, r in df.iterrows():
            rows.append({
                "dataset": summary["dataset_name"], "model": r["model"],
                "ham_evaluated": int(counts["ham"]),
                "spam_evaluated": int(counts["spam_or_smishing"]),
                "overlap_removed": int(overlap["total_overlapping_rows_removed"]),
                "precision": float(r["precision"]), "recall": float(r["recall"]),
                "f1": float(r["f1"]), "average_precision": float(r["average_precision"]),
                "false_positives": int(r["fp"]), "false_negatives": int(r["fn"]),
            })
    if not rows:
        raise ValueError(f"No benchmark summary.json files under {root}")
    result = pd.DataFrame(rows).sort_values(["dataset", "model"]).reset_index(drop=True)
    result.to_csv(root / "COMPARISON.csv", index=False)
    lines = [
        "# SpamShield — External dataset comparison", "",
        "Measured metrics from original external benchmark reports; no external data was used for training or model selection.", "",
        "| Dataset | Model | Precision | Recall | F1 | Avg precision | FP | FN |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    ]
    for _, row in result.iterrows():
        lines.append(
            f"| {row['dataset']} | {row['model']} | {row['precision']:.4f} | "
            f"{row['recall']:.4f} | {row['f1']:.4f} | {row['average_precision']:.4f} | "
            f"{row['false_positives']} | {row['false_negatives']} |"
        )
    lines += ["", "Sources may share semantically similar or provenance-overlapping messages. Portuguese benchmark excluded 8 contradictory-label rows. See dataset-specific audits."]
    (root / "COMPARISON.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Summarized {len(result)} model/dataset results in {root}")
    return result

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="results/external")
    args = parser.parse_args()
    summarize(args.results_dir)

if __name__ == "__main__":
    main()
