"""Checks that external summaries combine without fabricating statistics."""
import json
import pandas as pd
from summarize_external import summarize

def test_aggregates_verified_metrics(tmp_path):
    directory = tmp_path / "sample"
    directory.mkdir()
    (directory / "summary.json").write_text(json.dumps({
        "dataset_name": "example",
        "class_counts_after_filter": {"ham": 2, "spam_or_smishing": 3},
        "overlap_audit": {"total_overlapping_rows_removed": 1}
    }))
    pd.DataFrame([{
        "model": "Hybrid Logistic Regression", "precision": 0.75,
        "recall": 0.8, "f1": 0.774, "average_precision": 0.9, "fp": 1, "fn": 1
    }]).to_csv(directory / "metrics.csv", index=False)
    table = summarize(tmp_path)
    assert table.iloc[0]["precision"] == 0.75
    assert "0.7500" in (tmp_path / "COMPARISON.md").read_text()
    assert (tmp_path / "COMPARISON.csv").is_file()
