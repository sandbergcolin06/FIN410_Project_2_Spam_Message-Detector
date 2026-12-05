"""Diagnose the Linear SVM baseline defined in model_comparison.py.

Usage:
    python clean_data.py
    python linear_svm.py
    python linear_svm.py --data spam_clean.csv --output-dir results/linear_svm

This diagnostic is not a model-selection or tuning procedure.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

from model_comparison import (
    RANDOM_STATE, build_models, calculate_metrics, load_data, split_dataset,
)


def run_svm_analysis(csv_path: str | Path = "spam_clean.csv",
                     output_dir: str | Path = "results/linear_svm",
                     seed: int = RANDOM_STATE) -> dict:
    """Fit shared SVM baseline on development data and diagnose the holdout errors."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    data = load_data(csv_path)
    train, validation, test = split_dataset(data, seed)
    development = pd.concat([train, validation], ignore_index=True)

    svm = build_models(seed)["Linear SVM"]
    svm.fit(development["Text"], development["target"])
    predictions = svm.predict(test["Text"])
    metrics = calculate_metrics(svm, test["Text"], test["target"])

    errors = test.loc[:, ["Text", "Spam?", "target"]].copy()
    errors["predicted"] = predictions
    false_positives = errors.loc[(errors["target"] == 0) & (errors["predicted"] == 1)]
    false_negatives = errors.loc[(errors["target"] == 1) & (errors["predicted"] == 0)]
    # Message-level exports may contain sensitive information: keep them out of Git.
    false_positives.to_csv(output / "false_positives.csv", index=False)
    false_negatives.to_csv(output / "false_negatives.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        test["target"], predictions, labels=[0, 1],
        display_labels=["Ham", "Spam"], ax=ax, colorbar=False,
    )
    ax.set_title("Linear SVM: final holdout confusion matrix")
    fig.tight_layout()
    fig.savefig(output / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    report = {
        "model": "Linear SVM", "dataset": str(csv_path), "seed": seed,
        "unique_messages": len(data),
        "split_sizes": {"train": len(train), "validation": len(validation), "test": len(test)},
        "metrics": metrics,
        "notes": [
            "Uses the same input, split, and model configuration as model_comparison.py.",
            "Fitted on train + validation and assessed on the same final holdout.",
            "Do not use holdout results to select or tune a model.",
            "The false-positive and false-negative CSVs contain actual message text; do not commit them.",
        ],
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("=== LINEAR SVM: HOLDOUT DIAGNOSTIC ===")
    print(classification_report(test["target"], predictions, labels=[0, 1],
                                target_names=["Ham", "Spam"], digits=4, zero_division=0))
    print(f"Average precision: {metrics['average_precision']:.4f}")
    print(f"False positives: {len(false_positives)} | False negatives: {len(false_negatives)}")
    print(f"Saved reports to: {output.resolve()}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="spam_clean.csv")
    parser.add_argument("--output-dir", default="results/linear_svm")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    args = parser.parse_args()
    run_svm_analysis(args.data, args.output_dir, args.seed)


if __name__ == "__main__":
    main()
