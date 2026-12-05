"""Inspect the Hybrid Logistic Regression model from model_comparison.py.

Reuses exactly the same data loader, split and model configuration used by
model_comparison.py. This script is diagnostic only; it does not select a
winner, tune hyperparameters, or overwrite the selected model used by the API.

Run from the repository root after creating spam_clean.csv:
    python hybrid_log_regression.py
    python hybrid_log_regression.py --data spam_clean.csv --output-dir results/hybrid
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, recall_score

from model_comparison import (
    RANDOM_STATE,
    build_models,
    calculate_metrics,
    load_data,
    split_dataset,
)

MODEL_NAME = "Hybrid Logistic Regression"
_LEET = str.maketrans("aeiostAEIOST", "431057431057")
_LONG_WORD = re.compile(r"\b[A-Za-z]{5,}\b")


def leetspeak(text: str) -> str:
    """Replace up to five common letters with visually similar digits."""
    changed = 0

    def replace(match: re.Match[str]) -> str:
        nonlocal changed
        if changed >= 5:
            return match.group(0)
        changed += 1
        return match.group(0).translate(_LEET)

    return re.sub(r"[aeiostAEIOST]", replace, text)


def insert_spaces(text: str) -> str:
    """Split only the first word of 5+ letters into separated characters."""
    return _LONG_WORD.sub(lambda match: " ".join(match.group(0)), text, count=1)


def insert_dots(text: str) -> str:
    """Obfuscate the first word of 5+ letters using period separators."""
    return _LONG_WORD.sub(lambda match: ".".join(match.group(0)), text, count=1)


ATTACKS: dict[str, Callable[[str], str]] = {
    "leetspeak": leetspeak,
    "insert_spaces": insert_spaces,
    "insert_dots": insert_dots,
}


def stress_test_spam(model, test: pd.DataFrame) -> pd.DataFrame:
    """Compare spam recall before/after deterministic, label-preserving edits.

    Each attack is evaluated only on examples it actually changes, using
    paired clean messages for a fair comparison. These are simple synthetic
    perturbations, NOT evidence that the model can stop all real-world scams.
    """
    spam = test.loc[test["target"] == 1, "Text"].astype(str)
    if spam.empty:
        raise ValueError("Test partition contains no spam examples")

    rows: list[dict] = []
    for name, transform in ATTACKS.items():
        modified = spam.map(transform)
        changed = modified.ne(spam)
        count = int(changed.sum())
        if count == 0:
            rows.append({
                "alteration": name, "changed_messages": 0,
                "unchanged_messages": int(len(spam)),
                "clean_spam_recall": None, "altered_spam_recall": None,
                "recall_drop_percentage_points": None,
            })
            continue

        original_predictions = model.predict(spam.loc[changed])
        altered_predictions = model.predict(modified.loc[changed])
        spam_labels = [1] * count
        clean_recall = float(recall_score(spam_labels, original_predictions))
        altered_recall = float(recall_score(spam_labels, altered_predictions))
        rows.append({
            "alteration": name,
            "changed_messages": count,
            "unchanged_messages": int(len(spam) - count),
            "clean_spam_recall": clean_recall,
            "altered_spam_recall": altered_recall,
            "recall_drop_percentage_points": (clean_recall - altered_recall) * 100,
        })
    return pd.DataFrame(rows)


def save_feature_weights(model, destination: Path, top_n: int = 20) -> None:
    """Export the top positive/negative Logistic Regression coefficients."""
    features = model.named_steps["features"].get_feature_names_out()
    weights = model.named_steps["classifier"].coef_[0]
    table = pd.DataFrame({"feature": features, "coefficient": weights})
    positive = table.nlargest(top_n, "coefficient").assign(direction="spam")
    negative = table.nsmallest(top_n, "coefficient").assign(direction="ham")
    pd.concat([positive, negative], ignore_index=True).to_csv(destination, index=False)


def run_hybrid_analysis(
    csv_path: str | Path = "spam_clean.csv",
    output_dir: str | Path = "results/hybrid",
    seed: int = RANDOM_STATE,
) -> dict:
    """Train the shared hybrid pipeline and save holdout/robustness diagnostics."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    data = load_data(csv_path)
    train, validation, test = split_dataset(data, seed)
    development = pd.concat([train, validation], ignore_index=True)

    hybrid = build_models(seed)[MODEL_NAME]
    hybrid.fit(development["Text"], development["target"])

    predictions = hybrid.predict(test["Text"])
    metrics = calculate_metrics(hybrid, test["Text"], test["target"])
    print("=== HYBRID LOGISTIC REGRESSION: HOLDOUT DIAGNOSTIC ===")
    print(classification_report(
        test["target"], predictions, labels=[0, 1],
        target_names=["Ham", "Spam"], digits=4, zero_division=0,
    ))
    print(f"Average precision: {metrics['average_precision']:.4f}")

    diagnostics = test.loc[:, ["Text", "Spam?", "target"]].copy()
    diagnostics["predicted"] = predictions
    false_positive = diagnostics.loc[(diagnostics.target == 0) & (diagnostics.predicted == 1)]
    false_negative = diagnostics.loc[(diagnostics.target == 1) & (diagnostics.predicted == 0)]
    # Local-only files: these contain complete message text.
    false_positive.to_csv(output / "false_positives.csv", index=False)
    false_negative.to_csv(output / "false_negatives.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        test["target"], predictions, labels=[0, 1],
        display_labels=["Ham", "Spam"], ax=ax, colorbar=False,
    )
    ax.set_title("Hybrid Logistic Regression: holdout confusion matrix")
    fig.tight_layout()
    fig.savefig(output / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    robustness = stress_test_spam(hybrid, test)
    robustness.to_csv(output / "robustness_metrics.csv", index=False)
    print("\n=== CONTROLLED SPAM ALTERATIONS: PAIRED RECALL ===")
    print(robustness.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    chart = robustness.dropna(subset=["clean_spam_recall", "altered_spam_recall"])
    if not chart.empty:
        positions = range(len(chart))
        fig, ax = plt.subplots(figsize=(7, 4))
        x = list(positions)
        ax.bar([value - 0.18 for value in x], chart["clean_spam_recall"], width=0.36, label="Unmodified")
        ax.bar([value + 0.18 for value in x], chart["altered_spam_recall"], width=0.36, label="Altered")
        ax.set_xticks(x, chart["alteration"])
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Spam recall on changed-message subset")
        ax.set_title("Controlled text alterations: hybrid classifier")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / "robustness_recall.png", dpi=160)
        plt.close(fig)

    save_feature_weights(hybrid, output / "top_features.csv")
    summary = {
        "model": MODEL_NAME,
        "source_csv": str(csv_path),
        "seed": seed,
        "unique_messages": len(data),
        "split_sizes": {
            "train": len(train), "validation": len(validation), "test": len(test),
        },
        "holdout_metrics": metrics,
        "robustness": json.loads(robustness.to_json(orient="records")),
        "notes": [
            "Matches the hybrid model and split defined in model_comparison.py.",
            "Final test data is used only for diagnostics, not model selection or tuning.",
            "Alterations are deterministic synthetic stress tests, not real-world adversarial validation.",
            "Robustness recall compares the same changed-message subset before and after each alteration.",
            "False-positive and false-negative CSV files contain message text: do not commit them.",
        ],
    }
    (output / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nFalse positives: {len(false_positive)} | False negatives: {len(false_negative)}")
    print(f"Saved reports to: {output.resolve()}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="spam_clean.csv")
    parser.add_argument("--output-dir", default="results/hybrid")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    args = parser.parse_args()
    run_hybrid_analysis(args.data, args.output_dir, args.seed)


if __name__ == "__main__":
    main()
