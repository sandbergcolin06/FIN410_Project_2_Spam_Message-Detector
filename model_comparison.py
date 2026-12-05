"""Compare SMS spam classifiers with reproducible, leakage-aware evaluation.

Run from the repository root:
    python clean_data.py
    python model_comparison.py
    python model_comparison.py --data spam_clean.csv --output-dir results/model_comparison

The winner is selected on validation spam F1, never on the final test set.
All models are fitted again on train + validation before the single test evaluation.
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # Save figures without requiring a graphical display.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

RANDOM_STATE = 42
LABELS = {"ham": 0, "spam": 1}


def load_data(path: str | Path) -> pd.DataFrame:
    """Load validated CSV; remove exact duplicate messages before splitting."""
    data = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
    required = {"Spam?", "Text"}
    if not required.issubset(data.columns):
        raise ValueError(f"CSV must contain columns {sorted(required)}")

    data = data.loc[:, ["Spam?", "Text"]].copy()
    data["Spam?"] = data["Spam?"].astype(str).str.strip().str.lower()
    if not data["Spam?"].isin(LABELS).all():
        raise ValueError("Labels must be 'ham' or 'spam'")
    if data["Text"].isna().any() or data["Text"].astype(str).str.strip().eq("").any():
        raise ValueError("Dataset contains empty messages")
    # HTML entity decoding is deterministic and applied before deduplication.
    data["Text"] = data["Text"].map(lambda value: html.unescape(str(value)))
    if data["Text"].str.strip().eq("").any():
        raise ValueError("Dataset contains empty messages after HTML decoding")
    conflicts = data.groupby("Text")["Spam?"].nunique()
    if (conflicts > 1).any():
        raise ValueError("Identical message text has conflicting labels")
    data = data.drop_duplicates(subset=["Text"]).reset_index(drop=True)
    data["target"] = data["Spam?"].map(LABELS).astype(int)
    if data["target"].nunique() != 2:
        raise ValueError("Both ham and spam examples are required")
    return data


def build_models(seed: int = RANDOM_STATE) -> dict[str, Pipeline]:
    """Create independent pipelines so TF-IDF learns only from training messages."""
    def words() -> TfidfVectorizer:
        return TfidfVectorizer(ngram_range=(1, 2), max_features=5000,
                               stop_words="english", sublinear_tf=True)

    def hybrid() -> FeatureUnion:
        return FeatureUnion([
            ("word_tfidf", words()),
            ("char_tfidf", TfidfVectorizer(analyzer="char", ngram_range=(3, 5),
                                          min_df=1, max_features=12000,
                                          sublinear_tf=True)),
        ])

    return {
        "Naive Bayes": Pipeline([("features", words()), ("classifier", MultinomialNB())]),
        "Logistic Regression": Pipeline([
            ("features", words()),
            ("classifier", LogisticRegression(class_weight="balanced", max_iter=2000,
                                              random_state=seed)),
        ]),
        "Linear SVM": Pipeline([
            ("features", words()),
            ("classifier", LinearSVC(class_weight="balanced", random_state=seed)),
        ]),
        "Hybrid Logistic Regression": Pipeline([
            ("features", hybrid()),
            ("classifier", LogisticRegression(class_weight="balanced", max_iter=2000,
                                              random_state=seed)),
        ]),
    }


def split_dataset(data: pd.DataFrame, seed: int = RANDOM_STATE):
    """Make stratified 60% train, 20% validation, 20% final holdout test."""
    train_val, test = train_test_split(data, test_size=0.20,
                                       random_state=seed, stratify=data["target"])
    train, validation = train_test_split(train_val, test_size=0.25,
                                          random_state=seed, stratify=train_val["target"])
    return train, validation, test


def calculate_metrics(model: Pipeline, texts: pd.Series, targets: pd.Series) -> dict:
    """Calculate positive-class metrics; spam (1) is the positive class."""
    predicted = model.predict(texts)
    if hasattr(model, "decision_function"):
        scores = model.decision_function(texts)
    else:
        scores = model.predict_proba(texts)[:, 1]
    tn, fp, fn, tp = confusion_matrix(targets, predicted, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(targets, predicted)),
        "precision": float(precision_score(targets, predicted, zero_division=0)),
        "recall": float(recall_score(targets, predicted, zero_division=0)),
        "f1": float(f1_score(targets, predicted, zero_division=0)),
        "average_precision": float(average_precision_score(targets, scores)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def save_errors(model: Pipeline, test: pd.DataFrame, output_path: Path) -> None:
    """Save misclassified holdout messages for inspection, not model selection."""
    predicted = model.predict(test["Text"])
    errors = test.loc[predicted != test["target"], ["Text", "Spam?", "target"]].copy()
    errors["predicted"] = predicted[predicted != test["target"]]
    errors["error_type"] = np.where(errors["target"] == 0, "false_positive", "false_negative")
    errors.to_csv(output_path, index=False, encoding="utf-8")


def run_comparison(csv_path: str | Path, output_dir: str | Path,
                   seed: int = RANDOM_STATE) -> dict:
    """Select on validation F1; refit/evaluate all on held-out test; write outputs."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    data = load_data(csv_path)
    train, validation, test = split_dataset(data, seed)
    print(f"Unique messages: {len(data):,} (ham={sum(data.target == 0):,}, spam={sum(data.target == 1):,})")
    print(f"Split sizes: train={len(train):,}, validation={len(validation):,}, test={len(test):,}")

    validation_rows = []
    for name, pipeline in build_models(seed).items():
        pipeline.fit(train["Text"], train["target"])
        metrics = calculate_metrics(pipeline, validation["Text"], validation["target"])
        validation_rows.append({"model": name, **metrics})
    validation_table = pd.DataFrame(validation_rows).sort_values(
        ["f1", "average_precision", "model"], ascending=[False, False, True]
    ).reset_index(drop=True)
    chosen = str(validation_table.iloc[0]["model"])
    validation_table.to_csv(output / "validation_metrics.csv", index=False)
    print("\nVALIDATION (used for model selection)")
    print(validation_table[["model", "precision", "recall", "f1", "average_precision"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nSelected model: {chosen} (highest validation spam F1)")

    # Only now touch the final test set. Do not use test performance for selection.
    development = pd.concat([train, validation], ignore_index=True)
    test_rows = []
    for name, pipeline in build_models(seed).items():
        pipeline.fit(development["Text"], development["target"])
        metrics = calculate_metrics(pipeline, test["Text"], test["target"])
        test_rows.append({"model": name, "selected": name == chosen, **metrics})
        if name == chosen:
            joblib.dump(pipeline, output / "spam_detector_model.pkl")
            save_errors(pipeline, test, output / "holdout_errors.csv")
            fig, ax = plt.subplots(figsize=(5.5, 4.5))
            ConfusionMatrixDisplay.from_predictions(
                test["target"], pipeline.predict(test["Text"]),
                labels=[0, 1], display_labels=["Ham", "Spam"], ax=ax,
                colorbar=False,
            )
            ax.set_title(f"Holdout confusion matrix: {chosen}")
            fig.tight_layout()
            fig.savefig(output / "confusion_matrix.png", dpi=160)
            plt.close(fig)
            print("\nSELECTED MODEL CLASSIFICATION REPORT (final holdout)")
            print(classification_report(test["target"], pipeline.predict(test["Text"]),
                                        labels=[0, 1], target_names=["Ham", "Spam"],
                                        digits=4, zero_division=0))

    test_table = pd.DataFrame(test_rows)
    test_table.to_csv(output / "test_metrics.csv", index=False)
    print("FINAL HOLDOUT TEST (comparison only; not for choosing the model)")
    print(test_table[["model", "selected", "precision", "recall", "f1", "average_precision"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    summary = {
        "source_csv": str(csv_path),
        "seed": seed,
        "model_selection_metric": "validation spam F1 (average precision tie-break)",
        "selected_model": chosen,
        "unique_messages": len(data),
        "split_sizes": {"train": len(train), "validation": len(validation), "test": len(test)},
        "label_mapping": LABELS,
        "validation_metrics": validation_rows,
        "test_metrics": test_rows,
        "notes": [
            "Exact duplicate messages removed before data splitting.",
            "Average precision is sklearn's non-interpolated AP, not trapezoidal PR AUC.",
            "The test set is used for one final evaluation, not model selection.",
            "External-dataset tests and adversarial robustness are separate experiments.",
        ],
    }
    (output / "report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved reports and selected model in: {output.resolve()}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="spam_clean.csv", help="Cleaned CSV containing Spam? and Text")
    parser.add_argument("--output-dir", default="results/model_comparison", help="Output folder")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    args = parser.parse_args()
    run_comparison(args.data, args.output_dir, args.seed)


if __name__ == "__main__":
    main()
