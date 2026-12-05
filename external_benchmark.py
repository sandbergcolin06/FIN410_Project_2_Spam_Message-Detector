"""Evaluate frozen SpamShield models on labeled, non-UCI SMS data.

One dataset at a time (repeat for multiple datasets):

    python external_benchmark.py --csv data/external/Dataset_5971.csv --name mishra_soni

The selected hybrid model is loaded from model_comparison.py's saved artifact;
the other three comparison models are refitted on the SAME original UCI
training+validation partition (never on the external dataset).

The benchmark removes duplicate external messages and known text overlap with
all UCI messages. It does not guarantee full source independence: provenance
and near-duplicates must still be checked before making a generalization claim.
Do not use external results to adjust hyperparameters and then re-report those
same datasets as unbiased final evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import unicodedata
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from hybrid_log_regression import stress_test_spam
from model_comparison import (
    RANDOM_STATE,
    build_models,
    calculate_metrics,
    load_data,
    split_dataset,
)

SELECTED_NAME = "Hybrid Logistic Regression"
GOOD = {"ham", "legitimate", "legit", "benign", "normal", "nonspam", "notspam", "0"}
BAD = {"spam", "smishing", "phishing", "scam", "malicious", "1"}
TEXT_NAMES = {"text", "message", "sms", "sms_text", "message_text", "body", "v2", "msg"}
LABEL_NAMES = {"label", "labels", "class", "category", "type", "spam?", "v1"}


def normalized_text(value: str) -> str:
    """Decode HTML and normalize Unicode, case, and whitespace."""
    value = html.unescape(str(value))
    value = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(value.split())


def fingerprint(value: str) -> str:
    """Conservative approximate duplicate key ignoring punctuation and spaces.

    This is NOT semantic deduplication; paraphrases can still overlap.
    """
    key = re.sub(r"[\W_]+", "", normalized_text(value), flags=re.UNICODE)
    return key or normalized_text(value)


def choose_column(frame: pd.DataFrame, explicit: str | None, candidates: set[str], role: str) -> str:
    """Resolve a field name case-insensitively, or fail with available names."""
    names = {str(column).casefold().strip(): column for column in frame.columns}
    if explicit:
        resolved = names.get(explicit.casefold().strip())
        if resolved is None:
            raise ValueError(f"Missing {role} column {explicit!r}; available: {list(frame.columns)}")
        return str(resolved)
    hits = [str(column) for column in frame.columns if str(column).casefold().strip() in candidates]
    if len(hits) != 1:
        raise ValueError(
            f"Could not unambiguously detect {role} column among {list(frame.columns)}; "
            f"use --{'text' if role == 'text' else 'label'}-col"
        )
    return hits[0]


def read_csv(path: str | Path, encoding: str = "utf-8-sig", delimiter: str = ",") -> pd.DataFrame:
    """Read a dataset, preserving literal text and rejecting malformed CSV rows."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"CSV not found: {path}")
    return pd.read_csv(path, encoding=encoding, sep=delimiter, keep_default_na=False)


def read_messages(
    path: str | Path,
    text_col: str | None = None,
    label_col: str | None = None,
    encoding: str = "utf-8-sig",
    delimiter: str = ",",
    conflict_policy: str = "raise",
) -> tuple[pd.DataFrame, dict]:
    """Read and map labels, optionally quarantine ambiguous fingerprint groups.

    The default rejects conflicting labels.  With conflict_policy="exclude",
    all rows from conflicting groups are removed rather than relabeled.
    This changes the evaluated population and must be disclosed.
    """
    frame = read_csv(path, encoding, delimiter)
    raw_count = len(frame)
    if not raw_count:
        raise ValueError("External dataset is empty")
    text_field = choose_column(frame, text_col, TEXT_NAMES, "text")
    label_field = choose_column(frame, label_col, LABEL_NAMES, "label")
    if text_field == label_field:
        raise ValueError("Text and label columns cannot be identical")
    data = frame[[text_field, label_field]].copy()
    data.columns = ["Text", "original_label"]
    data["Text"] = data["Text"].map(lambda text: html.unescape(str(text)))
    data["original_label"] = data["original_label"].map(
        lambda label: re.sub(r"[\s_\-]+", "", str(label).strip().casefold())
    )
    if data["Text"].str.strip().eq("").any():
        raise ValueError("External data contains blank SMS messages")
    unknown = sorted(set(data["original_label"]) - GOOD - BAD)
    if unknown:
        raise ValueError(f"Unknown external labels {unknown}. Expected ham/spam/smishing or 0/1.")
    data["target"] = data["original_label"].map(lambda v: 0 if v in GOOD else 1).astype(int)
    if conflict_policy not in {"raise", "exclude"}:
        raise ValueError("conflict_policy must be 'raise' or 'exclude'")
    data["duplicate_key"] = data["Text"].map(fingerprint)
    exact_keys = data["Text"].map(normalized_text)
    exact_conflicts = data.groupby(exact_keys)["target"].nunique()
    exact_conflict_keys = set(exact_conflicts[exact_conflicts > 1].index)
    exact_conflict_fp = set(data.loc[exact_keys.isin(exact_conflict_keys), "duplicate_key"])
    distinct_labels = data.groupby("duplicate_key")["target"].nunique()
    ambiguous_keys = set(distinct_labels[distinct_labels > 1].index)
    ambiguous = data.loc[data["duplicate_key"].isin(ambiguous_keys)]
    conflicting_groups = len(ambiguous_keys)
    conflicting_rows = len(ambiguous)

    if conflicting_groups and conflict_policy == "raise":
        raise ValueError(
            f"External data has conflicting labels for normalized duplicate messages: "
            f"{conflicting_groups} fingerprint groups, {conflicting_rows} rows "
            f"({conflicting_rows / raw_count:.2%} of dataset). "
            "The collision may come from duplicate labeling or punctuation/spacing "
            "normalization. Run with --audit-only to inspect aggregate counts; "
            "if acceptable, use --conflict-policy exclude to exclude all ambiguous "
            "groups. Never choose a label from the model predictions."
        )

    if conflicting_groups:
        data = data.loc[~data["duplicate_key"].isin(ambiguous_keys)].copy()
    unique = data.drop_duplicates(subset=["duplicate_key"]).reset_index(drop=True)
    audit = {
        "input_rows": raw_count,
        "text_column": text_field,
        "label_column": label_field,
        "original_label_counts": frame[label_field].astype(str).str.strip().value_counts().to_dict(),
        "conflict_policy": conflict_policy,
        "conflicting_fingerprint_groups": conflicting_groups,
        "conflicting_exact_text_groups": len(exact_conflict_keys),
        "conflicting_fingerprint_only_groups": len(ambiguous_keys - exact_conflict_fp),
        "conflicting_rows_excluded": conflicting_rows,
        "conflicting_rows_by_target": {
            "ham": int((ambiguous["target"] == 0).sum()),
            "spam_or_smishing": int((ambiguous["target"] == 1).sum()),
        },
        "duplicates_removed_after_conflict_exclusion": len(data) - len(unique),
        "duplicates_removed": len(data) - len(unique),  # compatibility with previous reports
        "unique_rows_before_overlap_filter": len(unique),
        "mapping": "ham/legitimate/benign=0; spam/smishing/phishing=1",
        "caution": (
            "Conflict exclusion changes the sample and may bias results; "
            "report excluded counts and assess source provenance."
        ),
    }
    return unique, audit


def load_reference_keys(
    path: str | Path, text_col: str | None = None,
    encoding: str = "utf-8-sig", delimiter: str = ",",
) -> set[str]:
    """Read message strings from another external CSV for overlap exclusion."""
    frame = read_csv(path, encoding, delimiter)
    text_field = choose_column(frame, text_col, TEXT_NAMES, "text")
    return set(frame[text_field].astype(str).map(fingerprint))


def filter_overlaps(
    external: pd.DataFrame,
    uci_texts: pd.Series,
    extra_reference_sets: list[set[str]] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Filter normalized duplicates of the ENTIRE original UCI collection.

    Extra references may include previous external datasets, which helps avoid
    claiming that a derived dataset is independent.
    """
    uci_exact = set(uci_texts.astype(str).map(normalized_text))
    uci_fingerprints = set(uci_texts.astype(str).map(fingerprint))
    keys = external["duplicate_key"]
    exact = external["Text"].map(normalized_text).isin(uci_exact)
    uci_overlap = keys.isin(uci_fingerprints)
    extra_ref = set().union(*(extra_reference_sets or []))
    extra_overlap = keys.isin(extra_ref)
    removed = uci_overlap | extra_overlap
    kept = external.loc[~removed].reset_index(drop=True)
    return kept, {
        "overlap_with_uci_exact_case_whitespace": int(exact.sum()),
        "overlap_with_uci_punctuation_insensitive": int(uci_overlap.sum()),
        "overlap_with_extra_references": int(extra_overlap.sum()),
        "total_overlapping_rows_removed": int(removed.sum()),
        "evaluated_rows_after_overlap_filter": len(kept),
    }


def load_verified_model(model_dir: str | Path) -> tuple[Pipeline, dict]:
    """Load only a previously trained local hybrid model and its selection report."""
    directory = Path(model_dir)
    report_file = directory / "report.json"
    model_file = directory / "spam_detector_model.pkl"
    if not report_file.is_file() or not model_file.is_file():
        raise FileNotFoundError("Saved model/report missing; run python model_comparison.py first")
    report = json.loads(report_file.read_text(encoding="utf-8"))
    if report.get("selected_model") != SELECTED_NAME:
        raise ValueError(f"Saved selected model is {report.get('selected_model')!r}, not {SELECTED_NAME!r}")
    # Only load a locally generated/trusted joblib model; untrusted pickles can execute code.
    pipeline = joblib.load(model_file)
    if not isinstance(pipeline, Pipeline):
        raise ValueError("Saved artifact is not a sklearn Pipeline")
    features = pipeline.named_steps.get("features")
    classifier = pipeline.named_steps.get("classifier")
    if not isinstance(features, FeatureUnion) or not isinstance(classifier, LogisticRegression):
        raise ValueError("Saved artifact is not Hybrid Logistic Regression")
    if {name for name, _ in features.transformer_list} != {"word_tfidf", "char_tfidf"}:
        raise ValueError("Saved model lacks hybrid feature branches")
    if list(pipeline.classes_) != [0, 1]:
        raise ValueError("Saved model must use classes 0 and 1")
    return pipeline, report


def benchmark(
    csv_path: str | Path,
    name: str,
    uci_path: str | Path = "spam_clean.csv",
    model_dir: str | Path = "results/model_comparison",
    output_dir: str | Path = "results/external",
    text_col: str | None = None,
    label_col: str | None = None,
    encoding: str = "utf-8-sig",
    delimiter: str = ",",
    excluded_datasets: list[str] | None = None,
    conflict_policy: str = "raise",
) -> dict:
    """Benchmark four frozen/config-matched models on a filtered external set."""
    name_safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", name).strip("_")
    if not name_safe:
        raise ValueError("Dataset --name must contain a letter or number")
    output = Path(output_dir) / name_safe

    uci = load_data(uci_path)
    chosen_model, model_report = load_verified_model(model_dir)
    seed = int(model_report.get("seed", RANDOM_STATE))

    external, audit = read_messages(csv_path, text_col, label_col, encoding, delimiter, conflict_policy=conflict_policy)
    extra_sets = [load_reference_keys(path) for path in (excluded_datasets or [])]
    filtered, overlap = filter_overlaps(external, uci["Text"], extra_sets)
    if filtered["target"].nunique() != 2:
        # Preserve the overlap audit even when the dataset is not a valid
        # two-class benchmark, e.g., a largely UCI-derived SMS corpus.
        output.mkdir(parents=True, exist_ok=True)
        audit_only = {
            "dataset_name": name,
            "status": "not_evaluated_insufficient_classes_after_overlap_filter",
            "external_data": audit,
            "overlap_audit": overlap,
            "remaining_class_counts": {
                "ham": int((filtered["target"] == 0).sum()),
                "spam_or_smishing": int((filtered["target"] == 1).sum()),
            },
        }
        (output / "overlap_audit_only.json").write_text(
            json.dumps(audit_only, indent=2), encoding="utf-8"
        )
        raise ValueError(
            f"Not enough distinct labels after removing overlap: {filtered['target'].value_counts().to_dict()}. "
            f"Audit saved to {output / 'overlap_audit_only.json'}. "
            "Use a dataset with both ham and spam/smishing messages."
        )
    train, validation, _ = split_dataset(uci, seed)
    development = pd.concat([train, validation], ignore_index=True)

    models = build_models(seed)
    models[SELECTED_NAME] = chosen_model
    metrics_rows: list[dict] = []
    robustness_rows: list[dict] = []
    for model_name, model in models.items():
        if model_name != SELECTED_NAME:
            model.fit(development["Text"], development["target"])
        result = calculate_metrics(model, filtered["Text"], filtered["target"])
        metrics_rows.append({"model": model_name, "selected_on_uci": model_name == SELECTED_NAME, **result})
        stress = stress_test_spam(model, filtered)
        for row in stress.to_dict(orient="records"):
            robustness_rows.append({"model": model_name, **row})

    output.mkdir(parents=True, exist_ok=True)
    metrics = pd.DataFrame(metrics_rows)
    robustness = pd.DataFrame(robustness_rows)
    metrics.to_csv(output / "metrics.csv", index=False)
    robustness.to_csv(output / "robustness_metrics.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(metrics["model"], metrics["f1"])
    ax.set_xlabel("F1 (spam = positive)")
    ax.set_xlim(0, 1.05)
    ax.set_title(f"External SMS benchmark: {name}")
    fig.tight_layout()
    fig.savefig(output / "model_f1.png", dpi=160)
    plt.close(fig)

    sha256 = hashlib.sha256(Path(csv_path).read_bytes()).hexdigest()
    summary = {
        "dataset_name": name,
        "source_csv": str(csv_path),
        "source_sha256": sha256,
        "reference_uci_csv": str(uci_path),
        "model_dir": str(model_dir),
        "seed": seed,
        "selected_model": SELECTED_NAME,
        "external_data": audit,
        "overlap_audit": overlap,
        "class_counts_after_filter": {
            "ham": int((filtered["target"] == 0).sum()),
            "spam_or_smishing": int((filtered["target"] == 1).sum()),
        },
        "other_external_datasets_checked": excluded_datasets or [],
        "notes": [
            "No model was trained or tuned on the external dataset.",
            "The selected hybrid was loaded from the saved UCI comparison artifact.",
            "The other three baselines were refitted on the original UCI train+validation split.",
            "Known exact and punctuation-insensitive UCI text overlaps were excluded before evaluation.",
            "For three-class data, smishing and spam were both treated as positive (malicious/unwanted).",
            "Stress tests are deterministic text alterations, not real-world adversarial safety guarantees.",
            "No text-level exports are written by this script; only aggregate metrics are saved.",
            "Source provenance or semantic near-duplicate overlap may still prevent a strong independence claim.",
        ],
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n=== EXTERNAL BENCHMARK: {name} ===")
    print(f"Raw: {audit['input_rows']:,}; ambiguous rows excluded: {audit['conflicting_rows_excluded']:,}; "
          f"same-label duplicates: {audit['duplicates_removed_after_conflict_exclusion']:,}; "
          f"UCI overlap: {overlap['overlap_with_uci_punctuation_insensitive']:,}; "
          f"additional overlap: {overlap['overlap_with_extra_references']:,}")
    print(f"Evaluated: {len(filtered):,} | ham: {summary['class_counts_after_filter']['ham']:,} "
          f"| spam/smishing: {summary['class_counts_after_filter']['spam_or_smishing']:,}")
    print(metrics[["model", "precision", "recall", "f1", "average_precision", "fp", "fn"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nROBUSTNESS: baseline vs modified recall on changed positive-message subset")
    print(robustness[["model", "alteration", "changed_messages", "clean_spam_recall", "altered_spam_recall", "recall_drop_percentage_points"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nSaved aggregate reports to {output.resolve()}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, help="External labeled SMS CSV file")
    parser.add_argument("--name", required=True, help="Short dataset identifier for reports")
    parser.add_argument("--text-col", help="CSV text column; auto-detected when unambiguous")
    parser.add_argument("--label-col", help="CSV label column; auto-detected when unambiguous")
    parser.add_argument("--uci-data", default="spam_clean.csv")
    parser.add_argument("--model-dir", default="results/model_comparison")
    parser.add_argument("--output-dir", default="results/external")
    parser.add_argument("--encoding", default="utf-8-sig")
    parser.add_argument("--delimiter", default=",")
    parser.add_argument("--conflict-policy", choices=["raise", "exclude"], default="raise",
                        help="Default: stop on ambiguous labels; exclude: quarantine all conflicting fingerprint groups")
    parser.add_argument("--audit-only", action="store_true",
                        help="Print aggregate labels/duplicate audit without running any classifier")
    parser.add_argument("--exclude-overlap-with", action="append", default=[], metavar="CSV",
                        help="Exclude text appearing in another external dataset (repeatable)")
    args = parser.parse_args()
    if args.audit_only:
        # Audit always runs with exclude so ambiguous label counts can be seen.
        _, audit = read_messages(args.csv, args.text_col, args.label_col,
                                 args.encoding, args.delimiter, conflict_policy="exclude")
        folder = Path(args.output_dir) / re.sub(r"[^a-zA-Z0-9_-]+", "_", args.name).strip("_")
        folder.mkdir(parents=True, exist_ok=True)
        destination = folder / "conflict_audit.json"
        destination.write_text(json.dumps(audit, indent=2), encoding="utf-8")
        print("=== EXTERNAL DATA QUALITY AUDIT (NO MODEL EVALUATION) ===")
        print(json.dumps(audit, indent=2))
        print(f"Audit written to: {destination}")
        return
    benchmark(
        csv_path=args.csv,
        name=args.name,
        uci_path=args.uci_data,
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        text_col=args.text_col,
        label_col=args.label_col,
        encoding=args.encoding,
        delimiter=args.delimiter,
        excluded_datasets=args.exclude_overlap_with,
        conflict_policy=args.conflict_policy,
    )


if __name__ == "__main__":
    main()
