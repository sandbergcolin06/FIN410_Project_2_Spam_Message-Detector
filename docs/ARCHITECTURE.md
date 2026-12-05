# Architecture & function reference

## Data flow

```mermaid
flowchart TD
    A[UCI SMSSpamCollection] --> B[clean_data.py]
    B --> C[spam_clean.csv]
    C --> D[model_comparison.py]
    D --> E[Split 60 / 20 / 20]
    E --> F[Four TF-IDF classifier pipelines]
    F --> G[Validate using spam F1]
    G --> H[Refit on train + validation]
    H --> I[Single final UCI holdout evaluation]
    H --> J[Saved selected pipeline + report.json]
    J --> K[main.py /predict API]
    J --> L[external_benchmark.py]
    M[External labeled CSVs] --> L
    L --> N[Overlap / conflict audits + aggregate metrics]
    N --> O[summarize_external.py]
```

## Modules and public functions

| File | Principal functions | Responsibility |
| --- | --- | --- |
| `clean_data.py` | `clean_sms_data(input_path, output_path)`, `main()` | Parses original tab-separated UCI messages by their first tab; validates labels and exports `Spam?` / `Text` CSV without modifying message content. |
| `model_comparison.py` | `load_data(path)`, `build_models(seed)`, `split_dataset(data, seed)`, `calculate_metrics(model, texts, targets)`, `save_errors(model, test, output_path)`, `run_comparison(csv_path, output_dir, seed)`, `main()` | Deduplicates texts, produces deterministic stratified splits, builds four full pipelines, selects the winner using validation spam F1, refits and evaluates once on holdout. |
| `linear_svm.py` | `run_svm_analysis(csv_path, output_dir, seed)`, `main()` | Reuses the same SVM pipeline and split for diagnostic error files and confusion matrix; does not select a new model. |
| `hybrid_log_regression.py` | `run_hybrid_analysis(...)`, `stress_test_spam(model, test)`, `leetspeak(text)`, `insert_spaces(text)`, `insert_dots(text)`, `save_feature_weights(model, destination)` | Inspect hybrid classifier errors and influential TF-IDF features; compare recall on altered positive messages to matched originals. |
| `external_benchmark.py` | `read_messages(...)`, `normalized_text(value)`, `fingerprint(value)`, `filter_overlaps(...)`, `load_verified_model(...)`, `benchmark(...)`, `main()` | Maps external labels, audits ambiguous duplicates, removes known UCI/other-dataset text overlaps, evaluates frozen model, refits other baselines on UCI development only. |
| `summarize_external.py` | `summarize(results_dir)`, `main()` | Aggregates external `summary.json` + `metrics.csv` into Markdown and CSV tables without recalculating measurements. |
| `main.py` | `get_model_path()`, `load_verified_hybrid(...)`, `require_model()`, `root()`, `health()`, `predict_sms(payload)` | FastAPI application with typed JSON request validation, artifact verification, readiness check and prediction. |

## Model configurations

- **Naive Bayes:** word-level TF-IDF (unigrams + bigrams) → MultinomialNB.
- **Logistic Regression:** word-level TF-IDF → balanced LogisticRegression.
- **Linear SVM:** word-level TF-IDF → balanced LinearSVC.
- **Hybrid Logistic Regression:** union of word TF-IDF (1–2 grams, 5,000 features) and character TF-IDF (3–5 grams, 12,000 features) → balanced LogisticRegression.

The vectorizer lives **inside** each scikit-learn Pipeline, ensuring its vocabulary is learned only from training data. `main.py` loads the entire saved Pipeline so production inference uses identical vectorization; HTML entity decoding matches dataset cleaning. No independent token replacement is performed only during inference.

## Experiment boundaries

1. Original records are validated and exact duplicate message texts removed before splitting. Conflicting labels for the same message fail validation.
2. `train_test_split` with stratification and seed **42** yields approximately 60% training, 20% validation, 20% untouched test.
3. Choose model with highest validation **spam F1** (average precision tie-break). Only then refit candidate models on combined train+validation and evaluate on the final holdout.
4. External SMS datasets are filtered for known overlaps before evaluation. They are not used to select or refit the published hybrid.
5. Robustness scripts only perform deterministic transformations (leetspeak, inserted spaces, inserted punctuation) on positive messages and compare spam recall on the paired changed subset.

## Reports

`results/model_comparison/` contains `report.json`, `validation_metrics.csv`, `test_metrics.csv`, and `confusion_matrix.png`. The saved `.pkl` and message-level error CSV are generated locally but ignored by Git. Model diagnostics and external experiments use separate result directories.

**Security:** Joblib is pickle-based; only load trusted artifacts you trained yourself. The FastAPI `spam_probability` is not calibrated for actual real-world scam prevalence.
