# 🛡️ SpamShield
**A reproducible study of SMS spam classification, robustness, and cross-dataset generalization**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue)](https://www.python.org/) [![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-orange)](https://scikit-learn.org/) [![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)](https://fastapi.tiangolo.com/)

SpamShield compares four text-classification models, selects one using **validation spam F1**, and tests the selected classifier on a held-out UCI test set, external SMS collections, and controlled text obfuscations. A FastAPI service exposes a `POST /predict` endpoint.

> **Course project (FIN410).** This is a research prototype, **not** a production-grade scam detector. See [limitations and future work](docs/RESULTS.md#limitations-and-future-work).

## Key results

| Dataset / evaluation | Selected hybrid spam precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| UCI held-out test (1,035 unique messages) | **95.20%** | **90.84%** | **92.97%** |
| Indian SMS (2,018 filtered messages) | **95.74%** | **55.71%** | **70.43%** |
| MOZ-Smishing, Portuguese (2,549 filtered messages) | **10.48%** | **2.39%** | **3.89%** |

The hybrid classifier was chosen on the UCI **validation** set, not these test scores. Performance falls sharply on Portuguese smishing; language and fraud-domain shift are plausible contributors, but this experiment does not isolate their effects. See [full four-model comparisons, data-quality exclusions, and robustness tests](docs/RESULTS.md).

![UCI hybrid confusion matrix](results/model_comparison/confusion_matrix.png)

## Run from a fresh clone

Requires **Python 3.11+** and Git. Run commands from the repository root:

```bash
git clone https://github.com/sandbergcolin06/FIN410_Project_2_Spam_Message-Detector.git
cd FIN410_Project_2_Spam_Message-Detector
python -m venv .venv
```

Activate the virtual environment: **Git Bash / macOS / Linux:** `source .venv/Scripts/activate` (Git Bash on Windows), or `source .venv/bin/activate` (macOS/Linux); **PowerShell:** `.\.venv\Scripts\Activate.ps1`. Alternatively, skip activation and use your environment's Python executable explicitly.

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest -q
python clean_data.py
python model_comparison.py
```

The raw UCI `SMSSpamCollection` file is supplied in this repository; `clean_data.py` generates the ignored `spam_clean.csv`. The comparison script removes exact duplicate texts before splitting (5,171 unique messages in the recorded experiment), selects the winner on validation data, and writes a saved model plus aggregated results under `results/model_comparison/`.

**Run the API** after training:

```bash
python -m uvicorn main:app --reload
```

Open **http://127.0.0.1:8000/docs** and try `POST /predict` with `{"text": "Congratulations! Claim your prize now."}`. Alternatively:

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"text":"Are we still meeting at 3?"}'
```

The JSON response includes `is_spam` (0=ham, 1=spam), `label`, `model`, and an **uncalibrated** `spam_probability`. `GET /health` returns 503 if the trained hybrid artifact isn't ready. The API requires the model selected by `model_comparison.py` to be Hybrid Logistic Regression, as in the published experiment.

## Reproduce other analyses

```bash
python linear_svm.py               # SVM error analysis
python hybrid_log_regression.py    # Hybrid diagnostics and obfuscation tests
```

External datasets are **not bundled**; obtain them from their authors. Save `spam_ham_india.csv` and `moz_smishing.csv` in `data/external/`, then run:

```bash
python external_benchmark.py --csv data/external/spam_ham_india.csv --name indian_sms --text-col Msg --label-col Label

python external_benchmark.py --csv data/external/moz_smishing.csv --name moz_smishing --text-col text --label-col label --exclude-overlap-with data/external/spam_ham_india.csv --conflict-policy exclude

python summarize_external.py
```

**Important:** MOZ-Smishing includes contradictory labels for four exact message groups (eight rows); `--conflict-policy exclude` removes **both** labels for each ambiguous message rather than relabeling them. Overlap audits filter known UCI text matches; source independence is not guaranteed. See [dataset acquisition](docs/DATASETS.md) and [external evaluation methodology](docs/EXTERNAL_BENCHMARK.md).

## Repository layout

```text
├── SMSSpamCollection           # attributed UCI source data
├── clean_data.py               # validated tab-separated → CSV conversion
├── model_comparison.py         # four models, 60/20/20 split, selection + reports
├── linear_svm.py               # SVM diagnostic, same holdout split
├── hybrid_log_regression.py    # hybrid diagnostic and controlled perturbations
├── external_benchmark.py       # source-overlap audit and external evaluation
├── summarize_external.py       # creates external comparison tables
├── main.py                     # FastAPI app (/, /health, /predict)
├── test_main.py, tests/        # API and benchmark tests
├── docs/                       # methods, architecture, sources, AI workflow
├── results/                    # committed aggregate statistics and figures
├── requirements.txt
└── .github/workflows/ci.yml    # installs, tests and retrains on each PR/push
```

## Documentation

- [Experiment results & limitations](docs/RESULTS.md)
- [Architecture, modules & functions](docs/ARCHITECTURE.md)
- [Datasets, sources & licensing](docs/DATASETS.md)
- [Reproduction guide and commands](docs/REPRODUCIBILITY.md)
- [API usage / Postman testing](docs/api_setup.md)
- [Handling ambiguous labels](docs/CONFLICT_AUDIT.md)
- [Use of AI coding tools](docs/AI_ASSISTANCE.md)

## Research integrity

- The final UCI test set was not used for model selection. The external datasets were not used to train or tune the reported classifiers.
- Committed `results/` artifacts are **aggregate** reports; message-level errors and external raw SMS files are intentionally excluded.
- Accuracy on the English UCI collection does not imply multilingual deployment readiness.
- A reproducible build is verified by the included pytest suite and GitHub Actions workflow; numerical metrics may vary slightly across library versions.
- The UCI dataset is credited to its original authors; see [sources](docs/DATASETS.md). No general permission to reuse third-party datasets is implied by this repository.
