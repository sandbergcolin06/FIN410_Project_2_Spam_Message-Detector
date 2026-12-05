# Experimental results and interpretation

All reported values come from the project's generated UCI comparison files and the two externally supplied evaluation exports. The figures are **measured** rather than target metrics. The selected hybrid model was selected on **UCI validation F1** before the final test set was examined.

## 1 — Original UCI collection (held-out test)

Original corpus: **5,574 messages**; after removing exact duplicate text, **5,171 unique** messages were used. Stratified seed 42 split: **3,102 train / 1,034 validation / 1,035 test**.

| Model | Spam precision | Spam recall | Spam F1 | Average precision |
| --- | ---: | ---: | ---: | ---: |
| Naive Bayes | 100.00% | 75.57% | 86.09% | 95.60% |
| Logistic Regression | 89.23% | 88.55% | 88.89% | 96.09% |
| Linear SVM | 95.04% | 87.79% | 91.27% | 96.77% |
| **Hybrid Logistic Regression (selected)** | **95.20%** | **90.84%** | **92.97%** | **98.17%** |

Hybrid holdout confusion counts: **TN 898, FP 6, FN 12, TP 119**. Accuracy was **98.26%**.

![UCI holdout confusion matrix](../results/model_comparison/confusion_matrix.png)

## 2 — External evaluation (no retraining on external data)

| Model | Indian SMS F1 | MOZ-Smishing F1 |
| --- | ---: | ---: |
| Naive Bayes | 16.44% | 0.25% |
| Logistic Regression | 65.37% | **6.32%** |
| Linear SVM | 60.35% | 4.93% |
| **Hybrid Logistic Regression** | **70.43%** | 3.89% |

### Indian Telecom SMS collection

- **2,267 source rows**; **245 duplicate rows** and **4 known UCI-overlapping texts** excluded; **2,018 evaluated** (1,291 ham / 727 spam).
- Hybrid precision **95.74%**, recall **55.71%**, F1 **70.43%**, average precision **93.69%**.
- Hybrid confusion counts: **TN 1,273, FP 18, FN 322, TP 405**. Despite high precision, the model missed **44.29%** of spam.

### MOZ-Smishing (Mozambican Portuguese)

- **2,561 source rows**; **8 conflicting-label rows** (4 exactly duplicated texts with both labels) excluded, plus **4 additional duplicates**; **2,549 evaluated** (2,004 legitimate / 545 smishing).
- Hybrid precision **10.48%**, recall **2.39%**, F1 **3.89%**, average precision **14.95%**.
- Hybrid confusion counts: **TN 1,893, FP 111, FN 532, TP 13**. Hybrid accuracy **74.77%**, **below** the 78.62% accuracy of predicting legitimate for every message.
- Baseline logistic regression's F1 was highest **within this external dataset** at 6.32%, but all models performed poorly.

**Interpretation:** The substantially lower Portuguese scores are consistent with a language and fraud-domain distribution shift; these results **do not isolate language as the sole cause**. Character-level TF-IDF alone did not ensure multilingual generalization. Differences in label balance and source collection also complicate direct comparison.

## 3 — Controlled obfuscation robustness

Paired spam recall on the **Indian** collection for the selected hybrid:

| Alteration | Original recall | Modified recall | Recall decrease (percentage points) |
| --- | ---: | ---: | ---: |
| Leetspeak | 55.71% | 51.99% | 3.71 |
| Inserted spaces | 55.71% | 49.93% | 5.78 |
| Inserted punctuation | 55.71% | 52.54% | 3.16 |

On the original UCI test subset, the hybrid's recall decreases were 0.76 points under leetspeak, 0.00 points under inserted spaces, and it *increased* by 0.77 points under inserted punctuation (negative drop). These modifications are controlled synthetic perturbations, not a guarantee of robustness to real attackers. Low baseline detection on Portuguese smishing makes a small further decrease uninformative.

## Data quality and independence limitations

For MOZ-Smishing, 8 records across 4 contradictory **exact-text** duplicate groups were excluded rather than relabeled. The audit found no retained exact or punctuation-insensitive UCI text matches. The Indian audit removed four punctuation-insensitive UCI overlaps. Such checks cannot rule out paraphrase overlap, shared original sources, or mismatched labeling policies. Reported external scores apply to the **filtered subsets**.

## Limitations and future work

The UCI corpus is predominantly English and comparatively old. The model's high UCI score overstates its ability to detect unfamiliar messages in other languages or fraud domains. Future research could test multilingual training, Portuguese-to-English translation as a controlled experiment, multilingual encoders, broader scam-category coverage, and threshold calibration on a **separate development set**. Because we have already examined the external test outcomes, any model optimized using those datasets would require a **new untouched evaluation set** for an unbiased final claim.

**Conclusion:** The project demonstrates a complete and reproducible classification pipeline while revealing that strong within-dataset results do not guarantee cross-language generalization.

See the committed raw aggregate tables in `results/model_comparison/` and `results/external/`. Downloaded external SMS text and model binaries remain excluded from Git.
