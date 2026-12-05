# SpamShield — External dataset comparison

From the two real, uploaded external benchmark exports. Spam/smishing is the positive class. The selected hybrid was trained on UCI only; the three baselines were refit on UCI development data. Source provenance and full independence require separate review.

| Dataset | Model | Precision | Recall | F1 | Average precision | FP | FN |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| indian_sms | Naive Bayes | 86.84% | 9.08% | 16.44% | 73.86% | 10 | 661 |
| indian_sms | Logistic Regression | 91.79% | 50.76% | 65.37% | 86.57% | 33 | 358 |
| indian_sms | Linear SVM | 89.46% | 45.53% | 60.35% | 84.55% | 39 | 396 |
| indian_sms | Hybrid Logistic Regression | 95.74% | 55.71% | 70.43% | 93.69% | 18 | 322 |
| moz_smishing | Naive Bayes | 0.42% | 0.18% | 0.25% | 14.73% | 239 | 544 |
| moz_smishing | Logistic Regression | 6.84% | 5.87% | 6.32% | 15.23% | 436 | 513 |
| moz_smishing | Linear SVM | 5.32% | 4.59% | 4.93% | 14.79% | 445 | 520 |
| moz_smishing | Hybrid Logistic Regression | 10.48% | 2.39% | 3.89% | 14.95% | 111 | 532 |

The Indian dataset retained 2,018 records after deduplication and overlap filtering. MOZ-Smishing retained 2,549 after excluding eight contradictory-label records and four further duplicate records. Detailed audits are in the dataset-specific `summary.json`. Severe Portuguese-language performance decline may reflect both language and fraud-domain shift; this study does not isolate either as the cause.
