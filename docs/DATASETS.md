# Dataset provenance, access and handling

## Original training source: UCI SMS Spam Collection

- Authoritative source: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- Attribution: Almeida, Gómez Hidalgo and Yamakami; UCI Machine Learning Repository.
- Original content: **5,574** labeled text messages (`ham`/`spam`); `SMSSpamCollection` is included so a clone can run offline.
- The UCI listing identifies a **CC BY 4.0** license. Retain the attribution when redistributing the raw data.
- `clean_data.py` preserves each message after the first tab separator, writes `spam_clean.csv`, and `model_comparison.py` deduplicates exact text before splitting.

## External source 1: Indian Telecom SMS

- Source repository: https://github.com/junioralive/india-spam-sms-classification
- Raw file: https://raw.githubusercontent.com/junioralive/india-spam-sms-classification/main/dataset/spam_ham_india.csv
- Download locally to `data/external/spam_ham_india.csv`, with `Msg` as text and `Label` as ham/spam.
- Recorded CSV SHA-256: `e6a28126d1c4ec9d805a10cd89f2de2bb63650532102e9f35ab05c909c3a79f3`. The download may change over time; compare your SHA before claiming exact reproduction.
- Recorded audit: 2,267 input rows; 245 duplicates; 4 known UCI text overlaps; 2,018 evaluated.

## External source 2: MOZ-Smishing

- Source: https://huggingface.co/datasets/MOZNLP/MOZ-Smishing
- Files: https://huggingface.co/datasets/MOZNLP/MOZ-Smishing/tree/main
- Download `test.csv` as `data/external/moz_smishing.csv`, with `text` and `label` columns.
- Labels `Legitimate` and `Smishing` map to ham (0) and unwanted/phishing (1).
- Recorded CSV SHA-256: `814a11d9b05741c4b47eb0d0784b1fd12a2a076f83a714a9908bdda594986ab8`.
- Recorded audit: 2,561 rows; 8 rows in 4 contradictory exact-text duplicate groups excluded; 4 further duplicates removed; 2,549 evaluated.
- These messages are from a different language and mobile-money fraud domain; performance differences need not be caused by language alone.

## Local data rules

Do **not** commit external raw SMS files, message-level error exports, model binaries, private tokens or API secrets. The repository instead contains aggregate statistical results. If you download a CSV under a different filename, modify the command path accordingly.

Third-party dataset reuse or redistribution rights vary by source. Review each source's license before redistribution. Duplicate auditing detects exact and punctuation-insensitive text overlap, **not** semantic paraphrases or all forms of shared source material.
