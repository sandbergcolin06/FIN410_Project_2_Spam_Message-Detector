# External SMS label conflicts: audit and resolution

## Problem

When external messages are converted to comparison keys, the benchmark removes
case differences, Unicode presentation differences, punctuation, and whitespace.
Two different strings may therefore become the same fingerprint even when
one is labeled `Legitimate` and the other `Smishing`.

These are **label conflicts**, not necessarily invalid Portuguese labels. In
MOZ-Smishing the two labels are English-language category names applied to
Portuguese text. The parser maps `Legitimate` -> ham (0) and `Smishing` -> spam (1).

## Diagnose first (no model loaded or predictions made)

```bash
python external_benchmark.py \
  --csv data/external/spam_ham_portugese.csv \
  --name moz_smishing \
  --text-col text --label-col label \
  --audit-only
```

This writes `results/external/moz_smishing/conflict_audit.json` containing:
- Label frequencies in the source CSV
- Number of normalized fingerprint groups with conflicting labels
- Conflicts on exactly matching normalized texts (case/Unicode/whitespace)
- Conflicts only after stripping punctuation/spaces
- Number of original rows in ambiguous groups, by target class
- Same-label duplicates excluded after the conflict handling

It does **not** show or publish SMS contents.

## Evaluate only unambiguous cases (optional)

If a small number of ambiguous groups remain and their exclusion is acceptable,
use `--conflict-policy exclude`. Every record in an ambiguous group is removed;
no majority labeling, automatic relabeling, or label corrections occur.

```bash
python external_benchmark.py \
  --csv data/external/spam_ham_portugese.csv \
  --name moz_smishing \
  --text-col text --label-col label \
  --exclude-overlap-with data/external/spam_ham_india.csv \
  --conflict-policy exclude
```

The resulting `summary.json` contains the audit counts in `external_data`.
Record and discuss these counts alongside all reported metrics. The resulting
numbers describe performance **only on the filtered, unambiguous subset**.

If a large share of the collection is excluded, do not treat the surviving
subset as representative. Review provenance and annotation quality, consider a
less aggressive deduplication methodology established *before* evaluating the
model, or choose another external dataset.

Do not use external performance to tune the classifier and then call the same
external set an unbiased holdout evaluation.
