# AI coding agent use and human verification

This project was developed with assistance from OpenAI ChatGPT for planning, Python refactoring, debugging, test design, documentation and interpretation of machine-learning results. Early working scripts also included a reference to Gemini-generated code; the final repository replaces and consolidates those drafts. Human review and local execution remained necessary.

## AI-assisted activities

- Reorganized the original single-purpose cleaning and model scripts into a four-model training experiment and reusable diagnostics.
- Helped implement a typed FastAPI interface and synthetic-data API tests.
- Helped design external dataset label mapping, overlap auditing, conflicting-label quarantine and deterministic text perturbations.
- Helped draft documentation, error explanations and a reproducibility checklist.

## Verification and limits

- Reported model metrics are from actual training or labeled external benchmark exports, **not** from the AI model's predictions about expected accuracy.
- API tests use intentionally synthetic examples to verify software behavior, not real SMS detection quality.
- External-dataset results and exceptions were inspected and interpreted, including the severe Portuguese performance failure.
- The analysis treats language mismatch as a hypothesis rather than a proven causal explanation.
- The repository retains the implementation and experiment artifacts so a reviewer can rerun and inspect them.

AI tools accelerated programming and communication but did not substitute for experimentally measured performance or manual checks.
