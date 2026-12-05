"""Convert the UCI SMS Spam Collection into a labeled CSV.

Usage:
    python clean_data.py
    python clean_data.py --input SMSSpamCollection --output spam_clean.csv

The source contains one record per line: ham<TAB>message or spam<TAB>message.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

LABELS = {"ham", "spam"}


def clean_sms_data(input_path: str | Path, output_path: str | Path) -> tuple[int, int]:
    """Validate source labels and write an output CSV; return (ham_count, spam_count).

    Messages remain unchanged apart from removal of the source line ending.
    Raises FileNotFoundError or ValueError if input is missing or malformed.
    """
    source = Path(input_path)
    destination = Path(output_path)
    if not source.is_file():
        raise FileNotFoundError(f"Dataset not found: {source}")

    records: list[tuple[str, str]] = []
    counts = {"ham": 0, "spam": 0}
    with source.open("r", encoding="utf-8-sig", newline="") as file:
        for line_number, raw_line in enumerate(file, start=1):
            line = raw_line.rstrip("\r\n")
            if not line:
                raise ValueError(f"Empty dataset record at line {line_number}")
            if "\t" not in line:
                raise ValueError(f"No tab separating label and message at line {line_number}")
            label, message = line.split("\t", maxsplit=1)
            if label not in LABELS:
                raise ValueError(f"Invalid label {label!r} at line {line_number}")
            if not message.strip():
                raise ValueError(f"Empty message at line {line_number}")
            records.append((label, message))
            counts[label] += 1

    if not records:
        raise ValueError("Dataset is empty")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Spam?", "Text"])
        writer.writerows(records)

    return counts["ham"], counts["spam"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="SMSSpamCollection", help="Original tab-delimited SMS dataset")
    parser.add_argument("--output", default="spam_clean.csv", help="Destination CSV")
    args = parser.parse_args()

    ham_count, spam_count = clean_sms_data(args.input, args.output)
    print(f"Saved {ham_count + spam_count:,} messages to {args.output}")
    print(f"Ham: {ham_count:,} | Spam: {spam_count:,}")


if __name__ == "__main__":
    main()
