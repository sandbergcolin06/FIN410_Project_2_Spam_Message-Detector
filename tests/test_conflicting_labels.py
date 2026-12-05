"""Regression tests for Mozambican SMS duplicate-label ambiguity handling."""
from pathlib import Path
import json
import subprocess
import sys

import pandas as pd
import pytest
from external_benchmark import read_messages


def test_moz_labels_and_quarantine(tmp_path):
    csv = tmp_path / 'sms.csv'
    pd.DataFrame({
        'text': ['Oi, meu amigo!', 'Paga sua conta', 'Paga.sua conta',
                 'Alerta da conta', 'alerta da conta', 'Ganhe um premio!'],
        'label': ['Legitimate', 'Legitimate', 'Smishing',
                  'Smishing', 'Legitimate', 'Smishing'],
    }).to_csv(csv, index=False)
    with pytest.raises(ValueError, match='2 fingerprint groups, 4 rows'):
        read_messages(csv, text_col='text', label_col='label')
    filtered, audit = read_messages(csv, 'text', 'label', conflict_policy='exclude')
    assert filtered['target'].tolist() == [0, 1]
    assert audit['conflicting_fingerprint_groups'] == 2
    assert audit['conflicting_exact_text_groups'] == 1
    assert audit['conflicting_fingerprint_only_groups'] == 1
    assert audit['conflicting_rows_excluded'] == 4
    assert audit['conflicting_rows_by_target'] == {'ham': 2, 'spam_or_smishing': 2}
    assert audit['original_label_counts'] == {'Legitimate': 3, 'Smishing': 3}


def test_audit_only_runs_without_model(tmp_path):
    csv = tmp_path / 'external.csv'
    pd.DataFrame({'text': ['hello', 'he llo', 'you won'],
                  'label': ['Legitimate', 'Smishing', 'Smishing']}).to_csv(csv, index=False)
    out = tmp_path / 'report'
    file = Path(__file__).resolve().parents[1] / 'external_benchmark.py'
    proc = subprocess.run([sys.executable, str(file), '--csv', str(csv), '--name', 'moz_smishing',
                           '--text-col', 'text', '--label-col', 'label',
                           '--audit-only', '--output-dir', str(out)],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    audit = json.loads((out/'moz_smishing'/'conflict_audit.json').read_text())
    assert audit['conflicting_rows_excluded'] == 2
