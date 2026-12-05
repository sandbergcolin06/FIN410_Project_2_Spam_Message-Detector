"""Regression tests for external CSV parsing and overlap checking."""
import pandas as pd
import pytest
from external_benchmark import read_messages, filter_overlaps, fingerprint

def test_smishing_mapping(tmp_path):
    csv = tmp_path / "msgs.csv"
    pd.DataFrame({"label": ["Legitimate", "Smishing"], "text": ["hello", "claim prize"]}).to_csv(csv,index=False)
    messages,audit = read_messages(csv)
    assert messages["target"].tolist() == [0,1]
    assert audit["input_rows"] == 2

def test_text_overlap_removed(tmp_path):
    csv=tmp_path/"msgs.csv"
    pd.DataFrame({"label":["ham","spam"],"text":["Hello!!! world","win cash"]}).to_csv(csv,index=False)
    messages,_ = read_messages(csv)
    retained,audit = filter_overlaps(messages, pd.Series(["hello world"]))
    assert len(retained)==1
    assert audit["total_overlapping_rows_removed"]==1

def test_conflicts_raise(tmp_path):
    csv=tmp_path/"msgs.csv"
    pd.DataFrame({"label":["ham","spam"],"text":["hi there","hi.there"]}).to_csv(csv,index=False)
    with pytest.raises(ValueError,match="conflicting labels"):
        read_messages(csv)

def test_extra_reference(tmp_path):
    csv=tmp_path/"msgs.csv"
    pd.DataFrame({"label":["ham","spam"],"text":["hello","free prize"]}).to_csv(csv,index=False)
    messages,_=read_messages(csv)
    retained,audit=filter_overlaps(messages,pd.Series(["unrelated"]),[{fingerprint("free.prize")}])
    assert len(retained)==1 and audit["overlap_with_extra_references"]==1
