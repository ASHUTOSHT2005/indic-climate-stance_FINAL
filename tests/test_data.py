import pandas as pd
import pytest

from src.training_data import prepare, split_groups


def test_synthetic_and_groups():
    df = pd.DataFrame(
        {
            "clean_text": [
                "Sample Pro article on climate",
                "A",
                " a ",
                "B",
                "C",
                "D",
                "E",
                "F",
                "G",
                "H",
            ],
            "label": ["Pro"] * 10,
            "duplicate_group": ["", "g1", "g2", "g2;g3", "g3", "", "", "", "", ""],
            "label_method": ["sample_provenance"]
            + ["real"] * 8
            + ["sample_provenance"],
        }
    )
    clean = prepare(df)
    assert clean.clean_text.tolist() == list("ABCDEFG")
    assert clean.split_group.iloc[:3].nunique() == 1
    a, b = split_groups(clean, 42)
    assert set(a.split_group).isdisjoint(b.split_group)
    assert set(a.clean_text).isdisjoint(b.clean_text)


def test_conflict():
    with pytest.raises(ValueError, match="Conflicting"):
        prepare(pd.DataFrame({"clean_text": ["x", " X "], "label": ["Pro", "Anti"]}))
