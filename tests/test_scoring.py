from pathlib import Path

import pandas as pd
import pytest

from bbl.scoring import score_rows, summarize

ROOT = Path(__file__).resolve().parents[1]
XLSX = ROOT / "third_party/wilddoc_official/results/Qwen2.5-VL-72B-Instruct_WildDoc.xlsx"


@pytest.fixture(scope="module")
def official_72b():
    if not XLSX.exists():
        pytest.skip("run: git submodule update --init")
    return summarize(score_rows(pd.read_excel(XLSX))).set_index("bench")


def test_reproduces_released_72b_scores(official_72b):
    # values our scorer gave when it was validated against the paper (66.5 / 64.8)
    assert official_72b.loc["ChartQA", "accuracy"] == pytest.approx(66.29, abs=0.01)
    assert official_72b.loc["TableVQA", "accuracy"] == pytest.approx(64.87, abs=0.01)
    assert official_72b.loc["DocVQA", "accuracy"] == pytest.approx(81.33, abs=0.01)


def _one(index, answer, prediction):
    return score_rows(pd.DataFrame([{"index": index, "answer": answer, "prediction": prediction}]))["score"][0]


@pytest.mark.parametrize("pred,expected", [
    ("62", 1), ("63", 1),      # within 5%
    ("70", 0),
    ("62%", 0),                # official metric reads "62%" as 0.62
])
def test_chartqa_relaxed_accuracy(pred, expected):
    assert _one("ChartQA-test_human-1-0", "62", pred) == expected


@pytest.mark.parametrize("pred,official,robust", [
    ("62%", 0, 1),
    ("1 234", 0, 1),
    ("1,234", 0, 1),
    ("1 234 567", 0, 0),
    ("12 34", 0, 0),
])
def test_chartqa_format_robust(pred, official, robust):
    answer = "62" if pred.startswith("62") else "1234"
    row = score_rows(pd.DataFrame([{"index": "ChartQA-test_human-1-0", "answer": answer, "prediction": pred}]))
    assert (row["score"][0], row["score_format_robust"][0]) == (official, robust)


def test_docvqa_answer_list_is_unpacked():
    assert _one("DocVQA-val-1-0", "['itc limited', 'ITC Limited']", "ITC Limited") == 1


def test_consistency_needs_all_four_captures():
    rows = pd.DataFrame([{"index": f"ChartQA-test_human-{c}-0", "answer": "1", "prediction": "1"}
                         for c in (1, 2, 3, 4)])
    assert summarize(score_rows(rows)).loc[0, "consistency"] == 100
    assert pd.isna(summarize(score_rows(rows.iloc[:1])).loc[0, "consistency"])
