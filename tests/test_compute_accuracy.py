"""Tests for eval/compute_accuracy.py. Run with: python -m pytest tests"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
import compute_accuracy as ca


@pytest.mark.parametrize("text, expected", [
    ("['C', 'A', 'B']", ["C", "A", "B"]),
    ("The answer is ['C', 'A'].", ["C", "A"]),
    ("no list here", None),
])
def test_parse_list_output(text, expected):
    assert ca.parse_list_output(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("[1, 3]", [1, 3]),
    ("2", [2]),
    ("Positions [1, 3]", [1, 3]),
    ("none", None),
])
def test_parse_int_list_output(text, expected):
    assert ca.parse_int_list_output(text) == expected


def test_sequence_metrics():
    gt = ["A", "B", "C", "D"]
    assert ca.compute_sequence_metrics("['A', 'B', 'C', 'D']", gt) == (1, 1, 1)
    # Same actions with the first one moved to the end
    assert ca.compute_sequence_metrics("['B', 'C', 'D', 'A']", gt) == (0, 0.75, 1)
    assert ca.compute_sequence_metrics("not a list", gt) == (0, 0, 0)


@pytest.mark.parametrize("question_type, pred, gt, correct", [
    ("action_summary", "['a', 'B']", ["A", "B"], True),
    ("action_summary", "['B', 'A']", ["A", "B"], False),
    ("action_niah_double", "[3, 2]", [3, 2], True),
    ("action_niah_double", "[2, 3]", [3, 2], False),
    ("action_anomaly_domain_loc", "Position 3", 3, True),
    ("action_anomaly_patternbreak_loc", "4", 3, False),
])
def test_evaluate_sample(question_type, pred, gt, correct):
    assert ca.evaluate_sample(pred, gt, question_type) is correct


def test_rerun_does_not_count_the_summary_line(tmp_path):
    path = tmp_path / "out.jsonl"
    rows = [{"id": i, "answer": ["A", "B"], "model_prediction": {"message": m}}
            for i, m in enumerate(["['A', 'B']", "['B', 'A']"])]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert ca.compute_accuracy(str(path), "action_summary") == 50
    assert ca.compute_accuracy(str(path), "action_summary") == 50
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["correct"] for r in lines[:2]] == [1, 0]
    assert lines[2] == {"EM": "50.0%", "correct": 1, "total": 2, "PM": "50.0%", "LM": "75.0%", "OM": "100.0%"}
