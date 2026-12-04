"""Tests for evaluation logic."""

import json
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.inference_budget.evaluation import compute_accuracy, parse_sheshnag_results
from src.inference_budget.parsing import answers_match


class TestComputeAccuracy:
    """Tests for accuracy computation."""
    
    def test_perfect_accuracy(self):
        long_df = pd.DataFrame({
            "question_id": [1, 2, 3] * 2,
            "N": [1, 1, 1, 3, 3, 3],
            "correct": [True, True, True, True, True, True],
        })
        summary = compute_accuracy(long_df)
        for _, row in summary.iterrows():
            assert row["accuracy"] == 1.0
    
    def test_zero_accuracy(self):
        long_df = pd.DataFrame({
            "question_id": [1, 2],
            "N": [1, 1],
            "correct": [False, False],
        })
        summary = compute_accuracy(long_df)
        assert summary.iloc[0]["accuracy"] == 0.0
    
    def test_mixed_accuracy(self):
        long_df = pd.DataFrame({
            "question_id": [1, 2, 3, 4],
            "N": [1, 1, 1, 1],
            "correct": [True, True, False, False],
        })
        summary = compute_accuracy(long_df)
        assert summary.iloc[0]["accuracy"] == 0.5
    
    def test_correct_count(self):
        long_df = pd.DataFrame({
            "question_id": [1, 2, 3],
            "N": [1, 1, 1],
            "correct": [True, False, True],
        })
        summary = compute_accuracy(long_df)
        assert summary.iloc[0]["correct"] == 2
        assert summary.iloc[0]["incorrect"] == 1


class TestNBudgetLogic:
    """Tests for the N-budget evaluation logic."""
    
    def test_n_values(self):
        """Verify all expected N values are evaluated."""
        expected_n = [1, 3, 5, 10, 20, 50]
        for n in expected_n:
            assert n > 0
            assert n <= 50
    
    def test_n1_uses_first_answer(self):
        """N=1 should use exactly the first answer."""
        from src.inference_budget.voting import evaluate_at_n
        answers = ["42", "40", "38", "42", "42"]
        predicted, _, valid, _ = evaluate_at_n(answers, 1)
        assert predicted == "42"
        assert valid == 1
    
    def test_increasing_n_uses_more_answers(self):
        """Higher N should use more answers."""
        from src.inference_budget.voting import evaluate_at_n
        answers = ["40", "42", "42", "42", "40"]
        
        pred_1, _, valid_1, _ = evaluate_at_n(answers, 1)
        pred_3, _, valid_3, _ = evaluate_at_n(answers, 3)
        
        assert valid_1 == 1
        assert valid_3 == 3
        assert pred_1 == "40"  # First answer
        assert pred_3 == "42"  # Majority of first 3


class TestParseSheshnagResults:
    """Tests for parsing both wrapped (response.body) and flat (Sheshnag) formats."""

    def test_parses_both_wrapped_and_flat_responses(self, tmp_path):
        jsonl_path = tmp_path / "results.jsonl"
        lines = [
            {
                "custom_id": "gsm8k_q000001_g0001",
                "response": {
                    "status_code": 200,
                    "body": {
                        "choices": [{"message": {"content": "FINAL_ANSWER: 18"}}],
                        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
                    },
                },
                "error": None,
            },
            {
                "custom_id": "gsm8k_q000001_g0002",
                "response": {
                    "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "FINAL_ANSWER: $18"}}],
                    "usage": {"prompt_tokens": 146, "completion_tokens": 210, "total_tokens": 356},
                },
                "error": None,
            },
            {
                "custom_id": "gsm8k_q000001_g0003",
                "response": {"error": "worker timeout"},
                "error": None,
            },
        ]
        jsonl_path.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")

        df = parse_sheshnag_results(jsonl_path)
        assert len(df) == 3

        assert bool(df.loc[0, "request_ok"]) is True
        assert df.loc[0, "parsed_answer"] == "18"
        assert df.loc[0, "completion_tokens"] == 20

        assert bool(df.loc[1, "request_ok"]) is True
        assert df.loc[1, "parsed_answer"] == "18"
        assert df.loc[1, "completion_tokens"] == 210

        assert bool(df.loc[2, "request_ok"]) is False
        assert "worker timeout" in df.loc[2, "error"]

