"""Offline tests for benchmark runner input/output validation."""

import unittest
from pathlib import Path
from unittest.mock import patch

from evaluation.run_eval import _validate_case_ids, parse_args


class TestRunEvaluationValidation(unittest.TestCase):
    def test_defaults_to_frozen_expanded_dataset(self) -> None:
        with patch("sys.argv", ["run_eval.py"]):
            args = parse_args()
        expected = (
            Path(__file__).resolve().parents[1]
            / "evaluation"
            / "test_dataset_expanded_v1.json"
        )
        self.assertEqual(args.dataset.resolve(), expected.resolve())

    def test_accepts_exact_case_ids(self) -> None:
        _validate_case_ids(
            ["q1", "q2"],
            [
                {
                    "configuration": "Dense",
                    "cases": [{"case_id": "q1"}, {"case_id": "q2"}],
                }
            ],
        )

    def test_rejects_missing_and_duplicate_case_ids(self) -> None:
        with self.assertRaisesRegex(
            RuntimeError,
            r"missing=\['q2'\].*duplicates=\['q1'\]",
        ):
            _validate_case_ids(
                ["q1", "q2"],
                [
                    {
                        "configuration": "Dense",
                        "cases": [{"case_id": "q1"}, {"case_id": "q1"}],
                    }
                ],
            )

    def test_rejects_unexpected_case_ids(self) -> None:
        with self.assertRaisesRegex(RuntimeError, r"unexpected=\['q3'\]"):
            _validate_case_ids(
                ["q1"],
                [
                    {
                        "configuration": "Dense",
                        "cases": [{"case_id": "q3"}],
                    }
                ],
            )


if __name__ == "__main__":
    unittest.main()
