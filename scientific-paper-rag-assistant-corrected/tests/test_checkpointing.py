import json
import tempfile
import unittest
from pathlib import Path

from evaluation.checkpointing import atomic_write_json, load_checkpoint


class CheckpointTests(unittest.TestCase):
    def test_atomic_write_and_matching_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.json"
            payload = {
                "dataset_sha256": "abc", "top_k": 4,
                "pdf_files": ["paper.pdf"],
                "results": [{"id": "q1", "answer": "saved"}],
            }
            atomic_write_json(path, payload)
            rows = load_checkpoint(
                path, dataset_sha256="abc", top_k=4, pdf_files=["paper.pdf"]
            )
            self.assertEqual(rows["q1"]["answer"], "saved")

    def test_rejects_changed_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.json"
            atomic_write_json(path, {
                "dataset_sha256": "abc", "top_k": 4,
                "pdf_files": ["paper.pdf"], "results": [],
            })
            with self.assertRaisesRegex(ValueError, "do not match"):
                load_checkpoint(
                    path, dataset_sha256="different", top_k=4,
                    pdf_files=["paper.pdf"],
                )


if __name__ == "__main__":
    unittest.main()
