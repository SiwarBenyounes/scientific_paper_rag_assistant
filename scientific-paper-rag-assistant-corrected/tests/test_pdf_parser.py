"""Unit tests for ScientificPDFParser (Step 2)."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from backend.core.pdf_parser import ScientificPDFParser
from evaluation.stage_trace import StageTrace
from scripts.test_pdf_parser import build_sample_scientific_pdf


class TestScientificPDFParser(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.pdf_path = Path(self.tmp_dir.name) / "synthetic_rct_paper.pdf"
        build_sample_scientific_pdf(self.pdf_path)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_parses_sections_tables_and_metadata(self) -> None:
        parser = ScientificPDFParser(chunk_size=900, chunk_overlap=150, include_references=False)
        parsed = parser.parse_pdf(self.pdf_path)

        self.assertEqual(
            parsed.paper_title, "Hybrid Neural Retrieval for Clinical Trial Synthesis"
        )
        self.assertEqual(parsed.total_pages, 2)
        self.assertGreaterEqual(parsed.table_count, 1)

        # Verify expected scientific sections were detected
        joined_sections = " | ".join(parsed.sections_detected).lower()
        self.assertIn("abstract", joined_sections)
        self.assertIn("introduction", joined_sections)
        self.assertIn("methodology", joined_sections)
        self.assertIn("results", joined_sections)
        self.assertIn("discussion", joined_sections)
        # References excluded by default
        self.assertNotIn("references", joined_sections)

        # Verify hyphenation repair ("cross-\nvalidation" -> "crossvalidation" or "cross-validation")
        all_text = "\n".join(c.content for c in parsed.chunks)
        self.assertNotIn("cross-\nvalidation", all_text)

        # Verify atomic table chunk captured exact numerical metrics
        table_chunks = [c for c in parsed.chunks if c.chunk_type == "table"]
        self.assertGreaterEqual(len(table_chunks), 1)
        table_text = "\n".join(c.content for c in table_chunks)
        self.assertIn("RRF + FlashRank", table_text)
        self.assertIn("0.93 +/- 0.02", table_text)
        self.assertIn("< 0.001", table_text)

        # Verify provenance metadata & citation tags on every chunk
        for chunk in parsed.chunks:
            self.assertEqual(chunk.paper_title, parsed.paper_title)
            self.assertGreaterEqual(chunk.page_number, 1)
            self.assertIn("paper_id", chunk.metadata)
            self.assertIn("section", chunk.metadata)
            self.assertTrue(chunk.citation_tag().startswith("["))

    def test_include_references_flag(self) -> None:
        parser = ScientificPDFParser(include_references=True)
        parsed = parser.parse_pdf(self.pdf_path)
        self.assertTrue(
            any("reference" in s.lower() for s in parsed.sections_detected)
        )

    def test_layout_fallback_is_traced_without_changing_parsed_output(self) -> None:
        parser = ScientificPDFParser(chunk_size=900, chunk_overlap=150)
        with patch(
            "backend.core.pdf_parser.pymupdf4llm.to_markdown",
            side_effect=RuntimeError("mock layout conversion failure"),
        ):
            baseline = parser.parse_pdf(self.pdf_path)

        trace = StageTrace()
        with patch(
            "backend.core.pdf_parser.pymupdf4llm.to_markdown",
            side_effect=RuntimeError("mock layout conversion failure"),
        ):
            parsed = parser.parse_pdf(self.pdf_path, stage_recorder=trace)

        self.assertEqual(
            [(chunk.chunk_id, chunk.content) for chunk in parsed.chunks],
            [(chunk.chunk_id, chunk.content) for chunk in baseline.chunks],
        )
        layout_event = next(
            event for event in trace.events
            if event["stage"] == "pdf_layout_conversion"
        )
        self.assertEqual(layout_event["status"], "fallback")
        self.assertIn("mock layout conversion failure", layout_event["error"])
        self.assertTrue(any(
            event["stage"] == "pdf_native_text_extraction"
            and event["status"] == "ok"
            for event in trace.events
        ))

    def test_layout_strike_marked_section_heading_is_normalized(self) -> None:
        parser = ScientificPDFParser()
        self.assertEqual(
            parser._detect_section_header("~~Multimodal Transportation~~"),
            "Multimodal Transportation",
        )


if __name__ == "__main__":
    unittest.main()
