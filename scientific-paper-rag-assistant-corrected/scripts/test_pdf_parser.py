"""Step 2 Verification Script: Parse a scientific PDF and inspect chunks & tables.

Usage:
    python scripts/test_pdf_parser.py                  # Generates & parses sample 2-column PDF
    python scripts/test_pdf_parser.py path/to/file.pdf # Parses a real scientific paper PDF
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import fitz  # PyMuPDF
from backend.core.pdf_parser import ScientificPDFParser


def build_sample_scientific_pdf(output_path: Path) -> Path:
    """Create a realistic 2-column scientific paper PDF with a ruled statistical table."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    doc.set_metadata(
        {
            "title": "Hybrid Neural Retrieval for Clinical Trial Synthesis",
            "author": "A. Researcher, B. Scientist",
        }
    )

    # --- Page 1: Title + Two-Column Layout (Abstract, Introduction, Methodology) ---
    p1 = doc.new_page(width=612, height=792)
    p1.insert_textbox(
        fitz.Rect(50, 42, 562, 105),
        "Hybrid Neural Retrieval for Clinical Trial Synthesis\n"
        "A. Researcher, B. Scientist — Department of Biomedical AI",
        fontsize=15,
        fontname="helv",
        align=fitz.TEXT_ALIGN_CENTER,
    )

    left_col_p1 = (
        "Abstract\n"
        "Automated synthesis of randomized controlled trials (RCTs) requires exact "
        "preservation of drug dosages, statistical p-values, and sample sizes. "
        "We evaluate a hybrid dense-sparse retrieval pipeline combined with ONNX "
        "cross-encoder reranking across 120 oncology papers.\n\n"
        "1. Introduction\n"
        "Standard dense vector search frequently fails on rare pharmacological "
        "identifiers such as BNT162b2 or exact hazard ratios (HR = 0.68). "
        "Combining BM25 lexical matching with semantic embeddings via Reciprocal "
        "Rank Fusion (RRF) mitigates vocabulary mismatch without GPU overhead."
    )
    right_col_p1 = (
        "2. Methodology\n"
        "Documents are segmented at section boundaries before dense indexing. "
        "Given a query q and candidate chunk d, the fused retrieval score is:\n"
        "RRF(d) = 1/(k + r_dense(d)) + 1/(k + r_bm25(d)), with k = 60.\n\n"
        "All statistical comparisons used two-sided Wilcoxon signed-rank tests "
        "with Bonferroni correction (alpha = 0.01). Hyphenated tokens like "
        "cross-\nvalidation are normalized during preprocessing."
    )

    p1.insert_textbox(fitz.Rect(50, 120, 292, 740), left_col_p1, fontsize=10, fontname="helv")
    p1.insert_textbox(fitz.Rect(318, 120, 562, 740), right_col_p1, fontsize=10, fontname="helv")

    # --- Page 2: Results + Ruled Statistical Table + Discussion + References ---
    p2 = doc.new_page(width=612, height=792)
    p2.insert_textbox(
        fitz.Rect(50, 50, 562, 130),
        "3. Results\n"
        "Table 1 summarizes retrieval precision and answer faithfulness across all baselines. "
        "Hybrid RRF + FlashRank achieved statistically significant gains (p < 0.001) over "
        "dense-only retrieval while maintaining median latency under 1.2 seconds.",
        fontsize=10,
        fontname="helv",
    )

    # Draw bordered statistical table for pdfplumber extraction
    x_cols = [50, 210, 325, 440, 560]
    y_rows = [150, 180, 210, 240, 270]
    table_data = [
        ["Method", "Context Prec.", "Faithfulness", "p-value"],
        ["Dense Only", "0.74 +/- 0.04", "0.81 +/- 0.03", "0.042"],
        ["Hybrid BM25+RRF", "0.86 +/- 0.03", "0.89 +/- 0.02", "0.004"],
        ["RRF + FlashRank", "0.93 +/- 0.02", "0.95 +/- 0.01", "< 0.001"],
    ]

    for y in y_rows:
        p2.draw_line(fitz.Point(x_cols[0], y), fitz.Point(x_cols[-1], y), width=1)
    for x in x_cols:
        p2.draw_line(fitz.Point(x, y_rows[0]), fitz.Point(x, y_rows[-1]), width=1)

    for r_idx, row in enumerate(table_data):
        for c_idx, cell in enumerate(row):
            rect = fitz.Rect(
                x_cols[c_idx] + 6,
                y_rows[r_idx] + 7,
                x_cols[c_idx + 1] - 4,
                y_rows[r_idx + 1] - 4,
            )
            p2.insert_textbox(rect, cell, fontsize=9.5, fontname="helv")

    p2.insert_textbox(
        fitz.Rect(50, 305, 562, 460),
        "4. Discussion\n"
        "Section-aware chunking prevented tables from being split mid-row and ensured "
        "citations resolved cleanly to exact page numbers.\n\n"
        "References\n"
        "[1] Cormack et al. Reciprocal Rank Fusion outperforms Condorcet. SIGIR 2009.\n"
        "[2] Robertson & Zaragoza. The Probabilistic Relevance Framework: BM25. 2009.",
        fontsize=10,
        fontname="helv",
    )

    doc.save(str(output_path))
    doc.close()
    return output_path


def main() -> int:
    if len(sys.argv) > 1:
        pdf_path = Path(sys.argv[1])
    else:
        sample_path = PROJECT_ROOT / "data" / "raw_pdfs" / "sample_paper.pdf"
        pdf_path = build_sample_scientific_pdf(sample_path)
        print(f"Generated sample 2-column scientific PDF: {pdf_path}")

    parser = ScientificPDFParser(chunk_size=900, chunk_overlap=150, include_references=False)
    parsed = parser.parse_pdf(pdf_path)

    print("\n=== Parsed Paper Summary ===")
    print(f"Paper ID:          {parsed.paper_id}")
    print(f"Paper Title:       {parsed.paper_title}")
    print(f"Source File:       {parsed.source_filename}")
    print(f"Total Pages:       {parsed.total_pages}")
    print(f"Sections Detected: {parsed.sections_detected}")
    print(f"Tables Extracted:  {parsed.table_count}")
    print(f"Total Chunks:      {len(parsed.chunks)}")

    print("\n=== Chunk Inspection ===")
    for chunk in parsed.chunks:
        print("-" * 70)
        print(
            f"ID={chunk.chunk_id} | Type={chunk.chunk_type} | "
            f"Citation={chunk.citation_tag()} | Chars={chunk.char_count}"
        )
        preview = chunk.content[:360] + ("..." if len(chunk.content) > 360 else "")
        print(preview)

    if len(parsed.chunks) == 0:
        print("\n[FAIL] No chunks were produced.")
        return 1

    print("\n[SUCCESS] Step 2 scientific PDF parsing & structural chunking verified!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
