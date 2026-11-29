"""Scientific PDF parsing and section-aware structural chunking pipeline.

Combines PyMuPDF4LLM (layout-aware multi-column Markdown extraction) with
pdfplumber (ruled statistical table extraction) to preserve scientific reading
order, equations, numerical tables, and per-chunk provenance metadata.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
from pathlib import Path
import re
import time
from typing import Any

import fitz  # PyMuPDF
import pdfplumber
import pymupdf4llm

from backend.config import RAG_CHUNK_SIZE, RAG_CHUNK_OVERLAP
from backend.core.stage_instrumentation import StageRecorder, timed_stage


# Common top-level scientific paper section patterns
_SECTION_KEYWORDS = (
    "abstract",
    "introduction",
    "background",
    "related work",
    "literature review",
    "preliminaries",
    "methodology",
    "methods",
    "materials and methods",
    "experimental setup",
    "experiments",
    "experimental results",
    "implementation",
    "results",
    "evaluation",
    "analysis",
    "discussion",
    "limitations",
    "conclusion",
    "conclusions",
    "future work",
    "acknowledgments",
    "acknowledgements",
    "references",
    "bibliography",
    "appendix",
    "supplementary material",
)

_MD_HEADING_RE = re.compile(r"^\s{0,3}(#{1,4})\s+(.+?)\s*$")
_NUMBERED_HEADING_RE = re.compile(
    r"^\s*(?:(?:\d+(?:\.\d+)*|[IVX]+)\.?)\s+([A-Z][A-Za-z0-9\s,\-:&/]{2,70})\s*$"
)
_BOLD_HEADING_RE = re.compile(r"^\s*\*\*([^*]{3,70})\*\*\s*$")
_STRIKE_HEADING_RE = re.compile(r"^\s*~~([^~]{3,100})~~\s*$")
_HYPHEN_WRAP_RE = re.compile(r"([A-Za-z]{2,})-\n([a-z]{2,})")

_BAD_TITLES = {
    "",
    "untitled",
    "document",
    "main",
    "paper",
    "manuscript",
    "latex",
}


@dataclass(slots=True)
class DocumentChunk:
    """Single indexable unit with full provenance metadata for citations."""

    chunk_id: str
    paper_id: str
    paper_title: str
    source_filename: str
    section: str
    page_number: int
    page_end: int
    chunk_type: str  # "text" | "table"
    chunk_index: int
    content: str
    char_count: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def citation_tag(self) -> str:
        """Canonical inline citation string expected by downstream RAG prompts."""
        page_label = (
            f"Page {self.page_number}"
            if self.page_number == self.page_end
            else f"Pages {self.page_number}-{self.page_end}"
        )
        return f"[{self.paper_title}, {self.section}, {page_label}]"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ParsedPaper:
    """Structured parse output for one scientific PDF."""

    paper_id: str
    paper_title: str
    source_filename: str
    total_pages: int
    sections_detected: list[str]
    table_count: int
    chunks: list[DocumentChunk]
    quality_warnings: list[str] = field(default_factory=list)
    processing_timings_ms: dict[str, float] = field(default_factory=dict)


def _record_recovery(
    stage_recorder: StageRecorder | None,
    stage: str,
    *,
    duration_ms: float,
    details: dict[str, Any],
    error: Exception | None = None,
) -> None:
    if stage_recorder is None:
        return
    stage_recorder.record_stage(
        stage,
        status="fallback",
        duration_ms=duration_ms,
        details=details,
        error=f"{type(error).__name__}: {error}" if error is not None else None,
    )


class ScientificPDFParser:
    """Layout-aware parser and section-boundary chunker for scientific PDFs."""

    def __init__(
        self,
        chunk_size: int = RAG_CHUNK_SIZE,
        chunk_overlap: int = RAG_CHUNK_OVERLAP,
        min_chunk_chars: int = 80,
        include_references: bool = False,
    ) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size.")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_chars = min_chunk_chars
        self.include_references = include_references

    def parse_pdf(
        self,
        pdf_path: str | Path,
        *,
        stage_recorder: StageRecorder | None = None,
    ) -> ParsedPaper:
        """Parse a scientific PDF into section-aware prose and atomic table chunks."""
        path = Path(pdf_path)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"PDF file not found: {path}")

        paper_id = self._compute_paper_id(path)
        with fitz.open(str(path)) as doc:
            total_pages = len(doc)
            if total_pages == 0:
                raise ValueError(f"PDF has 0 pages: {path}")
            paper_title = self._extract_paper_title(doc, fallback=path.stem)

        extraction_started = time.perf_counter()
        page_markdowns, layout_table_pages = self._extract_page_data(
            path,
            total_pages,
            stage_recorder=stage_recorder,
        )
        extraction_ms = (time.perf_counter() - extraction_started) * 1000
        # Native text extraction avoids a second full-page layout scan. Markdown
        # and numbered heading rules still detect conventional section titles.
        native_text_pages = total_pages > 3 and all(
            len(page_markdowns.get(page, "")) >= 80
            for page in range(1, total_pages + 1)
        )
        layout_headings = (
            {} if native_text_pages else self._extract_layout_headings(path, paper_title)
        )
        table_started = time.perf_counter()
        table_details: dict[str, Any] = {"pdf": path.name}
        with timed_stage(
            stage_recorder,
            "pdf_table_detection",
            details=table_details,
        ) as table_stage_details:
            page_tables = self._extract_page_tables(
                path,
                layout_table_pages=layout_table_pages,
                page_markdowns=page_markdowns,
                stage_recorder=stage_recorder,
            )
            table_stage_details["detected_table_count"] = sum(
                len(tables) for tables in page_tables.values()
            )
        table_detection_ms = (time.perf_counter() - table_started) * 1000

        # Build ordered section blocks without mixing distinct sections
        section_blocks: list[dict[str, Any]] = []
        current_section = "Front Matter"
        table_count = 0

        for page_num in range(1, total_pages + 1):
            raw_md = page_markdowns.get(page_num, "")
            cleaned_md = self._clean_markdown_text(raw_md)
            lines = cleaned_md.splitlines()

            buffer: list[str] = []
            table_section_for_page: str | None = None
            for line in lines:
                normalized_line = self._normalize_header_label(line)
                detected = self._detect_section_header(line) or layout_headings.get(
                    page_num, {}
                ).get(normalized_line.casefold())
                if detected:
                    if buffer:
                        text_block = "\n".join(buffer).strip()
                        if text_block:
                            section_blocks.append(
                                {
                                    "section": current_section,
                                    "page_start": page_num,
                                    "page_end": page_num,
                                    "chunk_type": "text",
                                    "text": text_block,
                                }
                            )
                        buffer.clear()
                    current_section = detected
                else:
                    # PyMuPDF4LLM places textual Markdown tables inline. Remember
                    # their section before a later References heading changes the
                    # page's final section state.
                    if line.lstrip().startswith("|") and table_section_for_page is None:
                        table_section_for_page = current_section
                    if line.lstrip().startswith("|"):
                        continue
                    if (
                        table_section_for_page is None
                        and re.search(r"\btable\b", line, re.IGNORECASE)
                    ):
                        # Ruled tables may be extracted separately from their caption.
                        # Associate them with the section where that caption appears.
                        table_section_for_page = current_section
                    buffer.append(line)

            if buffer:
                text_block = "\n".join(buffer).strip()
                if text_block:
                    section_blocks.append(
                        {
                            "section": current_section,
                            "page_start": page_num,
                            "page_end": page_num,
                            "chunk_type": "text",
                            "text": text_block,
                        }
                    )

            # Attach ruled statistical tables extracted on this page as atomic blocks
            tables_on_page = page_tables.get(page_num, [])
            table_section = table_section_for_page or current_section
            for tbl_idx, table_md in enumerate(tables_on_page, start=1):
                table_count += 1
                section_blocks.append(
                    {
                        "section": table_section,
                        "page_start": page_num,
                        "page_end": page_num,
                        "chunk_type": "table",
                        "text": f"[Table {tbl_idx} on Page {page_num} | Section: {table_section}]\n{table_md}",
                    }
                )

        merged_prose_and_tables = self._merge_adjacent_section_blocks(section_blocks)

        chunks: list[DocumentChunk] = []
        sections_seen: list[str] = []
        chunk_counter = 0

        for block in merged_prose_and_tables:
            section_name = block["section"]
            if not self.include_references and self._is_references_section(section_name):
                continue

            if section_name not in sections_seen:
                sections_seen.append(section_name)

            if block["chunk_type"] == "table":
                # Tables remain atomic so numerical columns/p-values are never split
                table_text = block["text"].strip()
                if len(table_text) >= 20:
                    chunks.append(
                        self._make_chunk(
                            paper_id=paper_id,
                            paper_title=paper_title,
                            source_filename=path.name,
                            section=section_name,
                            page_number=block["page_start"],
                            page_end=block["page_end"],
                            chunk_type="table",
                            chunk_index=chunk_counter,
                            content=table_text,
                        )
                    )
                    chunk_counter += 1
                continue

            # Split prose blocks within the same section at paragraph/sentence boundaries
            for sub_text in self._split_text_with_overlap(block["text"]):
                if len(sub_text) < self.min_chunk_chars:
                    continue
                chunks.append(
                    self._make_chunk(
                        paper_id=paper_id,
                        paper_title=paper_title,
                        source_filename=path.name,
                        section=section_name,
                        page_number=block["page_start"],
                        page_end=block["page_end"],
                        chunk_type="text",
                        chunk_index=chunk_counter,
                        content=sub_text,
                    )
                )
                chunk_counter += 1

        quality_warnings: list[str] = []
        named_sections = [section for section in sections_seen if section != "Front Matter"]
        if total_pages >= 5 and len(named_sections) < 2:
            quality_warnings.append(
                "Few section headings were recognized for a multi-page paper. "
                "Review the extracted passages before indexing."
            )
        if chunks and sum(chunk.char_count for chunk in chunks) < total_pages * 120:
            quality_warnings.append(
                "Very little text was extracted per page. The PDF may be image-based; OCR may be needed."
            )

        return ParsedPaper(
            paper_id=paper_id,
            paper_title=paper_title,
            source_filename=path.name,
            total_pages=total_pages,
            sections_detected=sections_seen,
            table_count=table_count,
            chunks=chunks,
            quality_warnings=quality_warnings,
            processing_timings_ms={
                "extraction": round(extraction_ms, 2),
                "table_detection": round(table_detection_ms, 2),
            },
        )

    def _compute_paper_id(self, path: Path) -> str:
        hasher = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                hasher.update(chunk)
        return hasher.hexdigest()[:16]

    def _extract_paper_title(self, doc: fitz.Document, fallback: str) -> str:
        meta_title = (doc.metadata or {}).get("title", "")
        cleaned_meta = re.sub(r"\s+", " ", meta_title).strip()
        if (
            cleaned_meta
            and cleaned_meta.lower() not in _BAD_TITLES
            and not cleaned_meta.lower().endswith((".pdf", ".tex", ".doc", ".docx"))
            and len(cleaned_meta) >= 8
        ):
            return cleaned_meta

        # Inspect largest font text in the upper half of Page 1
        first_page = doc[0]
        page_height = first_page.rect.height
        text_dict = first_page.get_text("dict")

        best_size = 0.0
        candidate_lines: list[tuple[float, str]] = []
        for block in text_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            bbox = block.get("bbox", (0, 0, 0, 0))
            if bbox[1] > page_height * 0.45:
                continue
            for line in block.get("lines", []):
                spans = line.get("spans", [])
                line_text = "".join(s.get("text", "") for s in spans).strip()
                if not line_text or len(line_text) < 5:
                    continue
                if line_text.lower().startswith(("arxiv:", "preprint", "published as", "proceedings")):
                    continue
                max_span_size = max((float(s.get("size", 0.0)) for s in spans), default=0.0)
                if max_span_size > best_size:
                    best_size = max_span_size
                candidate_lines.append((max_span_size, line_text))

        if candidate_lines and best_size > 0:
            title_parts = [
                text for size, text in candidate_lines if size >= best_size * 0.92
            ]
            joined = re.sub(r"\s+", " ", " ".join(title_parts)).strip()
            if len(joined) >= 8:
                return joined[:220]

        return fallback.replace("_", " ").replace("-", " ").strip()

    def _extract_page_markdowns(self, path: Path, total_pages: int) -> dict[int, str]:
        """Use PyMuPDF4LLM for layout-aware multi-column Markdown per page."""
        return self._extract_page_data(path, total_pages)[0]

    def _extract_page_data(
        self,
        path: Path,
        total_pages: int,
        *,
        stage_recorder: StageRecorder | None = None,
    ) -> tuple[dict[int, str], dict[int, list[dict[str, Any]]]]:
        """Extract native text quickly; use layout conversion for scanned PDFs."""
        # Most research PDFs already contain selectable text. Converting those
        # pages through PyMuPDF4LLM is substantially slower and adds little value
        # for retrieval. Keep the layout-aware path for image-heavy/scanned files.
        with timed_stage(
            stage_recorder,
            "pdf_native_text_extraction",
            details={"pdf": path.name},
        ) as native_stage_details:
            with fitz.open(str(path)) as doc:
                pages = {
                    idx + 1: page.get_text("text", sort=True).strip()
                    for idx, page in enumerate(doc)
                }
            native_stage_details["page_count"] = len(pages)
            native_stage_details["nonempty_page_count"] = sum(
                bool(text) for text in pages.values()
            )

        sparse_pages = sum(len(text) < 80 for text in pages.values())
        # Small papers are cheap to convert and benefit from its heading and
        # column-order heuristics; the native path matters most on long PDFs.
        if sparse_pages <= max(1, int(total_pages * 0.25)) and total_pages > 3:
            if stage_recorder is not None:
                stage_recorder.record_stage(
                    "pdf_layout_conversion",
                    status="skipped",
                    duration_ms=0.0,
                    details={
                        "pdf": path.name,
                        "reason": "native text extraction was sufficiently complete",
                    },
                )
            return pages, {}

        # A mostly scanned or mixed PDF benefits from the layout converter, which
        # may also provide table hints. Use its output for pages it can read and
        # retain native text for any page where it returns nothing.
        layout_pages: dict[int, str] = {}
        layout_table_pages: dict[int, list[dict[str, Any]]] = {}
        layout_started = time.perf_counter()
        try:
            with fitz.open(str(path)) as layout_doc:
                md_pages = pymupdf4llm.to_markdown(
                    layout_doc,
                page_chunks=True,
                write_images=False,
                show_progress=False,
                detect_bg_color=False,
                ignore_graphics=True,
            )
            for idx, item in enumerate(md_pages, start=1):
                layout_pages[idx] = (item.get("text") or "").strip()
                table_hints = item.get("tables") or []
                if table_hints:
                    layout_table_pages[idx] = table_hints
        except Exception as exc:
            _record_recovery(
                stage_recorder,
                "pdf_layout_conversion",
                duration_ms=round((time.perf_counter() - layout_started) * 1000, 3),
                details={
                    "pdf": path.name,
                    "layout_pages_completed": len(layout_pages),
                    "table_hint_page_count": len(layout_table_pages),
                    "fallback": "native text",
                },
                error=exc,
            )
            return pages, layout_table_pages

        fallback_pages = [
            page_num
            for page_num in range(1, total_pages + 1)
            if not layout_pages.get(page_num)
        ]
        layout_details = {
            "pdf": path.name,
            "layout_page_count": sum(bool(text) for text in layout_pages.values()),
            "native_fallback_page_count": len(fallback_pages),
            "table_hint_page_count": len(layout_table_pages),
        }
        layout_duration_ms = round((time.perf_counter() - layout_started) * 1000, 3)
        if fallback_pages:
            _record_recovery(
                stage_recorder,
                "pdf_layout_conversion",
                duration_ms=layout_duration_ms,
                details=layout_details,
            )
        elif stage_recorder is not None:
            stage_recorder.record_stage(
                "pdf_layout_conversion",
                status="ok",
                duration_ms=layout_duration_ms,
                details=layout_details,
            )

        for page_num, layout_text in layout_pages.items():
            if layout_text:
                pages[page_num] = layout_text

        return pages, layout_table_pages

    def _extract_layout_headings(
        self, path: Path, paper_title: str
    ) -> dict[int, dict[str, str]]:
        """Find short, visually prominent PDF lines to supplement text heading rules."""
        headings: dict[int, dict[str, str]] = {}
        with fitz.open(str(path)) as doc:
            for page_num, page in enumerate(doc, start=1):
                page_dict = page.get_text("dict")
                lines: list[dict[str, Any]] = []
                sizes: list[float] = []
                for block in page_dict.get("blocks", []):
                    if block.get("type") != 0:
                        continue
                    for line in block.get("lines", []):
                        spans = line.get("spans", [])
                        text = re.sub(
                            r"\s+", " ", "".join(span.get("text", "") for span in spans)
                        ).strip()
                        if not text:
                            continue
                        size = max(
                            (float(span.get("size", 0.0)) for span in spans),
                            default=0.0,
                        )
                        is_bold = any(
                            "bold" in str(span.get("font", "")).casefold()
                            or int(span.get("flags", 0)) & 16
                            for span in spans
                        )
                        bbox = line.get("bbox", (0, 0, 0, 0))
                        if size:
                            sizes.append(size)
                        lines.append(
                            {
                                "text": text,
                                "size": size,
                                "bold": is_bold,
                                "bbox": bbox,
                                "uppercase": text.isupper(),
                            }
                        )

                if not lines or not sizes:
                    continue
                typical_size = sorted(sizes)[len(sizes) // 2]
                previous_bottom: float | None = None
                page_headings: dict[str, str] = {}
                for line in sorted(lines, key=lambda item: (item["bbox"][1], item["bbox"][0])):
                    text = self._clean_layout_heading(line["text"])
                    words = text.split()
                    bbox = line["bbox"]
                    gap = bbox[1] - previous_bottom if previous_bottom is not None else 0.0
                    previous_bottom = max(previous_bottom or 0.0, float(bbox[3]))

                    if (
                        len(text) < 4
                        or len(text) > 100
                        or len(words) > 14
                        or text.casefold() == paper_title.casefold()
                        or text.endswith((".", ";", ",", "?", "!"))
                        or text.casefold().startswith(("figure ", "table ", "source:", "doi:"))
                    ):
                        continue

                    prominent = line["size"] >= typical_size * 1.18
                    spaced_bold = line["bold"] and gap >= typical_size * 0.45
                    standalone_caps = line["uppercase"] and len(words) <= 10
                    if prominent or spaced_bold or standalone_caps:
                        page_headings[text.casefold()] = text

                if page_headings:
                    headings[page_num] = page_headings
        return headings

    def _clean_layout_heading(self, text: str) -> str:
        """Remove common PDF-to-Markdown emphasis wrappers from heading candidates."""
        text = re.sub(r"^\s*(?:#{1,6}\s*)?", "", text)
        text = text.strip().strip("~*_`# ")
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def _extract_page_tables(
        self,
        path: Path,
        *,
        layout_table_pages: dict[int, list[dict[str, Any]]] | None = None,
        page_markdowns: dict[int, str] | None = None,
        stage_recorder: StageRecorder | None = None,
    ) -> dict[int, list[str]]:
        """Extract tables only from likely table pages, then try a text-based fallback."""
        tables_by_page: dict[int, list[str]] = {}
        layout_table_pages = layout_table_pages or {}
        page_markdowns = page_markdowns or {}

        candidate_pages = set(layout_table_pages)
        for page_num, page_text in page_markdowns.items():
            markdown_tables = self._extract_markdown_tables(page_text)
            if markdown_tables:
                tables_by_page[page_num] = markdown_tables
            if re.search(r"\btable\b", page_text, re.IGNORECASE):
                candidate_pages.add(page_num)

        # The fast line finder checks captioned/hinted pages first. Markdown tables
        # have already been handled above.
        candidate_pages.difference_update(tables_by_page)
        if candidate_pages:
            with fitz.open(str(path)) as doc:
                for page_num in sorted(candidate_pages):
                    if page_num < 1 or page_num > len(doc):
                        continue
                    page = doc[page_num - 1]
                    finder_started = time.perf_counter()
                    try:
                        finder = page.find_tables(strategy="lines")
                    except (AttributeError, TypeError, RuntimeError, ValueError) as exc:
                        _record_recovery(
                            stage_recorder,
                            "pdf_table_page_detection",
                            duration_ms=round(
                                (time.perf_counter() - finder_started) * 1000,
                                3,
                            ),
                            details={
                                "pdf": path.name,
                                "page": page_num,
                                "strategy": "lines",
                            },
                            error=exc,
                        )
                        continue
                    rendered_tables: list[str] = []
                    for table_index, table in enumerate(
                        getattr(finder, "tables", []),
                        start=1,
                    ):
                        row_count = int(getattr(table, "row_count", 0))
                        col_count = int(getattr(table, "col_count", 0))
                        if row_count < 2 or row_count > 25 or col_count < 2 or col_count > 20:
                            continue
                        extraction_started = time.perf_counter()
                        try:
                            md_table = self._table_to_markdown(table.extract())
                        except (AttributeError, RuntimeError, ValueError) as exc:
                            _record_recovery(
                                stage_recorder,
                                "pdf_table_extraction",
                                duration_ms=round(
                                    (time.perf_counter() - extraction_started) * 1000,
                                    3,
                                ),
                                details={
                                    "pdf": path.name,
                                    "page": page_num,
                                    "table_index": table_index,
                                    "strategy": "lines",
                                },
                                error=exc,
                            )
                            continue
                        if md_table and md_table not in rendered_tables:
                            rendered_tables.append(md_table)
                    if rendered_tables:
                        tables_by_page[page_num] = rendered_tables

        # Text-based PyMuPDF table detection can find borderless tables missed by
        # pdfplumber, but run it only on pages where layout analysis saw a table.
        fallback_pages = layout_table_pages.keys() - tables_by_page.keys()
        if fallback_pages:
            with fitz.open(str(path)) as doc:
                for page_num in sorted(fallback_pages):
                    page = doc[page_num - 1]
                    finder_started = time.perf_counter()
                    try:
                        finder = page.find_tables(strategy="text")
                    except (AttributeError, TypeError, RuntimeError, ValueError) as exc:
                        _record_recovery(
                            stage_recorder,
                            "pdf_table_page_detection",
                            duration_ms=round(
                                (time.perf_counter() - finder_started) * 1000,
                                3,
                            ),
                            details={
                                "pdf": path.name,
                                "page": page_num,
                                "strategy": "text",
                            },
                            error=exc,
                        )
                        continue
                    rendered_tables: list[str] = []
                    for table_index, table in enumerate(
                        getattr(finder, "tables", []),
                        start=1,
                    ):
                        bbox = getattr(table, "bbox", None)
                        row_count = int(getattr(table, "row_count", 0))
                        col_count = int(getattr(table, "col_count", 0))
                        if not bbox or row_count < 2 or row_count > 25 or col_count < 2 or col_count > 20:
                            continue
                        table_area = max(0.0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
                        page_area = page.rect.width * page.rect.height
                        if table_area > page_area * 0.55 or bbox[3] - bbox[1] > page.rect.height * 0.65:
                            continue
                        extraction_started = time.perf_counter()
                        try:
                            md_table = self._table_to_markdown(table.extract())
                        except (AttributeError, RuntimeError, ValueError) as exc:
                            _record_recovery(
                                stage_recorder,
                                "pdf_table_extraction",
                                duration_ms=round(
                                    (time.perf_counter() - extraction_started) * 1000,
                                    3,
                                ),
                                details={
                                    "pdf": path.name,
                                    "page": page_num,
                                    "table_index": table_index,
                                    "strategy": "text",
                                },
                                error=exc,
                            )
                            continue
                        if md_table and md_table not in rendered_tables:
                            rendered_tables.append(md_table)
                    if rendered_tables:
                        tables_by_page[page_num] = rendered_tables

        # Keep pdfplumber as a fallback only when PyMuPDF4LLM explicitly marked a
        # page as tabular and PyMuPDF could not reconstruct it.
        fallback_pages = layout_table_pages.keys() - tables_by_page.keys()
        if fallback_pages:
            with pdfplumber.open(str(path)) as pdf:
                for page_num in sorted(fallback_pages):
                    if 1 <= page_num <= len(pdf.pages):
                        rendered_tables = [
                            md
                            for raw in (pdf.pages[page_num - 1].extract_tables() or [])
                            if (md := self._table_to_markdown(raw))
                        ]
                        if rendered_tables:
                            tables_by_page[page_num] = rendered_tables
        return tables_by_page

    def _extract_markdown_tables(self, page_text: str) -> list[str]:
        """Convert contiguous pipe-delimited Markdown rows into atomic tables."""
        table_lines: list[str] = []
        tables: list[str] = []

        def flush() -> None:
            nonlocal table_lines
            if len(table_lines) >= 2:
                rows = [
                    [cell.strip() for cell in line.strip().strip("|").split("|")]
                    for line in table_lines
                ]
                rows = [
                    row
                    for row in rows
                    if not all(
                        re.fullmatch(r":?-{3,}:?", cell.replace(" ", ""))
                        for cell in row
                    )
                ]
                table = self._table_to_markdown(rows)
                if table:
                    tables.append(table)
            table_lines = []

        for line in page_text.splitlines():
            stripped = line.strip()
            if stripped.startswith("|") and stripped.count("|") >= 2:
                table_lines.append(stripped)
            else:
                flush()
        flush()
        return tables

    def _table_to_markdown(self, raw_table: list[list[str | None]]) -> str | None:
        if not raw_table or len(raw_table) < 2:
            return None

        cleaned_rows: list[list[str]] = []
        for row in raw_table:
            if not row:
                continue
            cleaned_cells = [
                re.sub(r"\s+", " ", (cell or "")).strip().replace("|", "\\|")
                for cell in row
            ]
            if any(cleaned_cells):
                cleaned_rows.append(cleaned_cells)

        if len(cleaned_rows) < 2:
            return None

        col_count = max(len(r) for r in cleaned_rows)
        if col_count < 2:
            return None

        normalized_rows = [r + [""] * (col_count - len(r)) for r in cleaned_rows]
        header = normalized_rows[0]
        separator = ["---"] * col_count
        body = normalized_rows[1:]

        lines = [
            "| " + " | ".join(header) + " |",
            "| " + " | ".join(separator) + " |",
        ]
        for row in body:
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join(lines)

    def _clean_markdown_text(self, text: str) -> str:
        if not text:
            return ""
        # Normalize line endings
        cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
        # Fix soft hyphenation across line breaks without touching math operators
        cleaned = _HYPHEN_WRAP_RE.sub(r"\1\2", cleaned)
        # Collapse 3+ newlines into double newlines
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip()

    def _detect_section_header(self, line: str) -> str | None:
        stripped = line.strip()
        if not stripped or len(stripped) > 90:
            return None

        # 1. Markdown heading (# Abstract, ## 2. Methodology)
        md_match = _MD_HEADING_RE.match(stripped)
        if md_match:
            candidate = self._normalize_header_label(md_match.group(2))
            if candidate:
                return candidate

        # 2. Standalone bold heading (**Abstract**, **3. Results**)
        bold_match = _BOLD_HEADING_RE.match(stripped)
        if bold_match:
            candidate = self._normalize_header_label(bold_match.group(1))
            if self._looks_like_scientific_heading(candidate):
                return candidate

        # Some PDF layout exports wrap prominent headings in strike markers.
        strike_match = _STRIKE_HEADING_RE.match(stripped)
        if strike_match:
            candidate = self._normalize_header_label(strike_match.group(1))
            if len(candidate.split()) <= 14 and not candidate.endswith((".", ";", "?", "!")):
                return candidate

        # 3. Numbered heading (1. Introduction, 3.2 Statistical Analysis, II. Methods)
        num_match = _NUMBERED_HEADING_RE.match(stripped)
        if num_match:
            candidate = self._normalize_header_label(stripped)
            if len(candidate.split()) <= 9:
                return candidate

        # 4. Exact uppercase/titlecase canonical section name on its own line
        bare = self._normalize_header_label(stripped)
        if bare.lower() in _SECTION_KEYWORDS:
            return bare.title() if bare.isupper() else bare

        return None

    def _normalize_header_label(self, raw: str) -> str:
        text = raw.strip().strip("~*_`#").strip()
        text = re.sub(r"\s+", " ", text)
        parts = text.split()
        if len(parts) >= 4 and all(len(part) == 1 and part.isalpha() for part in parts):
            text = "".join(parts)
        return text

    def _looks_like_scientific_heading(self, candidate: str) -> bool:
        lower = candidate.lower().lstrip("0123456789.ivx ")
        if any(lower.startswith(kw) for kw in _SECTION_KEYWORDS):
            return True
        return bool(_NUMBERED_HEADING_RE.match(candidate))

    def _is_references_section(self, section_name: str) -> bool:
        lower = section_name.lower()
        return "reference" in lower or "bibliography" in lower

    def _merge_adjacent_section_blocks(
        self, blocks: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Merge consecutive prose blocks belonging to the same section across pages."""
        merged: list[dict[str, Any]] = []
        for block in blocks:
            if (
                merged
                and block["chunk_type"] == "text"
                and merged[-1]["chunk_type"] == "text"
                and merged[-1]["section"] == block["section"]
            ):
                merged[-1]["text"] += "\n\n" + block["text"]
                merged[-1]["page_end"] = max(merged[-1]["page_end"], block["page_end"])
            else:
                merged.append(dict(block))
        return merged

    def _split_text_with_overlap(self, text: str) -> list[str]:
        """Split section text cleanly on paragraph and sentence boundaries."""
        text = text.strip()
        if not text:
            return []
        if len(text) <= self.chunk_size:
            return [text]

        paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
        units: list[str] = []
        for para in paragraphs:
            if len(para) <= self.chunk_size:
                units.append(para)
            else:
                # Split overly long paragraphs at sentence boundaries
                sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])", para)
                for sent in sentences:
                    sent = sent.strip()
                    if len(sent) <= self.chunk_size:
                        units.append(sent)
                    else:
                        # Hard fallback slice for pathological unpunctuated blocks
                        for start in range(0, len(sent), self.chunk_size - self.chunk_overlap):
                            units.append(sent[start : start + self.chunk_size].strip())

        chunks: list[str] = []
        current: list[str] = []
        current_len = 0

        for unit in units:
            sep_len = 2 if current else 0
            if current and current_len + sep_len + len(unit) > self.chunk_size:
                chunk_text = "\n\n".join(current).strip()
                chunks.append(chunk_text)

                # Build overlap tail from the end of the previous chunk
                overlap_text = chunk_text[-self.chunk_overlap :].strip()
                # Snap overlap start to a whitespace boundary so words aren't severed
                first_space = overlap_text.find(" ")
                if first_space != -1 and len(overlap_text) > 40:
                    overlap_text = overlap_text[first_space + 1 :].strip()

                current = [overlap_text, unit] if overlap_text else [unit]
                current_len = sum(len(x) for x in current) + 2 * (len(current) - 1)
            else:
                current.append(unit)
                current_len += sep_len + len(unit)

        if current:
            final_chunk = "\n\n".join(current).strip()
            if final_chunk:
                chunks.append(final_chunk)

        return chunks

    def _make_chunk(
        self,
        *,
        paper_id: str,
        paper_title: str,
        source_filename: str,
        section: str,
        page_number: int,
        page_end: int,
        chunk_type: str,
        chunk_index: int,
        content: str,
    ) -> DocumentChunk:
        chunk_id = f"{paper_id}_{chunk_type}_{chunk_index:04d}"
        metadata = {
            "paper_id": paper_id,
            "paper_title": paper_title,
            "source_filename": source_filename,
            "section": section,
            "page_number": page_number,
            "page_end": page_end,
            "chunk_type": chunk_type,
            "chunk_index": chunk_index,
        }
        return DocumentChunk(
            chunk_id=chunk_id,
            paper_id=paper_id,
            paper_title=paper_title,
            source_filename=source_filename,
            section=section,
            page_number=page_number,
            page_end=page_end,
            chunk_type=chunk_type,
            chunk_index=chunk_index,
            content=content,
            char_count=len(content),
            metadata=metadata,
        )

