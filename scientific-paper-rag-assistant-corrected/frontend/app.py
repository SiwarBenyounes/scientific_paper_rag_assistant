"""Streamlit interface for reading and asking questions about research papers."""

from __future__ import annotations

import html
import json
import os
from pathlib import Path
import re
from typing import Any

from dotenv import load_dotenv
import httpx
import streamlit as st

load_dotenv()

st.set_page_config(
    page_title="Paper Companion",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


def get_api_base_url() -> str:
    """Resolve FastAPI URL from Streamlit secrets (cloud) or env vars (local)."""
    try:
        if "API_BASE_URL" in st.secrets:
            return str(st.secrets["API_BASE_URL"]).strip().rstrip("/")
    except Exception:
        pass
    return os.getenv("API_BASE_URL", "http://localhost:8000").strip().rstrip("/")


API_BASE_URL = get_api_base_url()


def api_get(path: str, timeout: float = 45.0) -> dict[str, Any]:
    with httpx.Client(base_url=API_BASE_URL, timeout=timeout) as client:
        response = client.get(path)
        response.raise_for_status()
        return response.json()


def api_post_json(path: str, payload: dict[str, Any], timeout: float = 120.0) -> dict[str, Any]:
    with httpx.Client(base_url=API_BASE_URL, timeout=timeout) as client:
        response = client.post(path, json=payload)
        if response.status_code >= 400:
            detail = response.json().get("detail", response.text) if response.content else response.text
            raise RuntimeError(f"HTTP {response.status_code}: {detail}")
        return response.json()


def api_upload_pdf(filename: str, content: bytes, timeout: float = 120.0) -> dict[str, Any]:
    with httpx.Client(base_url=API_BASE_URL, timeout=timeout) as client:
        response = client.post(
            "/papers/ingest",
            files={"file": (filename, content, "application/pdf")},
        )
        if response.status_code >= 400:
            detail = response.json().get("detail", response.text) if response.content else response.text
            raise RuntimeError(f"HTTP {response.status_code}: {detail}")
        return response.json()


def api_preview_pdf(filename: str, content: bytes, timeout: float = 180.0) -> dict[str, Any]:
    with httpx.Client(base_url=API_BASE_URL, timeout=timeout) as client:
        response = client.post(
            "/papers/preview",
            files={"file": (filename, content, "application/pdf")},
        )
        if response.status_code >= 400:
            detail = response.json().get("detail", response.text) if response.content else response.text
            raise RuntimeError(f"HTTP {response.status_code}: {detail}")
        return response.json()


def api_confirm_ingest(
    preview_id: str, *, accept_quality_warnings: bool = False
) -> dict[str, Any]:
    return api_post_json(
        "/papers/ingest/confirm",
        {
            "preview_id": preview_id,
            "accept_quality_warnings": accept_quality_warnings,
        },
        timeout=180.0,
    )


def api_delete(path: str, timeout: float = 20.0) -> dict[str, Any]:
    with httpx.Client(base_url=API_BASE_URL, timeout=timeout) as client:
        response = client.delete(path)
        response.raise_for_status()
        return response.json()


def highlight_evidence_html(text: str, query: str) -> str:
    """Escape evidence text and highlight terms from the question."""
    escaped = html.escape(text)
    ignored = {
        "what", "which", "where", "when", "were", "does", "with", "from",
        "that", "this", "have", "about", "used", "show", "using", "paper",
    }
    terms = [term for term in re.findall(r"[A-Za-z0-9._-]{3,}", query) if term.lower() not in ignored]
    if terms:
        unique_terms = sorted(set(terms), key=len, reverse=True)[:12]
        pattern = re.compile("(" + "|".join(re.escape(term) for term in unique_terms) + ")", re.IGNORECASE)
        escaped = pattern.sub(
            r'<mark style="background:#f4dfa0;color:#263746;padding:0 2px;border-radius:2px;">\1</mark>',
            escaped,
        )
    escaped = escaped.replace("\n", "<br>")
    return (
        "<div style='background:#fbfaf7;border:1px solid #e5e0d5;border-radius:6px;"
        "padding:14px;font-size:0.92rem;line-height:1.65;max-height:300px;overflow-y:auto;'>"
        f"{escaped}</div>"
    )


def format_citations_badge(answer: str) -> str:
    """Style inline paper citations consistently in Markdown answers."""
    return re.sub(
        r"(\[[^\[\]]+,\s*[^\[\]]+,\s*Pages?\s*\d+(?:-\d+)?\])",
        lambda match: f"[**`{match.group(1)}`**](#evidence-{citation_anchor_index(match.group(1))})",
        answer,
    )


def citation_anchor_index(citation: str) -> int:
    """Return stable position for a matching citation evidence card."""
    result = st.session_state.get("active_result") or {}
    for index, source in enumerate(result.get("sources") or [], start=1):
        if source.get("citation_tag") == citation:
            return index
    return 1


def load_benchmark_report() -> dict[str, Any]:
    try:
        return api_get("/evaluation/latest", timeout=10.0)
    except Exception:
        local_path = (
            Path(__file__).resolve().parent.parent
            / "evaluation"
            / "reports"
            / "latest_benchmark.json"
        )
        if local_path.exists():
            data = json.loads(local_path.read_text(encoding="utf-8"))
            data["available"] = True
            return data
        return {"available": False, "runs": []}


def show_technical_error(title: str, error: Exception) -> None:
    st.error(title)
    with st.expander("Technical details"):
        st.code(str(error), language=None)


st.markdown(
    """
    <style>
    :root {
        --ink: #243748;
        --muted: #66737d;
        --paper: #f8f7f3;
        --line: #e4e1d8;
        --accent: #8c5d36;
        --navy: #294458;
    }
    .stApp { background: var(--paper); color: var(--ink); }
    [data-testid="stHeader"] { background: rgba(248,247,243,.92); }
    [data-testid="stSidebar"] { background: #f0eee8; border-right: 1px solid var(--line); }
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 { color: var(--ink); }
    .block-container { max-width: 1180px; padding-top: 2rem; padding-bottom: 4rem; }
    h1, h2, h3 { color: var(--ink); font-family: Georgia, "Times New Roman", serif; }
    h1 { letter-spacing: -.035em; }
    h2, h3 { letter-spacing: -.018em; }
    p, label, li { color: #344653; }
    .hero {
        padding: 2.2rem 2.5rem 2rem;
        background: #fffefa;
        border: 1px solid var(--line);
        border-top: 4px solid var(--navy);
        border-radius: 8px;
        margin: .25rem 0 1.4rem;
        box-shadow: 0 5px 20px rgba(35,52,65,.035);
    }
    .eyebrow { color: var(--accent); font-size: .76rem; font-weight: 700;
        letter-spacing: .14em; text-transform: uppercase; margin-bottom: .65rem; }
    .hero-title { color: var(--ink); font-family: Georgia, "Times New Roman", serif;
        font-size: clamp(2.1rem, 4vw, 3.3rem); line-height: 1.08; margin: 0 0 .7rem; }
    .hero-copy { color: var(--muted); font-size: 1.04rem; max-width: 760px; line-height: 1.65; }
    .step-label { color: var(--accent); font-size: .74rem; font-weight: 700;
        letter-spacing: .12em; text-transform: uppercase; margin-bottom: .3rem; }
    .paper-card {
        background: #fffefa; border: 1px solid var(--line); border-radius: 8px;
        padding: 1rem 1.1rem; margin: .4rem 0 .7rem;
    }
    .source-meta { color: var(--muted); font-size: .85rem; margin-top: -.3rem; }
    div[data-testid="stForm"] { background: #fffefa; border: 1px solid var(--line);
        border-radius: 8px; padding: 1rem 1.1rem; }
    .stButton > button, .stFormSubmitButton > button,
    [data-testid="stFileUploaderDropzone"] button {
        color: #243748 !important; background: #fffefa !important;
        border: 1px solid #82909a !important; border-radius: 5px;
        font-weight: 600; min-height: 2.7rem;
    }
    .stButton > button[kind="primary"], .stFormSubmitButton > button {
        color: #ffffff !important; background: var(--navy) !important;
        border-color: var(--navy) !important;
    }
    .stButton > button[kind="primary"] *, .stFormSubmitButton > button * {
        color: #ffffff !important;
    }
    .stButton > button[kind="secondary"] *,
    [data-testid="stFileUploaderDropzone"] button * {
        color: #243748 !important;
    }
    .stButton > button:hover, [data-testid="stFileUploaderDropzone"] button:hover {
        color: #172b39 !important; border-color: var(--accent) !important;
    }
    .stButton > button[kind="primary"]:hover, .stFormSubmitButton > button:hover {
        color: #ffffff !important; background: #1f3748 !important;
    }
    .stButton > button:disabled, .stFormSubmitButton > button:disabled {
        color: #52616b !important; opacity: .72;
    }
    [data-testid="stMetric"] { background: #fffefa; padding: .85rem 1rem;
        border: 1px solid var(--line); border-radius: 7px; }
    [data-testid="stExpander"] { background: rgba(255,254,250,.72); border-color: var(--line); }
    div[data-baseweb="tag"] { background: #e7edf0; }
    .quiet { color: var(--muted); font-size: .9rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

for key, default in (
    ("qa_history", []),
    ("active_result", None),
    ("draft_question", ""),
    ("query_input", ""),
    ("last_ingested", None),
    ("last_upload_fingerprint", None),
):
    if key not in st.session_state:
        st.session_state[key] = default


# Load connection status and the user's paper library once for this page render.
health_data: dict[str, Any] | None = None
health_error: Exception | None = None
papers_list: list[dict[str, Any]] = []
try:
    health_data = api_get("/health", timeout=45.0)
    papers_list = api_get("/papers", timeout=15.0).get("papers", [])
except Exception as exc:
    health_error = exc


# Keep search scope simple; retrieval defaults stay out of the user-facing controls.
selected_paper_ids: list[str] = []
top_k = 5
use_reranker = True
with st.sidebar:
    st.markdown("### Paper Companion")
    if health_data:
        st.success("Connected to your research library")
        st.caption(
            f"{health_data['indexed_papers']} papers · {health_data['total_chunks']} evidence passages"
        )
    else:
        st.error("Research library unavailable")
        st.caption("Start the local API or check its connection, then refresh this page.")
        if health_error:
            with st.expander("Connection details"):
                st.code(str(health_error), language=None)

    st.divider()
    st.markdown("#### Search scope")
    if papers_list:
        paper_label_map = {
            f"{paper['paper_title']} · {paper['chunk_count']} passages": paper["paper_id"]
            for paper in papers_list
        }
        chosen_labels = st.multiselect(
            "Limit questions to selected papers",
            options=list(paper_label_map),
            default=[],
            help="Leave this empty to search every paper in your library.",
        )
        selected_paper_ids = [paper_label_map[label] for label in chosen_labels]
    else:
        st.caption("Upload a paper to make it available here.")

    if papers_list:
        with st.expander("Manage papers"):
            for paper in papers_list:
                st.markdown(
                    f"**{paper['paper_title']}**  \n"
                    f"<span class='quiet'>{paper['source_filename']} · {paper['max_page']} pages · "
                    f"{paper['chunk_count']} passages</span>",
                    unsafe_allow_html=True,
                )
                if st.button("Remove paper", key=f"remove_{paper['paper_id']}"):
                    try:
                        api_delete(f"/papers/{paper['paper_id']}")
                        st.rerun()
                    except Exception as exc:
                        show_technical_error("Could not remove this paper.", exc)



# Main page: upload first, then ask and review sources.
st.markdown(
    """
    <section class="hero">
      <div class="eyebrow">A thoughtful workspace for research papers</div>
      <div class="hero-title">Read closely. Ask better questions.</div>
      <div class="hero-copy">Add a paper, ask about its methods or findings, and follow every answer back to the source.
      Paper Companion uses only the papers in your library and tells you when they do not contain enough evidence.</div>
    </section>
    """,
    unsafe_allow_html=True,
)

if st.session_state.last_ingested:
    added = st.session_state.last_ingested
    st.success(
        f"Added **{added['paper_title']}** to your library · "
        f"{added['chunks_indexed']} passages · {added['table_count']} tables"
    )
    st.session_state.last_ingested = None

step_upload, step_library = st.columns([1.35, 1], gap="large")
with step_upload:
    st.markdown('<div class="step-label">Step 1 · Add a paper</div>', unsafe_allow_html=True)
    st.subheader("Upload a research paper")
    st.caption("Choose a PDF to add it to your library. Maximum file size: 25 MB.")
    uploaded_pdf = st.file_uploader(
        "Choose a PDF",
        type=["pdf"],
        label_visibility="collapsed",
        help="The paper will be prepared for search when you add it.",
    )
    if uploaded_pdf is not None:
        pdf_bytes = uploaded_pdf.getvalue()
        pdf_fingerprint = f"{uploaded_pdf.name}:{len(pdf_bytes)}:{hash(pdf_bytes)}"
        already_added = st.session_state.last_upload_fingerprint == pdf_fingerprint
        if already_added:
            st.caption("This paper has already been added.")
        elif st.button("Add paper to my library", type="primary", disabled=health_data is None):
            with st.spinner(f"Adding {uploaded_pdf.name} to your library…"):
                try:
                    result = api_upload_pdf(uploaded_pdf.name, pdf_bytes)
                    st.session_state.last_upload_fingerprint = pdf_fingerprint
                    st.session_state.last_ingested = result
                    st.rerun()
                except Exception as exc:
                    show_technical_error("We couldn’t add this PDF. Check that it opens correctly and try again.", exc)

with step_library:
    st.markdown('<div class="step-label">Your library</div>', unsafe_allow_html=True)
    st.subheader("Papers ready to explore")
    if health_data is None:
        st.info("Connect to the research library to view papers.")
    elif not papers_list:
        st.info("Your library is empty. Add a PDF to begin.")
    else:
        total_pages = sum(paper["max_page"] for paper in papers_list)
        metric_a, metric_b = st.columns(2)
        metric_a.metric("Papers", len(papers_list))
        metric_b.metric("Pages indexed", total_pages)
        for paper in papers_list[:3]:
            st.markdown(
                f"<div class='paper-card'><strong>{html.escape(paper['paper_title'])}</strong><br>"
                f"<span class='quiet'>{html.escape(paper['source_filename'])} · "
                f"{paper['max_page']} pages · {paper['chunk_count']} passages</span></div>",
                unsafe_allow_html=True,
            )
        if len(papers_list) > 3:
            st.caption(f"And {len(papers_list) - 3} more in your library. Use Search scope in the sidebar to filter.")

st.divider()
st.markdown('<div class="step-label">Step 2 · Ask</div>', unsafe_allow_html=True)
st.subheader("What would you like to understand?")
st.caption("Ask about a paper’s methods, evidence, results, or limitations. Answers include page references.")

suggested_questions = [
    "What were the main findings?",
    "How did the authors conduct the study?",
    "What limitations did the authors report?",
]
suggestion_cols = st.columns(3)
for index, (column, question) in enumerate(zip(suggestion_cols, suggested_questions)):
    with column:
        if st.button(question, key=f"suggest_{index}", use_container_width=True, disabled=not papers_list):
            st.session_state.query_input = question

with st.form("paper_question_form", clear_on_submit=False):
    query_text = st.text_area(
        "Your question",
        key="query_input",
        height=100,
        placeholder="For example: What were the primary outcomes, and on which page are they reported?",
        label_visibility="collapsed",
        disabled=not papers_list or health_data is None,
    )
    submitted = st.form_submit_button(
        "Find an answer in my papers",
        type="primary",
        disabled=not papers_list or health_data is None,
        use_container_width=True,
    )

if not papers_list and health_data is not None:
    st.caption("Upload at least one paper before asking a question.")

if submitted:
    cleaned_question = query_text.strip()
    if len(cleaned_question) < 3:
        st.warning("Please enter a little more detail so we can search your papers.")
    else:
        st.session_state.draft_question = cleaned_question
        with st.spinner("Searching your papers and checking the evidence…"):
            try:
                result = api_post_json(
                    "/query",
                    {
                        "query": cleaned_question,
                        "paper_ids": selected_paper_ids or None,
                        "top_k": top_k,
                        "use_reranker": use_reranker,
                    },
                    timeout=120.0,
                )
                st.session_state.active_result = result
                st.session_state.qa_history.insert(0, result)
                st.session_state.qa_history = st.session_state.qa_history[:10]
            except Exception as exc:
                if "429" in str(exc) or "503" in str(exc):
                    message = "The answer service is busy or temporarily out of quota. Please try again later."
                else:
                    message = "We couldn’t complete that search. Check the connection and try again."
                show_technical_error(message, exc)

active = st.session_state.active_result
if active is not None:
    st.divider()
    st.markdown('<div class="step-label">Step 3 · Review the evidence</div>', unsafe_allow_html=True)
    answer_col, source_col = st.columns([1.1, 1], gap="large")
    with answer_col:
        st.subheader("Answer")
        st.caption(f"Question: {active.get('query', '')}")
        if active.get("insufficient_evidence"):
            st.warning(
                "The papers in your library don’t provide enough evidence to answer this. "
                + (active.get("missing_information") or "Try another question or add a related paper.")
            )
        else:
            st.markdown(format_citations_badge(active.get("answer", "")))
        if active.get("cited_sources"):
            st.markdown("**Cited sources**")
            for citation in active["cited_sources"]:
                st.code(citation, language=None)
        with st.expander("Answer details"):
            first, second, third = st.columns(3)
            first.metric("Total time", f"{active.get('total_latency_ms', 0):.0f} ms")
            second.metric("Search", f"{active.get('retrieval_latency_ms', 0):.0f} ms")
            third.metric("Answer", f"{active.get('generation_latency_ms', 0):.0f} ms")

    with source_col:
        sources = active.get("sources") or []
        st.subheader(f"Evidence from your papers · {len(sources)}")
        if not sources:
            st.info("No matching passages were found in the selected papers.")
        for rank, source in enumerate(sources, start=1):
            source_kind = "Table" if source.get("chunk_type") == "table" else "Passage"
            title = f"{rank}. {source_kind} · {source.get('citation_tag', 'Paper source')}"
            st.markdown(f'<div id="evidence-{rank}"></div>', unsafe_allow_html=True)
            with st.expander(title, expanded=rank == 1):
                if source.get("chunk_type") == "table":
                    st.markdown(source.get("content", ""))
                else:
                    st.markdown(
                        highlight_evidence_html(source.get("content", ""), active.get("query", "")),
                        unsafe_allow_html=True,
                    )
                if source.get("final_score") is not None:
                    st.caption(f"Relevance score: {source['final_score']:.3f}")

if len(st.session_state.qa_history) > 1:
    with st.expander("Recent questions in this session"):
        for index, item in enumerate(st.session_state.qa_history[1:], start=1):
            if st.button(item.get("query", "Previous question")[:110], key=f"history_{index}"):
                st.session_state.active_result = item
                st.rerun()


# Keep evaluation and implementation details available without crowding the main task.
st.divider()
with st.expander("Evaluation report"):
    report = load_benchmark_report()
    if not report.get("available") or not report.get("runs"):
        st.info("No complete benchmark report is available yet.")
    else:
        st.caption(
            f"Paper: {report.get('paper_title', 'N/A')} · {report.get('dataset_size', 0)} cases · "
            f"Judge: {report.get('eval_model', 'N/A')} · {report.get('generated_at_utc', '')[:19]} UTC"
        )
        for run in report["runs"]:
            summary = run["summary"]
            st.markdown(f"**{summary.get('configuration', 'Evaluation run')}**")
            values = st.columns(5)
            values[0].metric("Faithfulness", f"{summary['faithfulness']:.3f}")
            values[1].metric("Answer relevance", f"{summary['answer_relevance']:.3f}")
            values[2].metric("Context precision", f"{summary['context_precision']:.3f}")
            values[3].metric("Citation rate", f"{summary['citation_compliance_rate']:.0%}")
            abstention = summary.get("abstention_accuracy")
            values[4].metric("Abstention", f"{abstention:.0%}" if abstention is not None else "N/A")
        cases = report["runs"][0].get("cases", [])
        if cases:
            st.dataframe(
                [
                    {
                        "Question": case["question"],
                        "Faithfulness": case["faithfulness"],
                        "Relevance": case["answer_relevance"],
                        "Context precision": case["context_precision"],
                        "Citations valid": case["citation_valid"],
                    }
                    for case in cases
                ],
                use_container_width=True,
                hide_index=True,
            )

with st.expander("How Paper Companion works"):
    st.markdown(
        """
        1. **Paper reading:** extracts sections and tables from scientific PDFs while preserving page references.
        2. **Evidence search:** combines meaning-based search with exact scientific-term matching.
        3. **Grounded answers:** uses retrieved passages to answer and cites the source pages. If the library lacks evidence, it says so.

        Advanced details: the backend uses local MiniLM embeddings, Groq generation, ChromaDB, BM25, Reciprocal Rank Fusion, and FlashRank reranking.
        """
    )

st.caption("Paper Companion · Answers are grounded in the papers in your library.")
