"""Run the reproducible four-way RAG evaluation benchmark.

Usage:
    python evaluation/run_eval.py
    python evaluation/run_eval.py --pdf path/to/paper.pdf --dataset path/to/qa.json
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import inspect
from pathlib import Path
import json
import random
import re
import sys
import tempfile
from uuid import uuid4

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import (
    get_settings,
    RAG_CHUNK_SIZE,
    RAG_CHUNK_OVERLAP,
    RAG_INCLUDE_REFERENCES,
)
from backend.core.groq_client import GroqGenerator
from backend.core.local_embedder import SentenceTransformerEmbedder
from backend.core.pdf_parser import ScientificPDFParser
from backend.core.rag_pipeline import ScientificRAGPipeline
from backend.core.retriever import HybridRetriever
from evaluation.stage_trace import StageTrace
from backend.core.stage_instrumentation import timed_stage
from evaluation.comprehensive import (
    ComprehensiveRAGEvaluator,
    _GenerationJudgeSchema,
    build_report,
    render_comprehensive_report,
    paired_bootstrap_comparison,
    write_case_csv,
    write_charts,
    write_summary_csv,
)
from backend.core.rag_pipeline import _GroundedAnswerSchema, _SYSTEM_INSTRUCTION


DENSE_CANDIDATE_LIMIT = 20
BM25_CANDIDATE_LIMIT = 20
RERANK_CANDIDATE_LIMIT = 15
RRF_CONSTANT = 60
FLASHRANK_MODEL = "ms-marco-MiniLM-L-12-v2"
FLASHRANK_MAX_LENGTH = 512


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _write_run_failure(
    run_dir: Path,
    *,
    run_id: str,
    error: Exception,
    trace: StageTrace,
    dataset_path: Path,
) -> None:
    failure = trace.first_failure()
    (run_dir / "run_failure.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "dataset_path": str(dataset_path),
                "failure_stage": failure["stage"] if failure else "run_setup",
                "error": f"{type(error).__name__}: {error}",
                "stages": trace.events,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _validate_case_ids(
    expected_question_ids: list[str],
    runs: list[dict],
) -> None:
    expected = set(expected_question_ids)
    if len(expected) != len(expected_question_ids):
        raise ValueError("Expected evaluation question IDs must be unique.")

    for run in runs:
        actual_ids = [str(case["case_id"]) for case in run["cases"]]
        counts = Counter(actual_ids)
        duplicates = sorted(case_id for case_id, count in counts.items() if count > 1)
        actual = set(actual_ids)
        missing = sorted(expected - actual)
        unexpected = sorted(actual - expected)
        if missing or unexpected or duplicates or len(actual_ids) != len(expected_question_ids):
            raise RuntimeError(
                f"{run['configuration']} case IDs do not match the evaluation dataset: "
                f"missing={missing}, unexpected={unexpected}, duplicates={duplicates}."
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the comprehensive RAG benchmark.")
    parser.add_argument(
        "--pdf",
        type=Path,
        nargs="+",
        default=[PROJECT_ROOT / "data" / "raw_pdfs" / "sample_paper.pdf"],
        help="One or more verified evaluation PDFs.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "test_dataset_expanded_v1.json",
        help="Evaluation dataset containing verified ground truth.",
    )
    parser.add_argument("--top-k", type=int, default=4)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = get_settings()
    settings.validate_api_key()
    if not args.dataset.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {args.dataset}")
    for pdf_path in args.pdf:
        if not pdf_path.exists():
            raise FileNotFoundError(f"Evaluation PDF not found: {pdf_path}")

    dataset_bytes = args.dataset.read_bytes()
    dataset = json.loads(dataset_bytes)
    if not isinstance(dataset, list) or not dataset:
        raise ValueError("Evaluation dataset must be a non-empty JSON list.")
    question_ids = [str(item.get("id", "")) for item in dataset]
    if any(not item_id for item_id in question_ids) or len(set(question_ids)) != len(question_ids):
        raise ValueError("Every evaluation case must have a unique, non-empty id.")
    for item in dataset:
        if not item.get("question") or not item.get("ground_truth"):
            raise ValueError(f"Case {item.get('id', '<unknown>')} is missing its question or ground truth.")

    run_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "_"
        + uuid4().hex[:8]
    )
    run_dir = PROJECT_ROOT / "evaluation" / "reports" / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    run_trace = StageTrace()

    parser = ScientificPDFParser(
        chunk_size=RAG_CHUNK_SIZE,
        chunk_overlap=RAG_CHUNK_OVERLAP,
        include_references=RAG_INCLUDE_REFERENCES,
    )
    try:
        with timed_stage(
            run_trace,
            "pdf_processing",
            details={"pdf_files": [path.name for path in args.pdf]},
        ):
            parsed_papers = [
                parser.parse_pdf(pdf_path, stage_recorder=run_trace)
                for pdf_path in args.pdf
            ]
    except Exception as exc:
        _write_run_failure(
            run_dir,
            run_id=run_id,
            error=exc,
            trace=run_trace,
            dataset_path=args.dataset,
        )
        raise
    def normalized_section(section: str) -> str:
        return re.sub(
            r"^\s*(?:\d+(?:\.\d+)*|[IVX]+)\.?\s+", "", section.casefold()
        ).strip()

    corpus_sections = {
        normalized_section(chunk.section)
        for paper in parsed_papers
        for chunk in paper.chunks
    }
    corpus_chunk_sections = {
        chunk.chunk_id: normalized_section(chunk.section)
        for paper in parsed_papers
        for chunk in paper.chunks
    }
    for item in dataset:
        status = item.get(
            "evidence_status",
            "unanswerable"
            if item.get("expected_insufficient_evidence", False)
            else "complete",
        )
        strict_chunk_labels = "evidence_status" in item
        if status not in {"complete", "partial", "unanswerable"}:
            raise ValueError(f"Case {item['id']} has invalid evidence_status {status!r}.")
        expected_sections = item.get("expected_sections") or (
            [item["expected_section"]] if item.get("expected_section") else []
        )
        for expected_section in expected_sections:
            if normalized_section(str(expected_section)) not in corpus_sections:
                raise ValueError(
                    f"Case {item['id']} expects section {expected_section!r}, "
                    "which is absent from the evaluation PDF corpus."
                )
        relevant_ids = item.get("relevant_chunk_ids", [])
        if status == "unanswerable":
            if relevant_ids or expected_sections:
                raise ValueError(
                    f"Unanswerable case {item['id']} must not have retrieval labels."
                )
            continue
        if not item.get("ground_truth") or not expected_sections:
            raise ValueError(
                f"Answerable case {item['id']} needs a reference answer and expected sections."
            )
        if strict_chunk_labels and not relevant_ids:
            raise ValueError(
                f"Answerable case {item['id']} needs manually verified relevant chunk IDs."
            )
        for chunk_id in relevant_ids:
            if chunk_id not in corpus_chunk_sections:
                raise ValueError(
                    f"Case {item['id']} references unknown chunk ID {chunk_id!r}."
                )
            if corpus_chunk_sections[chunk_id] not in {
                normalized_section(str(section)) for section in expected_sections
            }:
                raise ValueError(
                    f"Chunk {chunk_id!r} does not belong to an expected section "
                    f"for case {item['id']}."
                )
    generator = GroqGenerator(settings=settings, temperature=0.0)
    embedder = SentenceTransformerEmbedder(settings=settings)
    embedder.warmup()

    configurations = [
        ("Dense", "dense", False),
        ("BM25", "bm25", False),
        ("Hybrid RRF", "hybrid", False),
        ("Hybrid RRF + FlashRank", "hybrid", True),
    ]
    runs: list[dict] = []
    evaluation_seed = 20250308
    reports_dir = run_dir
    comparison_settings = {
        "retrieval": {
            "top_k": args.top_k,
            "dense_candidate_limit": DENSE_CANDIDATE_LIMIT,
            "bm25_candidate_limit": BM25_CANDIDATE_LIMIT,
            "rerank_candidate_limit": RERANK_CANDIDATE_LIMIT,
            "rrf_constant": RRF_CONSTANT,
        },
        "generation": {
            "model": settings.groq_generation_model,
            "temperature": 0.0,
            "response_mime_type": "application/json",
            "prompt_template_sha256": _sha256_text(
                inspect.getsource(ScientificRAGPipeline._build_prompt)
            ),
            "system_instruction_sha256": _sha256_text(_SYSTEM_INSTRUCTION),
            "schema_sha256": _sha256_text(json.dumps(
                _GroundedAnswerSchema.model_json_schema(),
                sort_keys=True,
                separators=(",", ":"),
            )),
        },
        "judge": {
            "model": settings.groq_judge_model,
            "temperature": 0.0,
            "response_mime_type": "application/json",
            "prompt_template_sha256": _sha256_text(
                inspect.getsource(ComprehensiveRAGEvaluator._judge_generation)
            ),
            "schema_sha256": _sha256_text(json.dumps(
                _GenerationJudgeSchema.model_json_schema(),
                sort_keys=True,
                separators=(",", ":"),
            )),
        },
        "reranker": {
            "model": FLASHRANK_MODEL,
            "max_length": FLASHRANK_MAX_LENGTH,
        },
    }
    corpus_manifest = [
        {
            "source_pdf": pdf_path.name,
            "pdf_sha256": hashlib.sha256(pdf_path.read_bytes()).hexdigest(),
            "paper_id": paper.paper_id,
            "paper_title": paper.paper_title,
            "chunk_count": len(paper.chunks),
        }
        for pdf_path, paper in zip(args.pdf, parsed_papers)
    ]
    corpus_fingerprint = hashlib.sha256(
        json.dumps(
            [
                {
                    "chunk_id": chunk.chunk_id,
                    "content": chunk.content,
                    "metadata": chunk.metadata,
                }
                for paper in parsed_papers
                for chunk in paper.chunks
            ],
            ensure_ascii=False,
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    (run_dir / "run_manifest.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "dataset_path": str(args.dataset),
                "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
                "corpus_manifest": corpus_manifest,
                "comparison_settings": comparison_settings,
                "random_seed": evaluation_seed,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    with tempfile.TemporaryDirectory(
        prefix="rag-evaluation-", dir=PROJECT_ROOT / "data"
    ) as eval_dir:
        prepared: list[dict] = []
        opened_retrievers = []
        try:
            for config_index, (label, retrieval_mode, use_reranker) in enumerate(configurations):
                print(f"Preparing {label}...")
                config_dir = Path(eval_dir) / f"configuration-{config_index}"
                config_dir.mkdir()
                retriever = HybridRetriever(
                    settings=settings,
                    persist_dir=config_dir,
                    collection_name=f"evaluation_{config_index}",
                    embedder=embedder,
                    rrf_k=RRF_CONSTANT,
                    reranker_model=FLASHRANK_MODEL,
                    reranker_max_length=FLASHRANK_MAX_LENGTH,
                )
                opened_retrievers.append(retriever)
                expected_chunk_count = sum(len(paper.chunks) for paper in parsed_papers)
                index_details = {
                    "configuration": label,
                    "expected_chunk_count": expected_chunk_count,
                }
                with timed_stage(
                    run_trace,
                    "pdf_indexing",
                    details=index_details,
                ) as index_stage_details:
                    for parsed in parsed_papers:
                        retriever.index_chunks(parsed.chunks)
                    actual_chunk_count = retriever.collection.count()
                    index_stage_details["indexed_chunk_count"] = actual_chunk_count
                if actual_chunk_count != expected_chunk_count:
                    raise RuntimeError(
                        f"{label} indexed {actual_chunk_count} chunks; "
                        f"expected {expected_chunk_count} from the evaluation PDFs."
                    )
                pipeline = ScientificRAGPipeline(retriever=retriever, generator=generator)
                warmup_trace = StageTrace()
                warmup_details = {"configuration": label}
                with timed_stage(
                    run_trace,
                    "retrieval_warmup",
                    details=warmup_details,
                ) as warmup_stage_details:
                    warmup_chunks = retriever.retrieve(
                        str(dataset[0]["question"]),
                        top_k=args.top_k,
                        dense_top_k=DENSE_CANDIDATE_LIMIT,
                        bm25_top_k=BM25_CANDIDATE_LIMIT,
                        rerank_top_n=RERANK_CANDIDATE_LIMIT,
                        retrieval_mode=retrieval_mode,
                        use_reranker=use_reranker,
                        stage_recorder=warmup_trace,
                    )
                    warmup_stage_details["retrieved_chunk_ids"] = [
                        chunk.chunk_id for chunk in warmup_chunks
                    ]
                prepared.append(
                    {
                        "label": label,
                        "retrieval_mode": retrieval_mode,
                        "use_reranker": use_reranker,
                        "retriever": retriever,
                        "evaluator": ComprehensiveRAGEvaluator(
                            rag_pipeline=pipeline,
                            judge_generator=generator,
                            judge_model=settings.groq_judge_model,
                        ),
                        "cases": [],
                        "indexed_chunk_count": actual_chunk_count,
                        "warmup_stages": warmup_trace.events,
                    }
                )

            schedule_rng = random.Random(evaluation_seed)
            for item in dataset:
                config_order = list(range(len(prepared)))
                schedule_rng.shuffle(config_order)
                for config_index in config_order:
                    config = prepared[config_index]
                    print(f"Evaluating {item['id']} with {config['label']}...")
                    config["cases"].append(
                        config["evaluator"].evaluate_case_safe(
                            item,
                            top_k=args.top_k,
                            retrieval_mode=config["retrieval_mode"],
                            use_reranker=config["use_reranker"],
                            configuration=config["label"],
                            dense_top_k=DENSE_CANDIDATE_LIMIT,
                            bm25_top_k=BM25_CANDIDATE_LIMIT,
                            rerank_top_n=RERANK_CANDIDATE_LIMIT,
                        )
                    )
            for config in prepared:
                run = config["evaluator"].summarize_cases(
                    config["cases"],
                    top_k=args.top_k,
                    retrieval_mode=config["retrieval_mode"],
                    use_reranker=config["use_reranker"],
                    configuration=config["label"],
                    dense_top_k=DENSE_CANDIDATE_LIMIT,
                    bm25_top_k=BM25_CANDIDATE_LIMIT,
                    rerank_top_n=RERANK_CANDIDATE_LIMIT,
                )
                initialization = [
                    event["duration_ms"]
                    for event in config["warmup_stages"]
                    if event["stage"] == "reranker_initialization"
                    and event["status"] == "ok"
                    and event["duration_ms"] is not None
                ]
                run["summary"]["flashrank_timing"]["reranker_initialization"] = {
                    "sample_count": len(initialization),
                    "mean_ms": (
                        round(sum(initialization) / len(initialization), 4)
                        if initialization
                        else None
                    ),
                    "p95_ms": max(initialization) if initialization else None,
                }
                run["validation"] = {
                    "status": "completed",
                    "evaluation_question_ids": question_ids,
                    "corpus_fingerprint": corpus_fingerprint,
                    "indexed_chunk_count": config["indexed_chunk_count"],
                    "isolated_temporary_chroma": True,
                    "retrieval_warmup_completed": True,
                    "warmup_stages": config["warmup_stages"],
                    "comparison_settings": comparison_settings,
                }
                runs.append(run)
        except Exception as exc:
            (run_dir / "partial_cases.json").write_text(
                json.dumps(
                    {
                        config["label"]: config["cases"]
                        for config in prepared
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            _write_run_failure(
                run_dir,
                run_id=run_id,
                error=exc,
                trace=run_trace,
                dataset_path=args.dataset,
            )
            raise
        finally:
            for retriever in opened_retrievers:
                retriever.close()

    if len(runs) != len(configurations):
        raise RuntimeError("Not all requested retrieval configurations completed.")
    _validate_case_ids(question_ids, runs)
    if any(run["validation"]["evaluation_question_ids"] != question_ids for run in runs):
        raise RuntimeError("Configurations did not evaluate the identical question list.")
    if len({run["validation"]["corpus_fingerprint"] for run in runs}) != 1:
        raise RuntimeError("Configurations did not use an identical evaluation corpus.")
    if any(run["summary"]["total_cases"] != len(dataset) for run in runs):
        raise RuntimeError("One or more configurations silently omitted evaluation cases.")
    if len({
        json.dumps(run["validation"]["comparison_settings"], sort_keys=True)
        for run in runs
    }) != 1:
        raise RuntimeError("Configurations used inconsistent comparison settings.")

    report = build_report(
        dataset_path=args.dataset,
        dataset_size=len(dataset),
        top_k=args.top_k,
        runs=runs,
        generation_model=settings.groq_generation_model,
        judge_model=settings.groq_judge_model,
        embedding_model=settings.local_embedding_model,
        dataset_bytes=dataset_bytes,
        corpus_manifest=corpus_manifest,
        generation_temperature=0.0,
        paired_bootstrap=paired_bootstrap_comparison(
            runs,
            metrics=[
                "recall_at_k",
                "precision_at_k",
                "mrr",
                "ndcg_at_k",
                "faithfulness",
                "answer_relevancy",
                "correctness",
                "citation_precision",
                "citation_coverage",
                "citation_validity",
                "true_abstention_rate",
                "false_abstention_rate",
                "partial_abstention_rate",
                "answerable_question_coverage",
                "retrieval_latency_ms",
                "generation_latency_ms",
                "total_latency_ms",
                "prompt_tokens",
                "output_tokens",
                "operational_success",
            ],
            seed=evaluation_seed,
        ),
    )
    report["run_id"] = run_id
    report["run_directory"] = str(run_dir)
    report["comparison_settings"] = comparison_settings
    report["run_stages"] = run_trace.events
    report["reproducibility"] = {
        "all_configurations_completed": True,
        "same_question_ids_for_all_configurations": True,
        "same_corpus_fingerprint_for_all_configurations": True,
        "all_corpora_isolated_in_temporary_chroma": True,
        "all_dataset_cases_retained_per_configuration": True,
        "all_case_executions_succeeded": all(
            run["summary"]["operational"]["operational_failures"] == 0
            for run in runs
        ),
        "retrieval_warmup_before_timing": True,
        "paired_question_order": "question-major; configuration order shuffled per question",
        "random_seed": evaluation_seed,
        "run_id": run_id,
        "run_directory": str(run_dir),
        "explicit_comparison_settings": comparison_settings,
        "note": "Generation is run at temperature 0; remote provider output and latency can still vary.",
        "package_versions": {
            package: importlib.metadata.version(package)
            for package in ("groq", "chromadb", "sentence-transformers", "flashrank")
        },
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    chart_names = write_charts(runs, reports_dir)
    report["chart_files"] = chart_names
    (reports_dir / "comprehensive_benchmark.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    write_case_csv(runs, reports_dir / "comprehensive_cases.csv")
    write_summary_csv(runs, reports_dir / "comprehensive_summary.csv")
    markdown = render_comprehensive_report(report, chart_names)
    (reports_dir / "comprehensive_benchmark.md").write_text(markdown, encoding="utf-8")
    (reports_dir / "diagnostics.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "run_stages": run_trace.events,
                "failure_report": report["execution_summary"]["failure_report"],
                "flashrank_warmup_stages": {
                    run["configuration"]: run["validation"]["warmup_stages"]
                    for run in runs
                },
                "flashrank_case_timing": {
                    run["configuration"]: run["summary"]["flashrank_timing"]
                    for run in runs
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(markdown)
    print(f"Saved artifacts to {reports_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
