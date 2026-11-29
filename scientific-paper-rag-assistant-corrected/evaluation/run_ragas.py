import argparse
import csv
import json
import os
import tempfile
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv
from openai import OpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    Faithfulness,
    ContextPrecision,
    ContextRecall,
)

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

from evaluation.checkpointing import atomic_write_json, load_checkpoint

from evaluation.run_eval import (
    PROJECT_ROOT,
    DENSE_CANDIDATE_LIMIT,
    BM25_CANDIDATE_LIMIT,
    RERANK_CANDIDATE_LIMIT,
    RRF_CONSTANT,
    FLASHRANK_MODEL,
    FLASHRANK_MAX_LENGTH,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate the scientific RAG pipeline with Ragas."
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        nargs="+",
        default=[PROJECT_ROOT / "data" / "raw_pdfs" / "sample_paper.pdf"],
        help="PDF files to index for evaluation.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "test_dataset_expanded_v1.json",
        help="Evaluation dataset JSON file.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="Number of final retrieved chunks.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the dataset-specific checkpoint when its inputs match.",
    )
    return parser.parse_args()


def create_evaluator_llm():
    # Keep an explicitly set PowerShell environment variable, otherwise read .env.
    load_dotenv()

    groq_api_key = os.getenv("GROQ_API_KEY")
    eval_model = os.getenv("RAGAS_EVAL_MODEL")

    if not groq_api_key:
        raise ValueError("GROQ_API_KEY is missing from your environment or .env file.")

    if not eval_model:
        raise ValueError("RAGAS_EVAL_MODEL is missing from your environment or .env file.")

    client = OpenAI(
        api_key=groq_api_key,
        base_url="https://api.groq.com/openai/v1",
    )

    evaluator_llm = llm_factory(
        model=eval_model,
        client=client,
    )
    return evaluator_llm, eval_model


def score_metric(metric, **kwargs):
    """Run one Ragas metric and return its numeric score."""
    result = metric.score(**kwargs)
    return float(result.value)


def main():
    args = parse_args()

    if args.top_k < 1:
        raise ValueError("--top-k must be at least 1.")

    if not args.dataset.exists():
        raise FileNotFoundError(f"Dataset not found: {args.dataset}")

    for pdf_path in args.pdf:
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))

    if not isinstance(dataset, list) or not dataset:
        raise ValueError("The evaluation dataset must be a non-empty JSON list.")

    required_fields = {"id", "question"}
    for index, item in enumerate(dataset, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Dataset item {index} must be a JSON object.")
        missing = required_fields - item.keys()
        if missing:
            raise ValueError(
                f"Dataset item {index} is missing required fields: {sorted(missing)}"
            )

    print(f"Loaded {len(dataset)} evaluation questions.")
    ids = [str(item["id"]) for item in dataset]
    if len(ids) != len(set(ids)):
        raise ValueError("Evaluation case IDs must be unique.")
    dataset_sha256 = __import__("hashlib").sha256(args.dataset.read_bytes()).hexdigest()
    checkpoint_path = PROJECT_ROOT / "evaluation" / "results" / f"ragas_checkpoint_{args.dataset.stem}.json"
    pdf_files = [str(path.resolve()) for path in args.pdf]
    checkpoint_rows = (
        load_checkpoint(
            checkpoint_path,
            dataset_sha256=dataset_sha256,
            top_k=args.top_k,
            pdf_files=pdf_files,
        )
        if args.resume else {}
    )
    if args.resume and checkpoint_rows:
        print(f"Resuming {len(checkpoint_rows)} saved cases from {checkpoint_path}")


    settings = get_settings()
    settings.validate_api_key()

    evaluator_llm, eval_model = create_evaluator_llm()
    print(f"Ragas evaluator model: {eval_model}")

    faithfulness_metric = Faithfulness(llm=evaluator_llm)
    context_precision_metric = ContextPrecision(llm=evaluator_llm)
    context_recall_metric = ContextRecall(llm=evaluator_llm)

    # Match the parser configuration used by evaluation/run_eval.py.
    parser = ScientificPDFParser(
        chunk_size=RAG_CHUNK_SIZE,
        chunk_overlap=RAG_CHUNK_OVERLAP,
        include_references=RAG_INCLUDE_REFERENCES,
    )

    parsed_papers = []
    for pdf_path in args.pdf:
        print(f"Parsing PDF: {pdf_path.name}")
        parsed_papers.append(parser.parse_pdf(pdf_path))

    # Match the generation and embedding setup used by the benchmark.
    generator = GroqGenerator(settings=settings, temperature=0.0)
    embedder = SentenceTransformerEmbedder(settings=settings)
    embedder.warmup()

    results = []
    retriever = None

    # Use an isolated temporary ChromaDB directory; existing databases are untouched.
    with tempfile.TemporaryDirectory(
        prefix="ragas-evaluation-",
        dir=PROJECT_ROOT / "data",
    ) as eval_dir:
        try:
            config_dir = Path(eval_dir) / "hybrid-flashrank"
            config_dir.mkdir()

            retriever = HybridRetriever(
                settings=settings,
                persist_dir=config_dir,
                collection_name="ragas_hybrid_flashrank",
                embedder=embedder,
                rrf_k=RRF_CONSTANT,
                reranker_model=FLASHRANK_MODEL,
                reranker_max_length=FLASHRANK_MAX_LENGTH,
            )

            expected_chunk_count = sum(
                len(paper.chunks) for paper in parsed_papers
            )

            for paper in parsed_papers:
                retriever.index_chunks(paper.chunks)

            actual_chunk_count = retriever.collection.count()
            if actual_chunk_count != expected_chunk_count:
                raise RuntimeError(
                    f"Indexed {actual_chunk_count} chunks, "
                    f"but expected {expected_chunk_count}."
                )

            pipeline = ScientificRAGPipeline(
                retriever=retriever,
                generator=generator,
            )

            # Warm up retrieval before measuring the dataset cases.
            retriever.retrieve(
                str(dataset[0]["question"]),
                top_k=args.top_k,
                dense_top_k=DENSE_CANDIDATE_LIMIT,
                bm25_top_k=BM25_CANDIDATE_LIMIT,
                rerank_top_n=RERANK_CANDIDATE_LIMIT,
                retrieval_mode="hybrid",
                use_reranker=True,
            )

            for index, item in enumerate(dataset, start=1):
                case_id = str(item["id"])
                question = str(item["question"])
                reference = str(item.get("ground_truth") or "")
                expected_insufficient = bool(
                    item.get("expected_insufficient_evidence", False)
                )
                evidence_status = str(item.get("evidence_status", "")).casefold()
                # Partial-evidence cases still have a supported reference answer;
                # only truly unanswerable cases should skip reference-based metrics.
                skip_reference_metrics = (
                    evidence_status == "unanswerable"
                    or (not evidence_status and expected_insufficient)
                )
                print(
                    f"\n[{index}/{len(dataset)}] Evaluating {case_id}: {question[:90]}"
                )

                row = checkpoint_rows.get(case_id, {
                    "id": case_id,
                    "category": str(item.get("category", "general")),
                    "question": question,
                    "reference": reference,
                    "expected_insufficient_evidence": expected_insufficient,
                    "evidence_status": evidence_status or None,
                    "predicted_insufficient_evidence": None,
                    "answer": None,
                    "retrieved_contexts": [],
                    "faithfulness": None,
                    "context_precision": None,
                    "context_recall": None,
                    "retrieved_context_count": 0,
                    "metric_errors": {},
                    "error": None,
                })

                # Reuse saved answer/context on resume: a judge quota failure must
                # not force the system to regenerate the answer and spend tokens again.
                if not row.get("answer"):
                    try:
                        selected_title = item.get("paper_title")
                        selected_ids = None
                        if selected_title:
                            selected_ids = [
                                paper["paper_id"]
                                for paper in retriever.list_papers()
                                if paper.get("paper_title", "").casefold()
                                == str(selected_title).casefold()
                            ]
                            if not selected_ids:
                                raise ValueError(
                                    f"Paper not found in indexed PDFs: {selected_title}"
                                )

                        rag_result = pipeline.answer_question(
                            question,
                            top_k=args.top_k,
                            use_reranker=True,
                            retrieval_mode="hybrid",
                            dense_top_k=DENSE_CANDIDATE_LIMIT,
                            bm25_top_k=BM25_CANDIDATE_LIMIT,
                            rerank_top_n=RERANK_CANDIDATE_LIMIT,
                            paper_ids=selected_ids,
                        )
                        sources = list(rag_result.get("sources") or [])
                        row.update({
                            "predicted_insufficient_evidence": bool(rag_result["insufficient_evidence"]),
                            "answer": str(rag_result["answer"]),
                            "retrieved_contexts": [
                                str(source.get("content", ""))
                                for source in sources if source.get("content")
                            ],
                            "retrieved_context_count": len(sources),
                            "error": None,
                        })
                    except Exception as exc:
                        row["error"] = str(exc)
                        print(f"  RAG pipeline failed: {exc}")

                contexts = row.get("retrieved_contexts") or []
                metric_errors = dict(row.get("metric_errors") or {})

                if row.get("answer") and contexts:
                    for metric_name, metric, kwargs in [
                        ("faithfulness", faithfulness_metric, {
                            "user_input": question,
                            "response": row["answer"],
                            "retrieved_contexts": contexts,
                        }),
                        ("context_precision", context_precision_metric, {
                            "user_input": question,
                            "reference": reference,
                            "retrieved_contexts": contexts,
                        }),
                        ("context_recall", context_recall_metric, {
                            "user_input": question,
                            "reference": reference,
                            "retrieved_contexts": contexts,
                        }),
                    ]:
                        if row.get(metric_name) is not None:
                            continue
                        if metric_name in {"context_precision", "context_recall"} and (
                            skip_reference_metrics or not reference
                        ):
                            continue
                        try:
                            row[metric_name] = score_metric(metric, **kwargs)
                            metric_errors.pop(metric_name, None)
                        except Exception as exc:
                            metric_errors[metric_name] = str(exc)
                            print(f"  {metric_name} failed: {exc}")

                row["metric_errors"] = metric_errors
                row["error"] = row.get("error")
                results.append(row)
                checkpoint_rows[case_id] = row
                atomic_write_json(checkpoint_path, {
                    "checkpoint_version": 1,
                    "dataset_sha256": dataset_sha256,
                    "top_k": args.top_k,
                    "pdf_files": pdf_files,
                    "results": [checkpoint_rows[key] for key in ids if key in checkpoint_rows],
                })
                print(
                    "  Scores:",
                    f"Faithfulness={row.get('faithfulness')}",
                    f"Context Precision={row.get('context_precision')}",
                    f"Context Recall={row.get('context_recall')}",
                )

        finally:
            if retriever is not None:
                retriever.close()

    results = [checkpoint_rows[key] for key in ids if key in checkpoint_rows]

    metric_names = [
        "faithfulness",
        "context_precision",
        "context_recall",
    ]

    summary = {}
    for metric_name in metric_names:
        values = [
            row[metric_name]
            for row in results
            if row[metric_name] is not None
        ]
        summary[metric_name] = {
            "mean": round(mean(values), 4) if values else None,
            "scored_cases": len(values),
        }

    summary["total_cases"] = len(results)
    summary["pipeline_failed_cases"] = sum(
        1 for row in results if row.get("error") is not None
    )
    summary["metric_failed_cases"] = sum(
        1 for row in results if bool(row.get("metric_errors"))
    )
    summary["failed_cases"] = sum(
        1 for row in results
        if row.get("error") is not None or bool(row.get("metric_errors"))
    )

    output_dir = PROJECT_ROOT / "evaluation" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Dataset-specific names prevent a q2 diagnostic run from overwriting
    # the earlier smoke-test report or the full-dataset report.
    output_stem = f"ragas_results_{args.dataset.stem}"
    json_path = output_dir / f"{output_stem}.json"
    csv_path = output_dir / f"{output_stem}.csv"

    report = {
        "evaluation_model": eval_model,
        "retrieval_configuration": "Hybrid RRF + FlashRank",
        "top_k": args.top_k,
        "dataset": str(args.dataset),
        "pdf_files": [str(path) for path in args.pdf],
        "summary": summary,
        "results": results,
    }

    atomic_write_json(json_path, report)

    fieldnames = list(results[0].keys()) if results else []
    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print("\n========== RAGAS SUMMARY ==========")
    for metric_name, values in summary.items():
        if isinstance(values, dict):
            print(
                f"{metric_name}: {values['mean']} "
                f"({values['scored_cases']} scored cases)"
            )

    print(f"Total cases: {summary['total_cases']}")
    print(f"Failed cases: {summary['failed_cases']}")
    print(f"\nCheckpoint: {checkpoint_path}")
    print(f"JSON report: {json_path}")
    print(f"CSV report:  {csv_path}")


if __name__ == "__main__":
    main()
