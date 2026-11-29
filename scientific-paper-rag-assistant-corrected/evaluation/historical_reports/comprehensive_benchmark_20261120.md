# Scientific Paper RAG Comprehensive Evaluation

- **Benchmark status:** INCOMPLETE (89 failed case executions; failure stage is unknown for 89 calls)
- **Generated (UTC):** 2026-11-20T19:02:39.590207+00:00
- **Dataset:** `C:\Users\Dell\Downloads\scientific-paper-rag-assistant\evaluation\test_dataset_expanded_review.json` (36 cases)
- **Top K:** 4
- **Retrieval ground truth:** manually checked `relevant_chunk_ids`; unanswerable cases have no retrieval label and are excluded from ranking metrics.
- **Retrieval relevance unit:** exact annotated chunk IDs. Legacy datasets without chunk IDs fall back to their expected section.
- **Generation/correctness ground truth:** existing dataset `ground_truth`, scored by the configured LLM judge; these scores are model-judged, not human-annotated.
- **Failure handling:** all attempted cases remain in per-question output. RAG-pipeline failures count as zero operational quality; judge-only failures preserve retrieval/citation/abstention/latency/token measurements and leave judge scores unavailable. Older records without stage metadata are marked unattributed.
- **Isolation:** each configuration uses a fresh temporary Chroma directory and the same verified PDF corpus; evaluation questions/answers are not indexed.
- **Timing protocol:** each configuration receives an untimed warm-up; configurations are evaluated in fixed-seed, per-question shuffled order. Retrieval and generation latency are reported separately.
- **Latency interpretation:** P95 is descriptive for this benchmark's completed requests, not a production-scale load test. Remote API latency and generation can vary.
- **LLM judge saturation:** per-configuration ceiling rate uses successfully judged cases only; rationales and judge errors are retained per question. Quality aggregates also reflect zero-scored RAG-call failures, so interpret them as operational scores.
- **Bootstrap method:** paired case-ID bootstrap with a fixed seed; intervals describe this dataset and do not remove model/provider uncertainty.
- **Dataset SHA-256:** `17fd7963c0627340726a30c660a3abf832ed02590dcdcba5003bfd4c0c1f7d98`
- **Corpus manifest:** `[{"source_pdf": "sample_paper.pdf", "pdf_sha256": "173621745c4e45cdbe8c557207223c55bf2e9318b1e7abf31709f217c304fa50", "paper_id": "173621745c4e45cd", "paper_title": "Hybrid Neural Retrieval for Clinical Trial Synthesis", "chunk_count": 7}]`

## Measured results and limitations

Measured results are the observed per-configuration metrics, failures, latency, and token counts reported below and in the JSON/CSV artifacts. The intervals are paired bootstrap estimates over matched question IDs.

Limitations: the source corpus is a single small PDF with 7 parsed chunks. Questions necessarily reuse evidence chunks, so this is not evidence of broad-domain generalization. Answer quality and citations are not independently human-scored; judge scores remain model judgments. External model outputs and network latency are not bitwise reproducible.

**Stage/latency caveat:** this run's error handler did not preserve the stage or partial response for failed cases. The 87 rate-limit failures may have occurred during answer generation or judging; latency/token summaries include only fully successful evaluation cases and may be selection-biased. The paired schedule was fair, but this incomplete run is not sufficient for a reliable latency comparison.

## LLM-judge saturation analysis

The ceiling rate below is computed only from successfully judged answerable cases. A high rate is not proof of high general quality: most questions have short, directly verifiable answers and the corpus contains only seven chunks. The strict anchored rubric requires omissions and unsupported statements to reduce scores, but the judge remains a model and can still be lenient. Compare its rationales in `comprehensive_cases.csv`.

## Execution failures

Observed failure classes: `{"RateLimitError": 87, "ValidationError": 2}`. Observed failure reasons: `{"invalid structured judge response": 2, "provider token-per-day limit": 87}`. Stage attribution: `{"unattributed": 89}`. Runs marked INCOMPLETE must not be interpreted as a full four-way quality comparison. Per-question errors are preserved in the JSON/CSV files.

## Comparison

| Configuration | Recall@K | Precision@K | MRR | nDCG@K | Faithfulness | Relevancy | Correctness | Cit. Precision | Cit. Coverage | Cit. Validity | True Abstention | False Abstention | Partial Abstention | Coverage | P95 Total ms | Tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense | 0.323 | 0.081 | 0.226 | 0.250 | 0.355 | 0.355 | 0.355 | 0.290 | 0.282 | 0.323 | 0.200 | 0.074 | 0.000 | 0.355 | 11121.2 | 20098 |
| BM25 | 0.323 | 0.081 | 0.274 | 0.287 | 0.387 | 0.355 | 0.355 | 0.323 | 0.339 | 0.355 | 0.200 | 0.037 | 0.000 | 0.355 | 10416.6 | 17955 |
| Hybrid RRF | 0.419 | 0.105 | 0.293 | 0.325 | 0.452 | 0.452 | 0.452 | 0.419 | 0.430 | 0.452 | 0.200 | 0.000 | 0.000 | 0.452 | 9145.8 | 21227 |
| Hybrid RRF + FlashRank | 0.387 | 0.097 | 0.339 | 0.351 | 0.387 | 0.379 | 0.387 | 0.387 | 0.366 | 0.387 | 0.200 | 0.000 | 0.000 | 0.387 | 11482.9 | 18337 |

## Case execution

- **Dense:** 27 complete, 4 partial, 5 unanswerable; 22 failed case executions ({"unattributed": 22} by stage), judge-only failure count unavailable; judge ceiling 0.846 across 13 successfully judged cases.
  - Failed case IDs: q15_abstract_pipeline, q16_dense_search_failure, q17_mismatch_solution, q18_dense_only_table_row, q19_hybrid_rrf_table_row, q20_dense_vs_hybrid_pvalues, q21_significance_claim, q22_median_latency, q23_best_table_row, q24_dense_to_hybrid_delta, q25_dense_to_flashrank_delta, q26_methodology_and_result, q27_search_and_chunking_multihop, q28_table_columns, q29_partial_test_sample_count, q30_partial_identifier_dosage, q31_partial_table_sample_size, q32_partial_latency_recall, q33_unanswerable_publication_metadata, q34_unanswerable_embedding_model, q35_unanswerable_trial_participants, q36_unanswerable_gpu_memory
- **BM25:** 27 complete, 4 partial, 5 unanswerable; 23 failed case executions ({"unattributed": 23} by stage), judge-only failure count unavailable; judge ceiling 0.917 across 12 successfully judged cases.
  - Failed case IDs: q12_rct_expansion, q15_abstract_pipeline, q16_dense_search_failure, q17_mismatch_solution, q18_dense_only_table_row, q19_hybrid_rrf_table_row, q20_dense_vs_hybrid_pvalues, q21_significance_claim, q22_median_latency, q23_best_table_row, q24_dense_to_hybrid_delta, q25_dense_to_flashrank_delta, q26_methodology_and_result, q27_search_and_chunking_multihop, q28_table_columns, q29_partial_test_sample_count, q30_partial_identifier_dosage, q31_partial_table_sample_size, q32_partial_latency_recall, q33_unanswerable_publication_metadata, q34_unanswerable_embedding_model, q35_unanswerable_trial_participants, q36_unanswerable_gpu_memory
- **Hybrid RRF:** 27 complete, 4 partial, 5 unanswerable; 21 failed case executions ({"unattributed": 21} by stage), judge-only failure count unavailable; judge ceiling 1.000 across 14 successfully judged cases.
  - Failed case IDs: q16_dense_search_failure, q17_mismatch_solution, q18_dense_only_table_row, q19_hybrid_rrf_table_row, q20_dense_vs_hybrid_pvalues, q21_significance_claim, q22_median_latency, q23_best_table_row, q24_dense_to_hybrid_delta, q25_dense_to_flashrank_delta, q26_methodology_and_result, q27_search_and_chunking_multihop, q28_table_columns, q29_partial_test_sample_count, q30_partial_identifier_dosage, q31_partial_table_sample_size, q32_partial_latency_recall, q33_unanswerable_publication_metadata, q34_unanswerable_embedding_model, q35_unanswerable_trial_participants, q36_unanswerable_gpu_memory
- **Hybrid RRF + FlashRank:** 27 complete, 4 partial, 5 unanswerable; 23 failed case executions ({"unattributed": 23} by stage), judge-only failure count unavailable; judge ceiling 1.000 across 12 successfully judged cases.
  - Failed case IDs: q12_rct_expansion, q15_abstract_pipeline, q16_dense_search_failure, q17_mismatch_solution, q18_dense_only_table_row, q19_hybrid_rrf_table_row, q20_dense_vs_hybrid_pvalues, q21_significance_claim, q22_median_latency, q23_best_table_row, q24_dense_to_hybrid_delta, q25_dense_to_flashrank_delta, q26_methodology_and_result, q27_search_and_chunking_multihop, q28_table_columns, q29_partial_test_sample_count, q30_partial_identifier_dosage, q31_partial_table_sample_size, q32_partial_latency_recall, q33_unanswerable_publication_metadata, q34_unanswerable_embedding_model, q35_unanswerable_trial_participants, q36_unanswerable_gpu_memory

## Paired bootstrap 95% confidence intervals

Seed: `20250308`; resamples: `2000`. Differences are configuration minus the baseline configuration.

| Metric | Paired cases | Configuration | Mean 95% CI | Difference vs baseline 95% CI |
| --- | ---: | --- | --- | --- |
| recall_at_k | 31 | Dense | 0.1613 to 0.4839 | 0.0000 to 0.0000 |
| recall_at_k | 31 | BM25 | 0.1613 to 0.4839 | -0.0968 to 0.0968 |
| recall_at_k | 31 | Hybrid RRF | 0.2581 to 0.5806 | 0.0000 to 0.2258 |
| recall_at_k | 31 | Hybrid RRF + FlashRank | 0.2258 to 0.5484 | 0.0000 to 0.1613 |
| precision_at_k | 31 | Dense | 0.0403 to 0.1210 | 0.0000 to 0.0000 |
| precision_at_k | 31 | BM25 | 0.0403 to 0.1210 | -0.0242 to 0.0242 |
| precision_at_k | 31 | Hybrid RRF | 0.0645 to 0.1452 | 0.0000 to 0.0565 |
| precision_at_k | 31 | Hybrid RRF + FlashRank | 0.0565 to 0.1371 | 0.0000 to 0.0403 |
| mrr | 31 | Dense | 0.1075 to 0.3602 | 0.0000 to 0.0000 |
| mrr | 31 | BM25 | 0.1448 to 0.4355 | -0.0108 to 0.1290 |
| mrr | 31 | Hybrid RRF | 0.1613 to 0.4302 | 0.0134 to 0.1345 |
| mrr | 31 | Hybrid RRF + FlashRank | 0.1935 to 0.5000 | 0.0269 to 0.2151 |
| ndcg_at_k | 31 | Dense | 0.1213 to 0.3879 | 0.0000 to 0.0000 |
| ndcg_at_k | 31 | BM25 | 0.1494 to 0.4397 | -0.0280 to 0.1094 |
| ndcg_at_k | 31 | Hybrid RRF | 0.1898 to 0.4705 | 0.0159 to 0.1521 |
| ndcg_at_k | 31 | Hybrid RRF + FlashRank | 0.2020 to 0.5127 | 0.0246 to 0.1935 |
| faithfulness | 31 | Dense | 0.1935 to 0.5161 | 0.0000 to 0.0000 |
| faithfulness | 31 | BM25 | 0.2258 to 0.5484 | 0.0000 to 0.0968 |
| faithfulness | 31 | Hybrid RRF | 0.2903 to 0.6129 | 0.0000 to 0.2258 |
| faithfulness | 31 | Hybrid RRF + FlashRank | 0.2258 to 0.5484 | 0.0000 to 0.0968 |
| answer_relevancy | 31 | Dense | 0.1935 to 0.5161 | 0.0000 to 0.0000 |
| answer_relevancy | 31 | BM25 | 0.1935 to 0.5161 | -0.0968 to 0.0968 |
| answer_relevancy | 31 | Hybrid RRF | 0.2903 to 0.6129 | 0.0000 to 0.2258 |
| answer_relevancy | 31 | Hybrid RRF + FlashRank | 0.2177 to 0.5484 | -0.0242 to 0.0968 |
| correctness | 31 | Dense | 0.1935 to 0.5161 | 0.0000 to 0.0000 |
| correctness | 31 | BM25 | 0.1935 to 0.5161 | -0.0968 to 0.0968 |
| correctness | 31 | Hybrid RRF | 0.2903 to 0.6129 | 0.0000 to 0.2258 |
| correctness | 31 | Hybrid RRF + FlashRank | 0.2258 to 0.5484 | 0.0000 to 0.0968 |
| citation_precision | 31 | Dense | 0.1290 to 0.4516 | 0.0000 to 0.0000 |
| citation_precision | 31 | BM25 | 0.1613 to 0.4839 | -0.0645 to 0.1290 |
| citation_precision | 31 | Hybrid RRF | 0.2581 to 0.5806 | 0.0323 to 0.2581 |
| citation_precision | 31 | Hybrid RRF + FlashRank | 0.2258 to 0.5484 | 0.0000 to 0.1935 |
| citation_coverage | 31 | Dense | 0.1371 to 0.4355 | 0.0000 to 0.0000 |
| citation_coverage | 31 | BM25 | 0.1935 to 0.5000 | -0.0161 to 0.1613 |
| citation_coverage | 31 | Hybrid RRF | 0.2581 to 0.5914 | 0.0376 to 0.2796 |
| citation_coverage | 31 | Hybrid RRF + FlashRank | 0.2043 to 0.5269 | 0.0027 to 0.1935 |
| citation_validity | 31 | Dense | 0.1613 to 0.4839 | 0.0000 to 0.0000 |
| citation_validity | 31 | BM25 | 0.1935 to 0.5161 | -0.0645 to 0.1290 |
| citation_validity | 31 | Hybrid RRF | 0.2903 to 0.6129 | 0.0323 to 0.2581 |
| citation_validity | 31 | Hybrid RRF + FlashRank | 0.2258 to 0.5484 | 0.0000 to 0.1613 |
| true_abstention_rate | 5 | Dense | 0.0000 to 0.6000 | 0.0000 to 0.0000 |
| true_abstention_rate | 5 | BM25 | 0.0000 to 0.6000 | 0.0000 to 0.0000 |
| true_abstention_rate | 5 | Hybrid RRF | 0.0000 to 0.6000 | 0.0000 to 0.0000 |
| true_abstention_rate | 5 | Hybrid RRF + FlashRank | 0.0000 to 0.6000 | 0.0000 to 0.0000 |
| false_abstention_rate | 27 | Dense | 0.0000 to 0.1852 | 0.0000 to 0.0000 |
| false_abstention_rate | 27 | BM25 | 0.0000 to 0.1111 | -0.1852 to 0.0741 |
| false_abstention_rate | 27 | Hybrid RRF | 0.0000 to 0.0000 | -0.1852 to 0.0000 |
| false_abstention_rate | 27 | Hybrid RRF + FlashRank | 0.0000 to 0.0000 | -0.1852 to 0.0000 |
| partial_abstention_rate | 4 | Dense | 0.0000 to 0.0000 | 0.0000 to 0.0000 |
| partial_abstention_rate | 4 | BM25 | 0.0000 to 0.0000 | 0.0000 to 0.0000 |
| partial_abstention_rate | 4 | Hybrid RRF | 0.0000 to 0.0000 | 0.0000 to 0.0000 |
| partial_abstention_rate | 4 | Hybrid RRF + FlashRank | 0.0000 to 0.0000 | 0.0000 to 0.0000 |
| answerable_question_coverage | 31 | Dense | 0.1935 to 0.5161 | 0.0000 to 0.0000 |
| answerable_question_coverage | 31 | BM25 | 0.1935 to 0.5161 | -0.0968 to 0.0968 |
| answerable_question_coverage | 31 | Hybrid RRF | 0.2903 to 0.6129 | 0.0000 to 0.2258 |
| answerable_question_coverage | 31 | Hybrid RRF + FlashRank | 0.2258 to 0.5484 | 0.0000 to 0.0968 |
| retrieval_latency_ms | 13 | Dense | 24.8020 to 50.4256 | 0.0000 to 0.0000 |
| retrieval_latency_ms | 13 | BM25 | 6.3952 to 15.1613 | -41.1734 to -13.2666 |
| retrieval_latency_ms | 13 | Hybrid RRF | 28.2512 to 170.6879 | -9.3077 to 127.1089 |
| retrieval_latency_ms | 13 | Hybrid RRF + FlashRank | 1075.6525 to 2445.6205 | 1041.6625 to 2404.8545 |
| generation_latency_ms | 13 | Dense | 4610.5843 to 8174.3186 | 0.0000 to 0.0000 |
| generation_latency_ms | 13 | BM25 | 4203.8151 to 7612.9656 | -1917.9057 to 1148.9517 |
| generation_latency_ms | 13 | Hybrid RRF | 3911.3839 to 7351.7104 | -2240.8993 to 935.4226 |
| generation_latency_ms | 13 | Hybrid RRF + FlashRank | 4131.7267 to 7662.8687 | -2559.6187 to 1713.8757 |
| total_latency_ms | 13 | Dense | 4662.7401 to 8201.6551 | 0.0000 to 0.0000 |
| total_latency_ms | 13 | BM25 | 4214.1743 to 7621.8094 | -1924.3934 to 1119.0064 |
| total_latency_ms | 13 | Hybrid RRF | 4051.8399 to 7403.4624 | -2185.0581 to 979.0169 |
| total_latency_ms | 13 | Hybrid RRF + FlashRank | 6136.4118 to 8934.2133 | -1061.1448 to 3335.9838 |
| prompt_tokens | 13 | Dense | 1115.5385 to 1175.1538 | 0.0000 to 0.0000 |
| prompt_tokens | 13 | BM25 | 1004.9192 to 1125.8481 | -152.0865 to -14.0635 |
| prompt_tokens | 13 | Hybrid RRF | 1116.3058 to 1180.2308 | -32.7692 to 35.3942 |
| prompt_tokens | 13 | Hybrid RRF + FlashRank | 1087.2250 to 1169.5423 | -77.7000 to 44.3077 |
| output_tokens | 13 | Dense | 254.3038 to 320.0788 | 0.0000 to 0.0000 |
| output_tokens | 13 | BM25 | 269.2308 to 363.2596 | -20.0135 to 80.4692 |
| output_tokens | 13 | Hybrid RRF | 249.2288 to 315.7750 | -30.0788 to 20.6942 |
| output_tokens | 13 | Hybrid RRF + FlashRank | 252.6135 to 309.4635 | -43.3904 to 34.7750 |

## Charts

- [retrieval_quality.svg](./retrieval_quality.svg)
- [generation_quality.svg](./generation_quality.svg)
- [system_performance.svg](./system_performance.svg)

## System performance

- **Dense:** retrieval mean/p95 35.6/83.5 ms; generation mean/p95 6479.1/11103.4 ms; 16126 prompt + 3972 output tokens.
- **BM25:** retrieval mean/p95 10.1/25.1 ms; generation mean/p95 5974.4/10412.1 ms; 13885 prompt + 4070 output tokens.
- **Hybrid RRF:** retrieval mean/p95 89.2/307.1 ms; generation mean/p95 5756.0/9107.2 ms; 17118 prompt + 4109 output tokens.
- **Hybrid RRF + FlashRank:** retrieval mean/p95 1630.4/3940.5 ms; generation mean/p95 5914.4/10491.0 ms; 14682 prompt + 3655 output tokens.
