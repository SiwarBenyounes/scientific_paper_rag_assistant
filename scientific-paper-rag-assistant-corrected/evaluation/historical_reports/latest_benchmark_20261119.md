# Scientific Paper RAG — Automated Evaluation Benchmark

- **Generated (UTC):** 2026-11-19T12:21:08.196985+00:00
- **Dataset Size:** 12 scientific Q&A pairs
- **Generation Model:** `openai/gpt-oss-120b`
- **Judge Model:** `openai/gpt-oss-20b`

## Aggregate Metrics

| Configuration | Faithfulness | Answer Relevance | Context Precision@K | Citation Rate | Abstention Acc. | Mean Latency (ms) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Hybrid (Dense+BM25+RRF) + FlashRank | 0.455 | 0.894 | 0.674 | 100.0% | 100.00% | 7336 |

## Per-Question Breakdown (Primary Run)

| Case ID | Category | Faithfulness | Relevance | Context Prec. | Citation OK |
| --- | --- | :---: | :---: | :---: | :---: |
| `q1_table_metrics` | table_lookup | 1.00 | 1.00 | 0.00 | Yes |
| `q2_lexical_drug_hr` | exact_identifier | 0.00 | 1.00 | 1.00 | Yes |
| `q3_rrf_formula` | methodology_equation | 0.00 | 1.00 | 0.00 | Yes |
| `q4_statistical_test` | statistical_methodology | 1.00 | 1.00 | 1.00 | Yes |
| `q5_chunking_benefit` | discussion_synthesis | 1.00 | 1.00 | 1.00 | Yes |
| `q6_negative_control` | out_of_scope_abstention | 1.00 | 1.00 | 1.00 | Yes |
| `q7_section_boundary_indexing` | retrieval_methodology | 1.00 | 1.00 | 1.00 | Yes |
| `q8_hyphenated_token_normalization` | preprocessing_methodology | 0.00 | 0.90 | 0.00 | Yes |
| `q9_transport_review_domains` | cross_domain_synthesis | 0.00 | 1.00 | 1.00 | Yes |
| `q10_transport_ai_challenges` | limitations_synthesis | 0.00 | 0.00 | 0.75 | Yes |
| `q11_transport_future_directions` | future_research | 0.00 | 0.95 | 0.75 | Yes |
| `q12_transport_traffic_management` | application_detail | 1.00 | 0.98 | 0.92 | Yes |
