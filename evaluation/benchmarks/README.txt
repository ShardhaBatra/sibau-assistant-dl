ACTIVE ENGLISH REGRESSION BENCHMARK

english_52_v2.jsonl is the corrected 52-question English benchmark for the
current 1,190-chunk index. The original uploaded archive and the historical
80-question dataset are retained unchanged for reproducibility.

Changes:
- Replaced stale evidence IDs for every answerable question with reviewed
  current-index mappings (48 questions).
- Qualified the 12 flagged reference answers without inventing resolutions
  to ambiguous text or conflicting policy versions.
- Preserved original answers and IDs in every record.
- Added index fingerprints and source-body hashes; validation rejects drift.
- Grouped q004/q005 as the same admission-cost intent.

These questions influenced previous retrieval/prompt experiments. Results on
them are development/regression measurements, not untouched held-out accuracy.
References are grounded in extracted document text; ambiguous source notation
remains explicit rather than being silently reconstructed.

Rebuild and validate:
  .\.venv311\Scripts\python.exe -m evaluation.build_corrected_benchmark
  .\.venv311\Scripts\python.exe -m evaluation.validate_local_evidence

Run question-only real retrieval (cached E5 + BGE, no language model):
  .\.venv311\Scripts\python.exe -m evaluation.run_retrieval_benchmark

The runner records per-question progress and resumes only when benchmark,
index, retrieval code, configuration and package fingerprints match.
It refuses to score a silent TF-IDF-only or hybrid-only fallback.

Metrics:
- canonical_hit_at_1 / canonical_hit_at_5: at least one reviewed source ID found.
- canonical_bundle_at_5: all mapped source IDs found in the top five.
- mean_canonical_recall_at_5: mean fraction of mapped IDs found.
- answerable/unanswerable guard refusals: whether evidence guard blocks context.

ID metrics are intentionally transparent and conservative. Equivalent sources
may be absent from the reviewed map, and bundles may contain supplementary
passages. A source-ID hit is not proof that an answer is factually correct.
Inspect missed cases semantically and report any secondary review separately;
do not silently revise labels or tune retrieval to inflate this run's scores.

Generation evaluation now defaults to this corrected benchmark:
  .\.venv311\Scripts\python.exe -m evaluation.run_eval --modes B D
Use --test explicitly for a different/historical dataset.
