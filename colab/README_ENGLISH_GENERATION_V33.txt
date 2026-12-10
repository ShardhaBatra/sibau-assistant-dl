SIBAU English generation V3.3: grounded outputs versus returned V3.2 baseline

1. Start a fresh Google Colab T4 GPU runtime.
2. Paste paste_english_generation_v33.py into one cell and run it.
3. Upload sibau_english_generation_v33_colab.zip when prompted.
4. Send back the downloaded english_generation_v33_results.zip.

The adapter and saved tokenizer are included. The base model is downloaded
once, and its resolved Hugging Face commit is pinned for this run and resumes.
Base and LoRA share the same FP16 weights, tokenizer, prompts, contexts and
greedy decoding settings. No new training or retrieval inference is performed.

What changed from V3.2 generation:
- Select applicable program/year fee schedules from the saved retrieved five.
- Separate PhD progression passages from entrance eligibility when available.
- Require concise answers and numbered citations; preserve source relationships.
- Render recognized fee totals, program-specific waivers, grade rows and Master's scoring rubric directly
  from explicit source fields, with consistency and ambiguity checks.
- Detect unsupported numerical strings/durations, absent/invalid citations,
  repeated eight-word phrases and a reached generation cap.
- On check failure, return a labelled literal source excerpt or refusal.

104 raw model answers are still generated and saved for audit, even when a
source-field renderer or evidence guard supplies the final system answer.
answer_origin distinguishes model, source_fields, source_excerpt, and guard.
Do not credit deterministic renderers or excerpt replacements to LoRA learning.
No benchmark IDs, reference answers or gold chunk IDs drive generation logic.
Corpus, retrieval rankings, adapter and original V3.2 results remain frozen.

Outputs include raw/final answers, original/selected contexts, prompts, checks,
source origin counts, baseline answers, paired version comparison and a rating
sheet. Source excerpts are not automatically counted as correct answers.
Reference answers are attached only after generation for manual review.

Important limits:
- Necessary checks cannot prove semantic faithfulness or citation support.
- Context filtering can discard useful evidence; inspect all changes.
- Only recognized table layouts are rendered deterministically. Ambiguous,
  conflicting or inconsistent tables are left for checked generation/fallback.
- An explicit query year is respected. With no year, a program-specific fee
  query uses the latest explicit schedule among retrieved passages, not a claim
  that this schedule remains current in the real world.
- Historical V3.2 base revision was null; the before/after comparison cannot
  establish that the downloaded base weights are byte-identical to that run.
- These are English development/regression questions used during tuning.
  Improvement on them is not independent test accuracy.
- Raw refusal counts still rely on a heuristic recognizer; review the answers.

Checkpoints persist to MyDrive/sibau/evaluation/english_generation_v33 if Drive
is already mounted; otherwise they remain in the Colab runtime. A resume only
accepts the same package, prompt, environment and resolved model revision.
Keep the returned V3.2 baseline archive unchanged.

No models were run locally during package preparation.
