# English research prototype handover

Prepared on 10 December 2026 (Asia/Karachi).

## Software validation

- All 67 automated tests pass, including API chat, feedback, history and streaming; no API test is excluded.
- Streamlit frontend type checking passes with mypy.
- A real headless Streamlit session was exercised against an isolated mock/FastAPI demo: page load, chat, answer-origin display, feedback click and rerun succeeded. Feedback was saved once to a separate demo database. The temporary servers were stopped after checking.
- The real frozen index validates: 1,190 unique chunks and a 1,190 by 384 embedding matrix, with unchanged corpus/embedding/metadata hashes.
- SFT data-only validation reports 678 training and 96 validation examples. No model was loaded by that check.
- The saved-output replay verifies all 104 historical final outputs before applying current postprocessing; explicit source-field and guard answers are protected against regression.
- Database migration preserves old conversations and adds answer provenance metadata idempotently. The frontend persists feedback controls across reruns and identifies the mock backend.

No Qwen, LoRA, GGUF, E5 or BGE inference was executed locally for these checks. GPU training and generation remain user-run tasks. This software validation does not certify desktop quantized-model answer accuracy.

## Research findings

V3.2 retrieval obtains 47/48 top-five hits and 44/48 full canonical bundles on the corrected English development set. This is not chatbot answer accuracy.

Raw LoRA generation still shows unsupported claims, source-year errors and repetition. Current postprocessing may return explicit source fields, literal citation recovery, quoted source excerpts, or a refusal. Most replayed answers remain excerpts. Neither copied citations nor a lack of numeric warnings establishes semantic correctness. The historical base revision is incomplete, and no untouched English test has been scored for the final system.

Some excerpts remain partial or contain original OCR/chunking ambiguities and conflicting policies. The project is suitable for a documented research demonstration, not autonomous university-policy advice. Do not report it as a fully accurate assistant or as proof that the LoRA adapter consistently beats the base model.

## Source handover and publication

`python -m scripts.build_source_release` creates `release/sibau_english_research_prototype_source.zip` with an explicit file allowlist, checksum manifest and credential-pattern check. It excludes the chat database, .env, weights, model-containing ZIPs, local environments and personal report copies. It retains official source data already used by the project; document rights remain with their owners.

The current Git repository historically tracks `sibau.db`. Ignoring it is not enough: a publication branch must remove it from tracking while preserving the local file. Do not stage the entire workspace blindly. The clean source handover contains no database.

On 10 December 2026 the user authorized pushing the documented prototype to GitHub. Publication uses a separate review branch; main is not overwritten. No production-readiness or improved overall model-accuracy claim is made.
