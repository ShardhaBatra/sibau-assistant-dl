# Evaluation evidence and interpretation

## Retrieval

The root README reports counts from the returned V2/V3/V3.1/V3.2 Colab runs. Inputs are the corrected `evaluation/benchmarks/english_52_v2.jsonl` and the frozen index. The index has1190 rows and384 embedding dimensions. Hashes are retained in benchmark rows and replay manifests. The latest V3.2 miss is q142 under strict canonical IDs, although alternative MBA eligibility evidence is retrieved.

Hit@5 means at least one designated source chunk appears among five results. Full-bundle coverage means every designated chunk appears. Neither metric scores model answers. Some bundle references contain supplementary facts, and equivalent documents may support the same fact without matching the designated ID.

## LoRA training

The saved best validation loss is approximately1.205761 at checkpoint170. No answer accuracy is inferred from this value. Historical80-question generation experiments supplied gold chunks plus random distractors, so they did not measure real retrieval. Their numeric-overlap proxies in `HISTORICAL_README_V21.md` must not be presented as end-to-end factual accuracy.

## English generation V3.2/V3.3

V3.2 used52 English questions, frozen retrieved context, one FP16 base and checkpoint170 adapter. Raw drafts contain hallucinations, missing citations and a repetitive disability-fee response. V3.3 added scope filtering and deterministic source fields. All52 final base and LoRA answers were identical:6 source-field outputs,41 excerpts,4 guard refusals and1 false refusal per model. Raw base citations appeared in3/52 answers and LoRA citations in0/52. Final copied-source citations and zero numeral warnings are not proof of answer correctness or LoRA improvement.

V3.3 pins the base revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`; the historical V3.2 generation manifest had no base revision. Historical raw before/after differences therefore cannot be assumed to use byte-identical base files.

## Local postprocessing replay

`python -m evaluation.replay_postprocessing_v34` verifies the frozen V3.3 package and saved outputs before running current postprocessing on the same104 drafts. No model, embedding or reranker is executed. See `evaluation/postprocessing_v34_replay/` for machine-readable before/after records, literal source ranges and review CSV.

When available, the replay uses these original local files:

- `english_generation_v33_results.zip`
- `colab/sibau_english_generation_v33_colab.zip` (includes adapter weights; excluded from source release)

In a clean source checkout, it instead reads the verified code/corpus/results subset in `evaluation/frozen_generation_v33/`. The original manifests are retained; weights are not needed for replay.

The replay protects the six existing source-field outputs and four guard refusals, validates literal excerpt ranges and rejects contents-page excerpts. It does not establish factual completeness. Remaining partial excerpts and source ambiguities are limitations, not silently counted correct. The source selector is tuned on this development set, so fresh English questions are still needed for an independent accuracy claim.

## Rating protocol

Rate each answer against the actual selected source, using the reference as a starting point. Score correct/partial/wrong, required-condition completeness, unsupported claims and citation support separately. Keep raw-model results separate from final source-field/excerpt outputs. Count a labelled excerpt as correct only if it actually answers the question with all necessary conditions. Record conflicting policies and source extraction errors. Do not count a refusal as correct merely because a string recognizer labels it a refusal.

No overall factual accuracy percentage or claim that LoRA outperforms the base model is established for the final prototype. The application is a research demonstration requiring source review for important decisions.
