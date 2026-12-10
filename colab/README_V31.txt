V2 / V3 / V3.1 COLAB RETRIEVAL COMPARISON

1. Download sibau_retrieval_v31_colab.zip.
2. Use a fresh Colab T4 GPU runtime.
3. Paste paste_in_colab_v31.py into one cell, run it and upload the ZIP.
4. Send back comparison_v31_results.zip or the compact comparison printed at the end.

Included: the unchanged 1,190-chunk index and corrected 52-question benchmark,
byte-for-byte frozen V2/V3 code, and the proposed V3.1 retrieval code.
No .env secrets or LLM weights are included. No Qwen/LoRA generation is performed.

All three variants run on your GPU with the same E5 and BGE model objects,
same package versions, same benchmark and same maximum five context passages.
Every result is saved immediately. BGE fallback causes an error instead of
silently producing misleading comparison scores.

V3.1:
- Distinguishes academic eligibility from selection/scoring questions.
- Reserves scoring rubrics only for selection/scoring intent.
- Uses the original admission question for BGE reranking, avoiding expanded-query drift.
- Keeps V3's grading expansion, table selection and grading rerank query unchanged.
- Preserves program/source-matched academic admission criteria before related material.
- Rejects post-enrollment comprehensive-exam/thesis and irrelevant special-route passages
  for ordinary admission questions.
- Finds forward continuations from relevant anchors below neural rank two.
- Can follow an explicit unfinished paragraph into a matching admission subheading.
- Uses no benchmark question IDs, gold source IDs or reference answers in retrieval.

The PhD fix has been checked on the real corpus structurally with the previously
bad ranking order; no E5, BGE or Qwen model was loaded/called locally. Synthetic
unit tests also cover stage confusion, rubric over-insertion and continuations.
Neural effectiveness and regressions must be measured by your Colab run.

If Google Drive is already mounted, progress is saved in:
MyDrive/sibau/evaluation/retrieval_v31_comparison
Otherwise it stays under the extracted runtime package's results directory.
This uses a new folder and output ZIP; earlier V3 results are preserved.

Existing results resume only with matching code, index, benchmark and environment
fingerprints. Rename the result directory if you intentionally change those inputs.

These questions were used for development. Canonical-ID hit/bundle coverage is
not generated-answer accuracy; equivalent sources may still cause canonical misses.
