SIBAU retrieval V3.2 vs frozen V3.1

1. Start a fresh Google Colab T4 GPU runtime.
2. Paste the contents of paste_in_colab_v32.py into one cell and run it.
3. Upload sibau_retrieval_v32_colab.zip when prompted.
4. Wait for comparison_v32_results.zip to download and send it back.

The runner executes retrieval only: E5 and BGE, shared across both variants.
It does not load Qwen/LoRA or generate answers. Gold evidence is used only
for scoring after question-only retrieval. Both versions use identical index,
benchmark, top-k and model objects. Checksums protect package contents.
V3.1 is frozen from the prior package and verified against the returned run.
The unchanged 52-question benchmark is a development/regression benchmark,
not an independent test of answer accuracy. Canonical evidence IDs can penalize
equivalent supporting passages. Four negative questions are a small guard check.

V3.2 changes:
- Financial and procedural admission questions bypass academic routing.
- Academic forward continuations are reserved only from selected anchors.
- Existing grading table and PhD eligibility logic remain in place.

Outputs contain per-question rows, top-1/top-5/full-bundle transitions,
changed rankings, guard outcomes, latency and input/environment manifest.
If Drive is already mounted, checkpoints go into
MyDrive/sibau/evaluation/retrieval_v32_comparison; otherwise local runtime results.
A resume is accepted only for exactly matching code, inputs and environment.
No neural inference was run during local package preparation.
