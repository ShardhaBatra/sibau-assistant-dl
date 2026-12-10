COLAB RETRIEVAL V3 COMPARISON

1. Download sibau_retrieval_v3_colab.zip from the chat/local colab folder.
2. Use a fresh Google Colab runtime with a T4 GPU.
3. Paste paste_in_colab.py into one cell and run it.
4. Upload sibau_retrieval_v3_colab.zip when prompted.
5. Send back the final comparison block, or upload comparison_results.zip.

The ZIP includes the exact 1,190-chunk index, corrected 52-question benchmark,
previous V2 retrieval implementation and V3 implementation. It contains no LLM
weights or .env secrets. No Google Drive mount or existing repository is required.
When Drive is already mounted, progress is saved under
MyDrive/sibau/evaluation/retrieval_v3_comparison; otherwise it stays in the runtime.

The cell runs retrieval only on the user's Colab GPU. No Qwen/LoRA generation.
E5 and BGE are loaded once and shared by both variants. Questions, index, gold
labels, models and final k=5 are identical; query expansion/context selection differ.
It prints progress every ten questions and writes each result immediately.
Reranker failures cause an error instead of reporting fallback scores.

V3 changes:
- Admission scoring/rubric vocabulary without injecting numeric answers.
- Program-aware rubric discovery from the first body heading, including rubrics
  hidden under incorrect inherited section metadata.
- Grade-table discovery and explicit theory/practical table facets.
- Constrained same-document forward continuations, preserving separate source IDs.
- At most 12 structural candidate additions before BGE; final context remains five
  original chunks. No question IDs, answer keys or benchmark mappings in retrieval.

The original benchmark was used for development, so these are regression results.
Canonical-ID misses can have equivalent evidence. The runner reports regressions
and lost bundles as well as improvements; it does not claim generated-answer accuracy.

This package was syntax checked and tested with synthetic passages plus corpus
structure checks. Its neural benchmark has deliberately NOT been run locally.
