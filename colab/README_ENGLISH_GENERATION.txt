SIBAU English answer evaluation: base + V3.2 RAG vs LoRA + V3.2 RAG

1. Start a fresh Google Colab T4 GPU runtime.
2. Paste paste_english_generation.py into one cell and run it.
3. Upload sibau_english_generation_v32_colab.zip when prompted.
4. Wait for english_generation_v32_results.zip to download. Send it back.

The package contains checkpoint-170 adapter weights and its saved tokenizer.
Only the base Qwen/Qwen2.5-1.5B-Instruct model is downloaded from Hugging Face.
No manual adapter-path editing is needed. Base and LoRA share the same FP16
base weights, tokenizer, prompt, full context and greedy generation settings.
The base condition disables the adapter; the LoRA condition enables it.
There is no quantization, fine-tuning, retriever loading or reranking.
Each of the 52 English questions receives two generations, for 104 answers.

Contexts are reconstructed from the exact IDs and order in the user's returned
V3.2 retrieval run, using the verified unchanged corpus. No reference answers
or expected evidence IDs are sent to generation. Prompts are saved for audit.
The citation instruction is added equally to both conditions. Contexts are not
silently truncated. Maximum generation length is 384 tokens; cap hits are flagged.

Both raw model answers and production-guard-filtered answers are saved.
Guards are not allowed to conceal a raw model error in the evaluation.
Refusal regex, citation label checks and numeric warnings are diagnostics;
they are not automatic correctness, faithfulness or citation-support scores.
The rating guide and randomly ordered X/Y rating sheet support factual review.
Open contexts.json alongside the sheet; use blind_key.json after rating.

Rows are checkpointed after each answer. Rerunning the same cell resumes only
with the same package, environment, prompts and resolved base revision.
If Drive is already mounted, output persists at:
MyDrive/sibau/evaluation/english_generation_v32
Otherwise output is local and is lost if Colab deletes the runtime.

Limitations:
- This is an English development/regression set used in retrieval development,
  not a fresh independent test or evidence about Roman Urdu performance.
- The original training base revision was not recorded in adapter_config.json;
  this experiment records the downloaded base revision for reproducibility.
- The generation comparison measures adapter behavior with fixed retrieved
  contexts. It does not measure a retriever change or no-RAG model performance.
- Four unanswerable questions are only a small refusal check.
- Manual review is required before reporting answer accuracy or a winner.

No models were run during local package preparation.
