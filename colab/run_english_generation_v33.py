"""User-run Colab experiment: base vs checkpoint-170 with V3.3 generation safeguards and frozen V3.2 retrieval."""
import csv
from contextlib import nullcontext
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
import zipfile

from english_eval_helpers import (blind_pairs, citation_check, diagnostic_summary, digest,
                                  make_contexts, make_messages, read_rows)

ROOT = Path(__file__).resolve().parent
BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_NEW_TOKENS = 384
MAX_INPUT_TOKENS = 8192


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    expected = json.loads((ROOT / "PACKAGE_MANIFEST.json").read_text())
    for name, checksum in expected.items():
        if digest(ROOT / name) != checksum:
            raise RuntimeError(f"Package checksum mismatch: {name}")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["SIBAU_EMBED_BACKEND"] = "tfidf"  # No embedding or reranker models are loaded.
    sys.path.insert(0, str(ROOT))
    from sibau_eval.prompts import REFUSAL, build_messages, is_refusal
    from sibau_eval.rag import evidence_guard, numeric_claim_warnings
    from sibau_eval.grounding import select_generation_context, finalize_answer, answer_checks
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    from peft import PeftModel

    if not torch.cuda.is_available():
        raise RuntimeError("Select a fresh T4 GPU Colab runtime")
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    questions = read_rows(ROOT / "english_52_v2.jsonl")
    if len(questions) != 52 or sum(q["answerable"] for q in questions) != 48:
        raise RuntimeError("Expected 52 English questions, 48 answerable")
    corpus = read_rows(ROOT / "chunks.jsonl")
    contexts = make_contexts(questions, read_rows(ROOT / "retrieval_v32.jsonl"), corpus)
    original_contexts = contexts
    contexts = {q["id"]: select_generation_context(q["question"], contexts[q["id"]], corpus) for q in questions}
    prompts = {q["id"]: make_messages(q["question"], contexts[q["id"]], build_messages) for q in questions}
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "adapter", local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    encoded_prompts = {}
    for q in questions:
        text = tokenizer.apply_chat_template(prompts[q["id"]], tokenize=False, add_generation_prompt=True)
        encoded = tokenizer(text, return_tensors="pt", add_special_tokens=False)
        if encoded["input_ids"].shape[1] > MAX_INPUT_TOKENS:
            raise RuntimeError(f"{q['id']} exceeds the input budget; no silent truncation allowed")
        encoded_prompts[q["id"]] = encoded

    print("Loading one FP16 Qwen model plus checkpoint-170; no quantization, training or retrieval rerun.", flush=True)
    from huggingface_hub import HfApi
    revision_path = ROOT / "RESOLVED_BASE_REVISION.json"
    if revision_path.exists():
        revision = json.loads(revision_path.read_text())["revision"]
    else:
        revision = HfApi().model_info(BASE_MODEL).sha
        if not revision:
            raise RuntimeError("Could not resolve the base model revision")
        save_json(revision_path, {"model": BASE_MODEL, "revision": revision})
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, revision=revision, torch_dtype=torch.float16,
                                               device_map={"": 0}, attn_implementation="sdpa")
    model = PeftModel.from_pretrained(base, ROOT / "adapter", is_trainable=False)
    model.eval()
    generation_config = GenerationConfig(
        max_new_tokens=MAX_NEW_TOKENS, do_sample=False, num_beams=1,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id, use_cache=True,
    )
    drive = Path("/content/drive/MyDrive")
    output = drive / "sibau/evaluation/english_generation_v33" if drive.is_dir() else ROOT / "results"
    output.mkdir(parents=True, exist_ok=True)
    prompt_bytes = json.dumps(prompts, sort_keys=True, ensure_ascii=False).encode()
    manifest = {
        "package_manifest_sha256": digest(ROOT / "PACKAGE_MANIFEST.json"),
        "base_model": BASE_MODEL, "resolved_base_revision": revision,
        "adapter": "checkpoint-170", "adapter_sha256": digest(ROOT / "adapter/adapter_model.safetensors"),
        "prompt_sha256": hashlib.sha256(prompt_bytes).hexdigest(),
        "gpu": torch.cuda.get_device_name(0), "dtype": "float16", "quantized": False,
        "generation": generation_config.to_dict(), "max_input_tokens": MAX_INPUT_TOKENS,
        "packages": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "peft", "accelerate", "safetensors")},
        "context": "V3.3 scope selection from the exact saved V3.2 top-five; no retrieval rerun or gold injection",
        "generation_policy": "V3.3: scope selection, prompt constraints, source-field renderers, checked fallback",
        "historical_baseline": "Returned V3.2 answers; base commit was not recorded in that run",
        "scope": "English-only development regression; no reference answer is supplied to generation",
    }
    signature = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    old_manifest = output / "manifest.json"
    if old_manifest.exists() and json.loads(old_manifest.read_text())["signature"] != signature:
        raise RuntimeError(f"Different saved run. Rename {output} to preserve it, then rerun")
    save_json(old_manifest, {**manifest, "signature": signature})
    save_json(output / "contexts.json", contexts)
    save_json(output / "original_contexts.json", original_contexts)
    save_json(output / "prompts.json", prompts)
    results_path = output / "answers.jsonl"
    existing = read_rows(results_path) if results_path.exists() else []
    completed = {(r["model"], r["id"]): r for r in existing}
    if len(completed) != len(existing):
        raise RuntimeError("Duplicate checkpoint rows")
    allowed = {(label, q["id"]) for label in ("base_rag", "lora_rag") for q in questions}
    if not set(completed) <= allowed:
        raise RuntimeError("Unexpected checkpoint rows")
    # Warm both paths outside the timed evaluation; no reference or test question used.
    warmup = tokenizer("Hello", return_tensors="pt").to("cuda:0")
    for disabled in (True, False):
        with model.disable_adapter() if disabled else nullcontext():
            with torch.inference_mode():
                model.generate(**warmup, generation_config=GenerationConfig(
                    max_new_tokens=1, do_sample=False, pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id))
    for label in ("base_rag", "lora_rag"):
        with model.disable_adapter() if label == "base_rag" else nullcontext():
            with results_path.open("a", encoding="utf-8") as stream:
                for number, question in enumerate(questions, 1):
                    qid = question["id"]
                    if (label, qid) in completed:
                        continue
                    inputs = encoded_prompts[qid].to("cuda:0")
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    with torch.inference_mode():
                        generated = model.generate(**inputs, generation_config=generation_config)
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - started
                    tokens = generated[0, inputs["input_ids"].shape[1]:]
                    raw = tokenizer.decode(tokens, skip_special_tokens=True).strip()
                    chunks = contexts[qid]
                    guard = evidence_guard(question["question"], chunks)
                    capped = len(tokens) >= MAX_NEW_TOKENS and int(tokens[-1]) != tokenizer.eos_token_id
                    grounded = finalize_answer(question["question"], chunks, raw, token_limit_reached=capped)
                    final = grounded["answer"]
                    # Gold fields are attached only AFTER generation, for external review.
                    row = {
                        "id": qid, "model": label, "question": question["question"],
                        "answerable": question["answerable"], "reference_answer": question["answer"],
                        "expected_ids": question["chunk_ids"], "retrieved_ids": [c["id"] for c in chunks],
                        "raw_answer": raw, "final_answer": final,
                        "answer_origin": grounded["answer_origin"],
                        "verification_warnings": grounded["verification_warnings"],
                        "raw_answer_checks": answer_checks(raw, question["question"], chunks, capped),
                        "final_citation_check": citation_check(final, len(chunks)),
                        "final_numeric_warnings": numeric_claim_warnings(final, question["question"], chunks) if not is_refusal(final) else [],
                        "original_retrieved_ids": [c["id"] for c in original_contexts[qid]],
                        "raw_refused": is_refusal(raw), "final_refused": is_refusal(final), "guard_reason": guard,
                        "citation_check": citation_check(raw, len(chunks)),
                        "numeric_warnings": numeric_claim_warnings(raw, question["question"], chunks) if not is_refusal(raw) else [],
                        "prompt_tokens": int(inputs["input_ids"].shape[1]), "generated_tokens": int(len(tokens)),
                        "token_limit_reached": len(tokens) >= MAX_NEW_TOKENS and int(tokens[-1]) != tokenizer.eos_token_id,
                        "generation_s": round(elapsed, 3),
                    }
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
                    completed[(label, qid)] = row
                    print(f"{label}: {number}/52 saved", flush=True)
    rows = [completed[(label, q["id"])] for label in ("base_rag", "lora_rag") for q in questions]
    summary = diagnostic_summary(rows)
    from collections import Counter
    baseline = read_rows(ROOT / "baseline_v32_answers.jsonl")
    # Apply the same updated refusal recognizer to historical and new text.
    for row in baseline:
        row["raw_refused"] = is_refusal(row["raw_answer"])
        row["final_refused"] = is_refusal(row["final_answer"])
    for label in ("base_rag", "lora_rag"):
        group = [r for r in rows if r["model"] == label]
        summary[label]["final_answer_origins"] = dict(Counter(r["answer_origin"] for r in group))
        summary[label]["raw_answers_with_citations"] = sum(r["citation_check"]["has_citation"] for r in group)
        summary[label]["final_answers_with_citations"] = sum(r["final_citation_check"]["has_citation"] for r in group)
        summary[label]["final_answers_with_numeric_warnings"] = sum(bool(r["final_numeric_warnings"]) for r in group)
    save_json(output / "diagnostic_summary.json", summary)
    save_json(output / "comparison.json", {
        "historical_v32": diagnostic_summary(baseline), "grounded_v33": summary,
        "note": "No automatic factual accuracy score. Final source-field/excerpt answers are system outputs, not evidence of model improvement. Historical base revision is unknown.",
        "changed_contexts": [q["id"] for q in questions if contexts[q["id"]] != original_contexts[q["id"]]],
    })
    (output / "baseline_v32_answers.jsonl").write_bytes((ROOT / "baseline_v32_answers.jsonl").read_bytes())
    old_by_key = {(r["model"], r["id"]): r for r in baseline}
    with (output / "version_comparison.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream, quoting=csv.QUOTE_ALL)
        writer.writerow(["id", "model", "question", "v32_raw", "v33_raw", "v32_final", "v33_final", "v33_origin", "v32_context_ids", "v33_context_ids"])
        for row in rows:
            previous = old_by_key[row["model"], row["id"]]
            writer.writerow([row["id"], row["model"], row["question"], previous["raw_answer"], row["raw_answer"],
                             previous["final_answer"], row["final_answer"], row["answer_origin"],
                             json.dumps(previous["retrieved_ids"]), json.dumps(row["retrieved_ids"])])
    key = blind_pairs([q["id"] for q in questions])
    save_json(output / "blind_key.json", key)
    # Fully quoted CSV: these are review data, not executable spreadsheet formulas.
    with (output / "blind_rating_sheet.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream, quoting=csv.QUOTE_ALL)
        writer.writerow(["id", "question", "reference_answer", "answerable", "candidate", "raw_answer", "final_answer",
                         "correct_partial_wrong", "complete_y_n", "unsupported_claim_y_n", "citations_supported_y_n_na", "notes"])
        for q in questions:
            for candidate, label in key[q["id"]].items():
                r = completed[(label, q["id"])]
                writer.writerow([q["id"], q["question"], q["answer"], q["answerable"], candidate,
                                 r["raw_answer"], r["final_answer"], "", "", "", "", ""])
    archive_path = ROOT / "english_generation_v33_results.zip"
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(output.iterdir()):
            if path.is_file():
                archive.write(path, path.name)
        archive.write(ROOT / "RATING_GUIDE.txt", "RATING_GUIDE.txt")
    print(json.dumps(summary, indent=2), flush=True)
    print("104 new raw answers plus grounded outputs saved, with historical V3.2 answers. Accuracy awaits factual review.", flush=True)
    print(archive_path, flush=True)


if __name__ == "__main__":
    main()
