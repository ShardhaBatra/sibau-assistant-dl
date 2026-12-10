"""Build V3.3 grounded English generation with historical V3.2 baseline."""
import hashlib
import json
from pathlib import Path
import zipfile

from english_eval_helpers import make_contexts

ROOT = Path(__file__).resolve().parents[1]


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def rows(payload):
    return [json.loads(line) for line in payload.decode("utf-8").splitlines() if line.strip()]


def main():
    folder = ROOT / "colab"
    entries = {"sibau_eval/__init__.py": b""}
    with zipfile.ZipFile(ROOT / "comparison_v32_results.zip") as results, zipfile.ZipFile(folder / "sibau_retrieval_v32_colab.zip") as package:
        manifest = json.loads(results.read("manifest.json"))
        entries["V32_RUN_MANIFEST.json"] = results.read("manifest.json")
        if sha(package.read("run_comparison_v32.py")) != manifest["runner_sha256"]:
            raise ValueError("Unexpected retrieval runner")
        for name in ("rag.py", "related_retrieval.py"):
            payload = package.read("sibau_colab/" + name)
            if sha(payload) != manifest["code_sha256"]["sibau_colab/" + name]:
                raise ValueError(f"V3.2 code mismatch: {name}")
            entries["sibau_eval/" + name] = payload
        entries["retrieval_v32.jsonl"] = results.read("related_v32.jsonl")
        entries["chunks.jsonl"] = package.read("index/chunks.jsonl")
        entries["english_52_v2.jsonl"] = package.read("english_52_v2.jsonl")
        if sha(entries["chunks.jsonl"]) != manifest["index_sha256"]["chunks.jsonl"]:
            raise ValueError("Corpus checksum mismatch")
        if sha(entries["english_52_v2.jsonl"]) != manifest["benchmark_sha256"]:
            raise ValueError("Benchmark checksum mismatch")
    with zipfile.ZipFile(ROOT / "english_generation_v32_results.zip") as old, zipfile.ZipFile(folder / "sibau_english_generation_v32_colab.zip") as old_package:
        old_manifest = json.loads(old.read("manifest.json"))
        if sha(old_package.read("PACKAGE_MANIFEST.json")) != old_manifest["package_manifest_sha256"]:
            raise ValueError("Historical generation package mismatch")
        if sha(old_package.read("adapter/adapter_model.safetensors")) != old_manifest["adapter_sha256"]:
            raise ValueError("Historical adapter mismatch")
        original_prompts = json.loads(old.read("prompts.json"))
        if sha(json.dumps(original_prompts, sort_keys=True, ensure_ascii=False).encode()) != old_manifest["prompt_sha256"]:
            raise ValueError("Historical prompts mismatch")
        entries["baseline_v32_answers.jsonl"] = old.read("answers.jsonl")
        entries["BASELINE_V32_MANIFEST.json"] = old.read("manifest.json")
        entries["BASELINE_V32_PROMPTS.json"] = old.read("prompts.json")
        entries["BASELINE_V32_CONTEXTS.json"] = old.read("contexts.json")
    questions = rows(entries["english_52_v2.jsonl"])
    retrieval = rows(entries["retrieval_v32.jsonl"])
    contexts = make_contexts(questions, retrieval, rows(entries["chunks.jsonl"]))
    assert len(questions) == 52 and sum(q["answerable"] for q in questions) == 48
    gold = {q["id"]: q for q in questions}
    for row in retrieval:
        expected = set(gold[row["id"]]["chunk_ids"])
        assert row["expected_ids"] == gold[row["id"]]["chunk_ids"]
        if expected:
            ids = [c["id"] for c in contexts[row["id"]]]
            assert row["hit_at_1"] == bool(expected & set(ids[:1]))
            assert row["hit_at_5"] == bool(expected & set(ids))
            assert row["full_bundle_at_5"] == (expected <= set(ids))
    # Detect direct training/validation overlap without incorporating those answers.
    overlap = {}
    for split in ("train", "val"):
        split_rows = rows((ROOT / f"data/qa/sft/{split}_qa.jsonl").read_bytes())
        split_ids = {r["id"] for r in split_rows}
        split_questions = {r["question"].strip().casefold() for r in split_rows}
        overlap[split] = [q["id"] for q in questions if q["id"] in split_ids or q["question"].strip().casefold() in split_questions]
    entries["SPLIT_AUDIT.json"] = json.dumps({"direct_id_or_exact_question_overlap": overlap,
        "limitation": "No semantic paraphrase audit. Benchmark already used for retrieval development."}, indent=2).encode()
    if any(overlap.values()):
        raise ValueError(f"Direct train/validation overlap: {overlap}")
    old_contexts = json.loads(entries["BASELINE_V32_CONTEXTS.json"])
    if old_contexts != contexts:
        raise ValueError("Historical generation did not use the expected V3.2 contexts")
    previous_rows = rows(entries["baseline_v32_answers.jsonl"])
    if len(previous_rows) != 104 or len({(r["id"], r["model"]) for r in previous_rows}) != 104:
        raise ValueError("Historical answer pairs are incomplete")
    adapter = ROOT / "models/checkpoint-170"
    adapter_config = json.loads((adapter / "adapter_config.json").read_text())
    if adapter_config["base_model_name_or_path"] != "Qwen/Qwen2.5-1.5B-Instruct":
        raise ValueError("Unexpected adapter base")
    if adapter_config["bias"] != "none" or adapter_config.get("modules_to_save"):
        raise ValueError("Adapter disabling would not be a clean base comparison")
    for name in ("adapter_config.json", "adapter_model.safetensors", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        entries["adapter/" + name] = (adapter / name).read_bytes()
    entries["sibau_eval/prompts.py"] = (ROOT / "sibau/prompts.py").read_bytes()
    entries["sibau_eval/grounding.py"] = (ROOT / "sibau/grounding.py").read_bytes()
    if sha(entries["adapter/adapter_model.safetensors"]) != old_manifest["adapter_sha256"]:
        raise ValueError("Local adapter changed since baseline")
    for name in ("english_eval_helpers.py", "run_english_generation_v33.py", "paste_english_generation_v33.py"):
        entries[name] = (folder / name).read_bytes()
    entries["README.txt"] = (folder / "README_ENGLISH_GENERATION_V33.txt").read_bytes()
    entries["RATING_GUIDE.txt"] = (folder / "RATING_GUIDE_ENGLISH.txt").read_bytes()
    entries["PACKAGE_MANIFEST.json"] = json.dumps({name: sha(data) for name, data in entries.items()}, indent=2).encode()
    target = folder / "sibau_english_generation_v33_colab.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as package:
        for name, payload in entries.items():
            package.writestr(name, payload)
    with zipfile.ZipFile(target) as package:
        assert package.testzip() is None
        for name, expected in json.loads(package.read("PACKAGE_MANIFEST.json")).items():
            assert sha(package.read(name)) == expected
    print(f"Verified {target}: {target.stat().st_size / 1024**2:.2f} MiB, {len(entries)} files")
    print("52 English questions; V3.2 retrieval with V3.3 scope selection; checkpoint-170 included; no model inference performed.")
    print("Direct train/val overlap:", overlap)


if __name__ == "__main__":
    main()
