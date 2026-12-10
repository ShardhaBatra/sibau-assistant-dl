"""Replay saved V3.3 raw text through V3.4 postprocessing. No neural calls.

Run: python -m evaluation.replay_postprocessing_v34
This isolates postprocessing, not model generation, training or retrieval.
"""
import argparse
from collections import Counter
import csv
import hashlib
import importlib
import json
from pathlib import Path
import sys
import tempfile
import zipfile

from sibau.evidence_selection import select_passages
from sibau.evidence_text import is_contents
from sibau.grounding import finalize_answer
from sibau.rag import numeric_claim_warnings

ROOT = Path(__file__).resolve().parents[1]


class DirectoryBundle:
    """The same verified experiment inputs, distributed without model weights."""
    def __init__(self, root):
        self.root = root

    def read(self, name):
        return (self.root / name).read_bytes()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def open_bundle(path, default, kind):
    if path.is_file():
        return zipfile.ZipFile(path)
    fixture = ROOT / "evaluation/frozen_generation_v33" / kind
    if path == default and fixture.is_dir():
        return DirectoryBundle(fixture)
    raise FileNotFoundError(path)


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def load_rows(payload):
    return [json.loads(line) for line in payload.decode("utf-8").splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "english_generation_v33_results.zip")
    parser.add_argument("--package", type=Path, default=ROOT / "colab/sibau_english_generation_v33_colab.zip")
    parser.add_argument("--out", type=Path, default=ROOT / "evaluation/postprocessing_v34_replay")
    args = parser.parse_args()
    with open_bundle(args.results, ROOT / "english_generation_v33_results.zip", "results") as results, open_bundle(args.package, ROOT / "colab/sibau_english_generation_v33_colab.zip", "package") as package:
        manifest = json.loads(results.read("manifest.json"))
        packaged_manifest = json.loads(package.read("PACKAGE_MANIFEST.json"))
        if sha(package.read("PACKAGE_MANIFEST.json")) != manifest["package_manifest_sha256"]:
            raise ValueError("Saved run does not match the frozen V3.3 package")
        prompts = json.loads(results.read("prompts.json"))
        if sha(json.dumps(prompts, sort_keys=True, ensure_ascii=False).encode()) != manifest["prompt_sha256"]:
            raise ValueError("Prompt mismatch")
        contexts = json.loads(results.read("contexts.json"))
        original_rows = load_rows(results.read("answers.jsonl"))
        questions = load_rows(package.read("english_52_v2.jsonl"))
        question_map = {q["id"]: q for q in questions}
        corpus = load_rows(package.read("chunks.jsonl"))
        corpus_map = {c["id"]: c for c in corpus}
        retrieval = {r["id"]: r for r in load_rows(package.read("retrieval_v32.jsonl"))}
        expected = {(label, q["id"]) for label in ("base_rag", "lora_rag") for q in questions}
        keys = [(r["model"], r["id"]) for r in original_rows]
        if len(keys) != 104 or len(set(keys)) != len(keys) or set(keys) != expected:
            raise ValueError("Expected all 104 unique model/question pairs")
        # Freeze the old postprocessor from the original package, rather than
        # approximating its behavior using the modified working-tree code.
        with tempfile.TemporaryDirectory(prefix="sibau_v33_replay_") as temporary:
            folder = Path(temporary) / "frozen_generation_v33"
            folder.mkdir()
            for name in ("__init__.py", "rag.py", "related_retrieval.py", "prompts.py", "grounding.py"):
                source = "sibau_eval/" + name
                payload = package.read(source)
                if sha(payload) != packaged_manifest[source]:
                    raise ValueError(f"Frozen code mismatch: {source}")
                (folder / name).write_bytes(payload)
            sys.path.insert(0, temporary)
            try:
                frozen = importlib.import_module("frozen_generation_v33.grounding")
                replay = []
                for row in original_rows:
                    question = row["question"]
                    chunks = contexts[row["id"]]
                    expected_question = question_map[row["id"]]
                    if question != expected_question["question"] or row["reference_answer"] != expected_question["answer"]:
                        raise ValueError("Saved benchmark row was changed")
                    original_chunks = [corpus_map[cid] for cid in retrieval[row["id"]]["retrieved_ids"]]
                    if frozen.select_generation_context(question, original_chunks, corpus) != chunks:
                        raise ValueError("Saved context does not match frozen V3.3 scope selection")
                    kwargs = {"token_limit_reached": row["token_limit_reached"]}
                    before = frozen.finalize_answer(question, chunks, row["raw_answer"], **kwargs)
                    if before["answer"] != row["final_answer"] or before["answer_origin"] != row["answer_origin"]:
                        raise ValueError(f"Frozen V3.3 replay mismatch: {row['model']} {row['id']}")
                    after = finalize_answer(question, chunks, row["raw_answer"], **kwargs)
                    passages = select_passages(question, chunks) if after["answer_origin"] == "source_excerpt" else []
                    for passage in passages:
                        chunk = chunks[passage["chunk_index"]]
                        text = chunk.get("body") or chunk.get("text") or ""
                        if text[passage["start"]:passage["end"]] != passage["text"] or is_contents(text):
                            raise ValueError("Excerpt must be an exact non-contents source slice")
                    if before["answer_origin"] in ("source_fields", "guard") and before["answer"] != after["answer"]:
                        raise ValueError("Existing source-field renderer or guard changed")
                    replay.append({
                        "id": row["id"], "model": row["model"], "question": question,
                        "answerable": row["answerable"], "reference_answer": row["reference_answer"],
                        "raw_answer": row["raw_answer"], "before_answer": before["answer"],
                        "before_origin": before["answer_origin"], "after_answer": after["answer"],
                        "after_origin": after["answer_origin"], "warnings_before": before["verification_warnings"],
                        "warnings_after": after["verification_warnings"],
                        "passages": [{**p, "found": sorted(p["found"])} for p in passages],
                        "numeric_warnings_after": numeric_claim_warnings(after["answer"], question, chunks),
                        "retrieved_ids": row["retrieved_ids"],
                    })
            finally:
                sys.path.remove(temporary)
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {"scope": "Offline replay of 104 saved raw outputs on 52 English development questions. No new model, training or retrieval run.",
               "checks": {"all_frozen_v33_outputs_reproduced": True, "all_excerpt_ranges_literal_and_not_contents": True,
                          "all_existing_source_fields_and_guards_unchanged": True},
               "models": {}, "accuracy": "Not measured. Literal support and format checks do not establish completeness or semantic accuracy."}
    for label in ("base_rag", "lora_rag"):
        group = [r for r in replay if r["model"] == label]
        summary["models"][label] = {
            "before_origins": dict(Counter(r["before_origin"] for r in group)),
            "after_origins": dict(Counter(r["after_origin"] for r in group)),
            "changed_answers": [r["id"] for r in group if r["before_answer"] != r["after_answer"]],
            "answerable_refusal_before": [r["id"] for r in group if r["answerable"] and r["before_origin"] == "refusal"],
            "answerable_refusal_after": [r["id"] for r in group if r["answerable"] and r["after_origin"] == "refusal"],
        }
    provenance = {"results_archive_sha256": sha(args.results.read_bytes()) if args.results.is_file() else None,
                  "results_input": "original ZIP" if args.results.is_file() else "frozen model-free directory bundle",
                  "baseline_package_manifest_sha256": manifest["package_manifest_sha256"],
                  "code_sha256": {name: sha((ROOT / name).read_bytes()) for name in
                                  ("sibau/grounding.py", "sibau/evidence_text.py", "sibau/evidence_selection.py", "sibau/rag.py")}}
    for name, value in (("summary.json", summary), ("manifest.json", provenance), ("contexts.json", contexts)):
        (args.out / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out / "results.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in replay), encoding="utf-8")
    with (args.out / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, quoting=csv.QUOTE_ALL)
        writer.writerow(["id", "model", "question", "before_origin", "after_origin", "before_answer", "after_answer", "rating_before", "rating_after", "notes"])
        for row in replay:
            writer.writerow([row[k] for k in ("id", "model", "question", "before_origin", "after_origin", "before_answer", "after_answer")] + ["", "", ""])
    report = ["V3.4 postprocessing replay", "", summary["scope"], "", summary["accuracy"], ""]
    for label, values in summary["models"].items():
        report.extend([label, "Before: " + str(values["before_origins"]), "After: " + str(values["after_origins"]),
                       "Answerable refusals after: " + str(values["answerable_refusal_after"]), ""])
    report.extend(["All frozen V3.3 outputs reproduced; all old source-field answers and guards unchanged.",
                   "All selected excerpts are exact source ranges and exclude contents pages.",
                   "No 90-word cuts are made; existing OCR/chunk fragments can remain in the source.",
                   "Citation recovery requires literal sentences and adjacent conditions; no fuzzy citation attachment.",
                   "Review comparison.csv and contexts.json before claiming improved factual accuracy."])
    (args.out / "REPORT.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("Review files:", args.out)


if __name__ == "__main__":
    main()
