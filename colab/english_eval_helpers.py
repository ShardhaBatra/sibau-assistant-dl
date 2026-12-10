"""Pure evaluation helpers. No model imports or automatic accuracy claims."""
import hashlib
import json
import random
import re


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def make_contexts(questions, retrieval_rows, chunks):
    ids = [r["id"] for r in retrieval_rows]
    if len(ids) != len(set(ids)) or set(ids) != {q["id"] for q in questions}:
        raise ValueError("Retrieval rows must cover every English question exactly once")
    lookup = {r["id"]: r for r in retrieval_rows}
    chunk_map = {c["id"]: c for c in chunks}
    contexts = {}
    for question in questions:
        if question.get("lang") != "en":
            raise ValueError("This evaluation is English only")
        row = lookup[question["id"]]
        if row["question"] != question["question"]:
            raise ValueError("Retrieval question mismatch")
        # Do not add reference IDs or reference text to retrieved context.
        contexts[question["id"]] = [chunk_map[cid] for cid in row["retrieved_ids"]]
    return contexts


def make_messages(question, chunks, build_messages):
    messages = build_messages(question, chunks)
    messages[0]["content"] += (
        " Cite supporting context passages using their numbered labels, such as [1]. "
        "Use only labels supplied in this context."
    )
    return messages


def citation_check(answer, count):
    labels = [int(n) for n in re.findall(r"\[(\d+)\]", answer)]
    return {"labels": labels, "invalid_labels": sorted({n for n in labels if not 1 <= n <= count}),
            "has_citation": bool(labels)}


def blind_pairs(question_ids):
    rng = random.Random(42)
    pairs = {}
    for qid in question_ids:
        models = ["base_rag", "lora_rag"]
        rng.shuffle(models)
        pairs[qid] = dict(zip(("X", "Y"), models))
    return pairs


def diagnostic_summary(rows):
    result = {}
    for label in ("base_rag", "lora_rag"):
        group = [r for r in rows if r["model"] == label]
        positive = [r for r in group if r["answerable"]]
        negative = [r for r in group if not r["answerable"]]
        result[label] = {
            "questions": len(group),
            "raw_answerable_refusals": sum(r["raw_refused"] for r in positive),
            "raw_unanswerable_refusals": sum(r["raw_refused"] for r in negative),
            "guarded_answerable_refusals": sum(r["final_refused"] for r in positive),
            "guarded_unanswerable_refusals": sum(r["final_refused"] for r in negative),
            "guard_overrides": sum(r["guard_reason"] is not None for r in group),
            "token_limit_reached": sum(r["token_limit_reached"] for r in group),
            "answers_with_invalid_citation_labels": sum(bool(r["citation_check"]["invalid_labels"]) for r in group),
            "answers_with_numeric_warnings": sum(bool(r["numeric_warnings"]) for r in group),
            "mean_generation_s": round(sum(r["generation_s"] for r in group) / len(group), 3) if group else None,
        }
    result["accuracy"] = "Pending evidence-based human rating; diagnostic flags are not correctness scores."
    result["scope"] = "52 English development/regression questions; not an untouched test."
    return result
