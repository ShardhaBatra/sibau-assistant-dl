"""QA pairs + chunks -> train/val/test JSONL in chat format.

* Split is by `group` so paraphrases of one question never leak across splits.
* Every answerable question yields a WITH-context example (for mode D) and a NO-context example
  (for mode C). Unanswerable questions yield refusal examples in both formats.
* Test split is written both as chat data and as a plain QA file for evaluation.

Usage: python -m scripts.build_sft_data [--qa data/qa/qa.jsonl] [--test-frac 0.15 --val-frac 0.1]
"""
import argparse
import json
import random
from pathlib import Path

from sibau import config
from sibau.prompts import REFUSAL, build_messages


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def split_groups(rows, val_frac, test_frac, seed):
    # answerable aur unanswerable groups alag alag split hote hain
    un = {r["group"] for r in rows if not r.get("answerable", True)}
    all_groups = sorted({r["group"] for r in rows})
    strata = [
        (sorted(g for g in all_groups if g not in un), 1),
        (sorted(un), 5),  # unanswerable ke test mein kam az kam 3 groups
    ]
    test, val = set(), set()
    for i, (groups, min_test) in enumerate(strata):
        random.Random(seed + i).shuffle(groups)
        n = len(groups)
        n_test = max(min_test, round(n * test_frac)) if n >= 3 else 0
        n_val = max(1, round(n * val_frac)) if n >= 6 else 0
        test |= set(groups[:n_test])
        val |= set(groups[n_test:n_test + n_val])
    out = {"train": [], "val": [], "test": []}
    for r in rows:
        out["test" if r["group"] in test else "val" if r["group"] in val else "train"].append(r)
    return out


def to_examples(rows, by_id):
    ex = []
    for r in rows:
        ans = r["answer"] if r.get("answerable", True) else REFUSAL
        ctx = [by_id[c] for c in r.get("chunk_ids", []) if c in by_id]
        if r.get("answerable", True) and ctx:
            ex.append({"messages": build_messages(r["question"], ctx) + [{"role": "assistant", "content": ans}]})
        elif not r.get("answerable", True):
            # refusal with weak/irrelevant context: teaches "context does not contain it -> refuse"
            ex.append({"messages": build_messages(r["question"], ctx or []) + [{"role": "assistant", "content": ans}]}
                      if ctx else {"messages": build_messages(r["question"], [{"doc": "-", "section": "-", "body": "No relevant passage found."}]) + [{"role": "assistant", "content": ans}]})
        ex.append({"messages": build_messages(r["question"]) + [{"role": "assistant", "content": ans}]})
    return ex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa", type=Path, default=config.QA_DIR / "qa.jsonl")
    ap.add_argument("--chunks", type=Path, default=config.INDEX_DIR / "chunks.jsonl")
    ap.add_argument("--out", type=Path, default=config.QA_DIR / "sft")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    if not a.qa.exists():
        fallback = config.ROOT / "data" / "sample" / "sample_qa.jsonl"
        print(f"{a.qa} not found -> using SAMPLE data {fallback} (replace with your real QA set!)")
        a.qa = fallback
    rows = load_jsonl(a.qa)
    by_id = {c["id"]: c for c in load_jsonl(a.chunks)}
    missing = {c for r in rows for c in r.get("chunk_ids", []) if c not in by_id}
    if missing:
        print(f"WARNING: {len(missing)} chunk ids not in chunks.jsonl (re-ingest changed ids?): {sorted(missing)[:5]}")
    parts = split_groups(rows, a.val_frac, a.test_frac, a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    for name, part in parts.items():
        with open(a.out / f"{name}_qa.jsonl", "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        if name != "test":
            exs = to_examples(part, by_id)
            random.Random(a.seed).shuffle(exs)
            with open(a.out / f"{name}.jsonl", "w", encoding="utf-8") as f:
                for e in exs:
                    f.write(json.dumps(e, ensure_ascii=False) + "\n")
            print(f"{name}: {len(part)} QA -> {len(exs)} training examples")
        else:
            print(f"test: {len(part)} QA (held out, evaluation only)")
    print(f"Written to {a.out}")


if __name__ == "__main__":
    main()
