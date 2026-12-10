"""Run the corrected English regression benchmark through modes A-D.

  python -m evaluation.run_eval --modes A B C D
Outputs: evaluation/results.jsonl and evaluation/rating_sheet.csv (fill `rating` by hand: correct/partial/wrong).
The default benchmark has been used for development; it is not an untouched test.
Use --test explicitly for another dataset.
"""
import argparse
import csv
import json
from pathlib import Path

from sibau import config, pipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=Path, default=Path(__file__).resolve().parent / "benchmarks" / "english_52_v2.jsonl")
    ap.add_argument("--modes", nargs="+", default=list("ABCD"))
    ap.add_argument("--out", type=Path, default=Path("evaluation"))
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.test, encoding="utf-8") if l.strip()]
    a.out.mkdir(exist_ok=True)
    results = []
    for mode in a.modes:
        for r in rows:
            res = pipeline.answer(r["question"], mode)
            retrieved = [s["id"] for s in res["sources"]]
            gold = r.get("chunk_ids", [])
            results.append({
                "id": r["id"], "mode": mode, "question": r["question"], "gold_answer": r["answer"],
                "answerable": r.get("answerable", True), "lang": r.get("lang", "en"),
                "answer": res["answer"], "refused": res["refused"], "latency_s": res["latency_s"],
                "retrieved_ids": retrieved,
                "retrieval_hit": (any(g in retrieved for g in gold) if gold and pipeline.MODES[mode]["rag"] else None),
            })
            print(f"[{mode}] {r['id']} done")
    with open(a.out / "results.jsonl", "w", encoding="utf-8") as f:
        for x in results:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with open(a.out / "rating_sheet.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "mode", "question", "gold_answer", "answer", "rating(correct/partial/wrong)", "hallucinated(y/n)"])
        for x in results:
            w.writerow([x["id"], x["mode"], x["question"], x["gold_answer"], x["answer"], "", ""])
    print(f"Wrote {a.out/'results.jsonl'} and {a.out/'rating_sheet.csv'}")
    print("Next: rate the CSV by hand, then python -m evaluation.summarize")


if __name__ == "__main__":
    main()
