"""Combine automatic metrics with the hand-filled rating sheet into one table per mode."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=Path("evaluation"))
    ap.add_argument("--sheet", type=Path, default=None)
    a = ap.parse_args()
    res = [json.loads(l) for l in open(a.dir / "results.jsonl", encoding="utf-8")]
    by = defaultdict(list)
    for r in res:
        by[r["mode"]].append(r)
    ratings = {}
    sheet = a.sheet or a.dir / "rating_sheet.csv"
    if sheet.exists():
        for row in csv.DictReader(open(sheet, encoding="utf-8-sig")):
            ratings[(row["id"], row["mode"])] = row
    print(f"{'Mode':<5}{'N':>4}{'Correct%':>10}{'Halluc%':>9}{'RefusalAcc%':>13}{'Hit@k%':>8}{'Latency(s)':>12}")
    for mode in sorted(by):
        rs = by[mode]
        rated = [ratings[(r["id"], mode)] for r in rs if ratings.get((r["id"], mode), {}).get("rating(correct/partial/wrong)", "").strip()]
        corr = (sum(x["rating(correct/partial/wrong)"].strip().lower() == "correct" for x in rated) / len(rated) * 100) if rated else float("nan")
        hall = [x for x in rated if x["hallucinated(y/n)"].strip()]
        hal = (sum(x["hallucinated(y/n)"].strip().lower().startswith("y") for x in hall) / len(hall) * 100) if hall else float("nan")
        # refusal accuracy: unanswerable should be refused, answerable should not be
        ref = sum(r["refused"] == (not r["answerable"]) for r in rs) / len(rs) * 100
        hits = [r["retrieval_hit"] for r in rs if r["retrieval_hit"] is not None]
        hit = sum(hits) / len(hits) * 100 if hits else float("nan")
        lat = sum(r["latency_s"] for r in rs) / len(rs)
        print(f"{mode:<5}{len(rs):>4}{corr:>10.1f}{hal:>9.1f}{ref:>13.1f}{hit:>8.1f}{lat:>12.2f}")


if __name__ == "__main__":
    main()
