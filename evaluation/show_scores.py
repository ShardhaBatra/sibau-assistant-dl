"""Debug tool: for each question, show the best-matching chunks and their scores.

  python -m evaluation.show_scores "attendance needed to pass" "weather in Sukkur today"
  python -m evaluation.show_scores --k 5 "how many absences lead to F grade"
"""
import argparse

from sibau import config
from sibau.retriever import Retriever

ap = argparse.ArgumentParser()
ap.add_argument("questions", nargs="+")
ap.add_argument("--k", type=int, default=3, help="chunks to show per question")
a = ap.parse_args()

r = Retriever.load(config.INDEX_DIR)
print(f"Index: {len(r.chunks)} chunks, {len({c['doc'] for c in r.chunks})} documents | backend={r.embedder.backend} | MIN_SCORE={config.MIN_SCORE}")
for q in a.questions:
    print(f"\nQ: {q}")
    for h in r.search(q, k=a.k, min_score=-1):
        ok = "ACCEPT" if h["score"] >= config.MIN_SCORE else "reject"
        print(f"  {h['score']:.3f} {ok}  {h['doc'][:34]} > {h['section'][:40]}")