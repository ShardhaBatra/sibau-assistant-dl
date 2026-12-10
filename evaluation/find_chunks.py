"""Look inside your knowledge base: search chunks.jsonl for a word and print where it was found.

  python -m evaluation.find_chunks "attendance"
  python -m evaluation.find_chunks "probation" --show 3
"""
import argparse
import json
import re

from sibau import config

ap = argparse.ArgumentParser()
ap.add_argument("word")
ap.add_argument("--show", type=int, default=8, help="how many matches to print")
a = ap.parse_args()
chunks = [json.loads(l) for l in open(config.INDEX_DIR / "chunks.jsonl", encoding="utf-8")]
hits = [c for c in chunks if re.search(a.word, c["body"], re.I)]
print(f"'{a.word}' appears in {len(hits)} of {len(chunks)} chunks\n")
for c in hits[:a.show]:
    m = re.search(a.word, c["body"], re.I)
    s = max(0, m.start() - 120)
    print(f"[{c['id']}] {c['doc']} > {c['section'][:50]} (page {c['page']})")
    print("   ..." + c["body"][s:m.end() + 220].replace("\n", " ") + "...\n")