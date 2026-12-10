"""Pick MIN_SCORE: compare top-1 scores of answerable vs unanswerable test questions."""
import json
from sibau import config
from sibau.retriever import Retriever

r = Retriever.load(config.INDEX_DIR)
rows = [json.loads(l) for l in open(config.QA_DIR / "sft" / "test_qa.jsonl", encoding="utf-8")]
rows += [json.loads(l) for l in open(config.QA_DIR / "sft" / "val_qa.jsonl", encoding="utf-8")] if (config.QA_DIR / "sft" / "val_qa.jsonl").exists() else []
ans, unans = [], []
for x in rows:
    top = r.search(x["question"], k=1, min_score=-1)
    s = top[0]["score"] if top else 0.0
    (ans if x.get("answerable", True) else unans).append(s)
print("answerable   top-1 scores: min %.3f  mean %.3f" % (min(ans), sum(ans) / len(ans)) if ans else "no answerable")
print("unanswerable top-1 scores: max %.3f  mean %.3f" % (max(unans), sum(unans) / len(unans)) if unans else "no unanswerable")
if ans and unans:
    print("Suggested SIBAU_MIN_SCORE = %.3f (midpoint; check the overlap yourself)" % ((min(ans) + max(unans)) / 2))
