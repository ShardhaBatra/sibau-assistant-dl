"""Check manually audited evidence IDs against the current local index."""
import json
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "index" / "chunks.jsonl"
MAPPING = ROOT / "evaluation" / "local_verified_evidence.json"


def main():
    if not INDEX.is_file():
        raise FileNotFoundError(INDEX)
    if not MAPPING.is_file():
        raise FileNotFoundError(MAPPING)

    with INDEX.open(encoding="utf-8") as stream:
        chunks = [json.loads(line) for line in stream if line.strip()]

    available = {chunk["id"] for chunk in chunks}
    mapping = json.loads(MAPPING.read_text(encoding="utf-8"))
    for name, expected in mapping.get("index", {}).get("sha256", {}).items():
        with (ROOT / "index" / name).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise SystemExit(f"Index fingerprint changed: {name}. Re-audit evidence mappings.")
    by_id = {chunk["id"]: chunk for chunk in chunks}

    missing = {}
    for question_id, chunk_ids in mapping["questions"].items():
        absent = [chunk_id for chunk_id in chunk_ids if chunk_id not in available]
        if absent:
            missing[question_id] = absent

    print("Index chunks:", len(chunks))
    print("Unique chunk IDs:", len(available))
    print("Audited questions:", len(mapping["questions"]))
    if missing:
        print("Missing evidence IDs:", json.dumps(missing, indent=2))
        raise SystemExit(1)

    for cid, expected in mapping.get("evidence_body_sha256", {}).items():
        if cid not in by_id or hashlib.sha256(by_id[cid]["body"].encode()).hexdigest() != expected:
            raise SystemExit(f"Evidence text changed: {cid}. Re-audit this mapping.")

    print("All mapped evidence IDs and stored index/passage fingerprints match.")


if __name__ == "__main__":
    main()
