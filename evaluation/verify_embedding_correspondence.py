"""Re-encode all passages offline to verify stored embedding row correspondence.

Uses a local cached model only; never downloads or modifies the index.
"""
import argparse
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = "614241f622f53c4eeff9890bdc4f31cfecc418b3"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, default=(
        Path.home() / ".cache/huggingface/hub/models--intfloat--multilingual-e5-small/snapshots" / SNAPSHOT))
    parser.add_argument("--output", type=Path, default=(
        ROOT / "evaluation/index_benchmark_audit/embedding_correspondence.json"))
    args = parser.parse_args()
    if not args.model_path.is_dir():
        raise SystemExit("Cached encoder missing; provide --model-path. This audit does not download models.")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(4)
    chunks = [json.loads(line) for line in (ROOT / "index/chunks.jsonl").read_text(
        encoding="utf-8").splitlines() if line.strip()]
    stored = np.load(ROOT / "index/embeddings.npy")
    if stored.ndim != 2 or stored.shape[0] != len(chunks):
        raise SystemExit("Invalid matrix shape or chunk count; run the structural audit first.")
    model = SentenceTransformer(str(args.model_path), device="cpu", local_files_only=True)
    start = time.perf_counter()
    print(f"Re-encoding {len(chunks)} passages offline...", flush=True)
    fresh = model.encode(["passage: " + c["text"] for c in chunks], batch_size=32,
                         normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
    if fresh.shape != stored.shape:
        raise SystemExit("Re-encoded dimensions differ from stored dimensions.")
    corresponding = np.einsum("ij,ij->i", stored, fresh)
    best = np.argmax(fresh @ stored.T, axis=1)
    report = {
        "rows_checked": len(chunks), "model_snapshot": args.model_path.name, "offline": True,
        "seconds": round(time.perf_counter() - start, 2),
        "row_cosine_min": float(corresponding.min()), "row_cosine_mean": float(corresponding.mean()),
        "row_cosine_max": float(corresponding.max()),
        "rows_below_0_99": int((corresponding < 0.99).sum()),
        "own_row_top1": int((best == np.arange(len(chunks))).sum()),
        "max_absolute_difference": float(np.max(np.abs(fresh - stored))),
        "lowest_similarity_rows": [
            {"id": chunks[int(i)]["id"], "cosine": float(corresponding[i]),
             "best_stored_row_id": chunks[int(best[i])]["id"]}
            for i in np.argsort(corresponding)[:10]
        ],
        "limitation": "Verifies correspondence with the cached encoder, not provenance or policy correctness.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    if report["rows_below_0_99"]:
        raise SystemExit("Embedding/text correspondence failed; inspect the saved report.")


if __name__ == "__main__":
    main()
