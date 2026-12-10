"""Package the exact baseline, proposed retrieval, fixed index and Colab runner."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    source = ROOT / "colab"
    baseline_manifest = json.loads((ROOT / "evaluation/retrieval_benchmark_v2/manifest.json").read_text())
    baseline = (source / "rag_baseline.py").read_bytes()
    if hashlib.sha256(baseline).hexdigest() != baseline_manifest["code_sha256"]["sibau/rag.py"]:
        raise ValueError("Baseline source does not match the measured V2 run.")
    entries = {"sibau_colab/__init__.py": b"", "sibau_colab/rag_baseline.py": baseline}
    for name in ("config.py", "retriever.py", "rag.py", "related_retrieval.py"):
        entries[f"sibau_colab/{name}"] = (ROOT / "sibau" / name).read_bytes()
    for name in ("chunks.jsonl", "embeddings.npy", "meta.json"):
        payload = (ROOT / "index" / name).read_bytes()
        if hashlib.sha256(payload).hexdigest() != baseline_manifest["index_sha256"][name]:
            raise ValueError(f"Index changed: {name}")
        entries[f"index/{name}"] = payload
    for name in ("run_comparison.py", "paste_in_colab.py", "README.txt"):
        entries[name] = (source / name).read_bytes()
    entries["english_52_v2.jsonl"] = (ROOT / "evaluation/benchmarks/english_52_v2.jsonl").read_bytes()
    entries["english_52_v2.manifest.json"] = (ROOT / "evaluation/benchmarks/english_52_v2.manifest.json").read_bytes()
    entries["historical_cpu_baseline_summary.json"] = (ROOT / "evaluation/retrieval_benchmark_v2/summary.json").read_bytes()
    manifest = {name: hashlib.sha256(payload).hexdigest() for name, payload in entries.items()}
    entries["PACKAGE_MANIFEST.json"] = json.dumps(manifest, indent=2).encode()
    target = source / "sibau_retrieval_v3_colab.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, payload in entries.items():
            archive.writestr(name, payload)
    with zipfile.ZipFile(target) as archive:
        assert archive.testzip() is None
        for name, expected in manifest.items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == expected
    print(f"Built and verified {target}: {target.stat().st_size / 1024**2:.2f} MiB, {len(entries)} files.")
    print("No neural inference executed.")


if __name__ == "__main__":
    main()
