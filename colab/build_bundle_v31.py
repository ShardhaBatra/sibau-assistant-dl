"""Build a self-contained triple-comparison bundle without neural inference."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    folder = ROOT / "colab"
    entries = {"sibau_colab/__init__.py": b""}
    with zipfile.ZipFile(folder / "sibau_retrieval_v3_colab.zip") as archive:
        original_manifest = json.loads(archive.read("PACKAGE_MANIFEST.json"))
        for name in archive.namelist():
            if name.startswith("sibau_colab/") and name.endswith(".py"):
                data = archive.read(name)
                if sha(data) != original_manifest[name]:
                    raise ValueError(f"Frozen V3 package checksum mismatch: {name}")
                entries[name.replace("sibau_colab/", "sibau_v3/", 1)] = data
        for name in ("rag.py", "related_retrieval.py"):
            if (folder / "frozen_v3" / name).read_bytes() != entries["sibau_v3/" + name]:
                raise ValueError(f"V3 source is not the verified frozen version: {name}")
    baseline_manifest = json.loads((ROOT / "evaluation/retrieval_benchmark_v2/manifest.json").read_text())
    if sha(entries["sibau_v3/rag_baseline.py"]) != baseline_manifest["code_sha256"]["sibau/rag.py"]:
        raise ValueError("Frozen V2 source mismatch.")
    for name in ("config.py", "retriever.py", "rag.py", "related_retrieval.py"):
        entries["sibau_colab/" + name] = (ROOT / "sibau" / name).read_bytes()
    for name, expected in baseline_manifest["index_sha256"].items():
        payload = (ROOT / "index" / name).read_bytes()
        if sha(payload) != expected:
            raise ValueError(f"Index changed: {name}")
        entries["index/" + name] = payload
    entries["english_52_v2.jsonl"] = (ROOT / "evaluation/benchmarks/english_52_v2.jsonl").read_bytes()
    if sha(entries["english_52_v2.jsonl"]) != baseline_manifest["benchmark_sha256"]:
        raise ValueError("Corrected benchmark changed.")
    entries["english_52_v2.manifest.json"] = (ROOT / "evaluation/benchmarks/english_52_v2.manifest.json").read_bytes()
    for name in ("run_comparison_v31.py", "paste_in_colab_v31.py"):
        entries[name] = (folder / name).read_bytes()
    entries["README.txt"] = (folder / "README_V31.txt").read_bytes()
    manifest = {name: sha(payload) for name, payload in entries.items()}
    entries["PACKAGE_MANIFEST.json"] = json.dumps(manifest, indent=2).encode()
    target = folder / "sibau_retrieval_v31_colab.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, payload in entries.items():
            archive.writestr(name, payload)
    with zipfile.ZipFile(target) as archive:
        assert archive.testzip() is None
        for name, expected in manifest.items():
            assert sha(archive.read(name)) == expected
    print(f"Verified {target}: {target.stat().st_size / 1024**2:.2f} MiB, {len(entries)} files.")
    print("V2 and V3 frozen; index/benchmark unchanged; no neural inference executed.")


if __name__ == "__main__":
    main()
