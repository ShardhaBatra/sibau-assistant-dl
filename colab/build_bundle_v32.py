"""Package a verified V3.1/V3.2 comparison without neural inference."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def main():
    folder = ROOT / "colab"
    entries = {"sibau_colab/__init__.py": b""}
    with zipfile.ZipFile(ROOT / "comparison_v31_results.zip") as returned:
        run_manifest = json.loads(returned.read("manifest.json"))
    with zipfile.ZipFile(folder / "sibau_retrieval_v31_colab.zip") as frozen:
        manifest = json.loads(frozen.read("PACKAGE_MANIFEST.json"))
        for name in frozen.namelist():
            if name.startswith("sibau_colab/") and name.endswith(".py"):
                payload = frozen.read(name)
                if sha(payload) != manifest[name] or sha(payload) != run_manifest["code_sha256"][name]:
                    raise ValueError(f"V3.1 differs from the returned benchmark run: {name}")
                entries[name.replace("sibau_colab/", "sibau_v31/", 1)] = payload
    for name in ("config.py", "retriever.py", "rag.py", "related_retrieval.py"):
        entries["sibau_colab/" + name] = (ROOT / "sibau" / name).read_bytes()
    # Routing is the only production module changed for this version.
    for name in ("config.py", "retriever.py", "rag.py"):
        if entries["sibau_colab/" + name] != entries["sibau_v31/" + name]:
            raise ValueError(f"Unexpected production change: {name}")
    for name, expected in run_manifest["index_sha256"].items():
        payload = (ROOT / "index" / name).read_bytes()
        if sha(payload) != expected:
            raise ValueError(f"Index changed: {name}")
        entries["index/" + name] = payload
    payload = (ROOT / "evaluation/benchmarks/english_52_v2.jsonl").read_bytes()
    if sha(payload) != run_manifest["benchmark_sha256"]:
        raise ValueError("Benchmark changed")
    entries["english_52_v2.jsonl"] = payload
    entries["english_52_v2.manifest.json"] = (ROOT / "evaluation/benchmarks/english_52_v2.manifest.json").read_bytes()
    for name in ("run_comparison_v32.py", "paste_in_colab_v32.py"):
        entries[name] = (folder / name).read_bytes()
    entries["README.txt"] = (folder / "README_V32.txt").read_bytes()
    entries["V31_RUN_MANIFEST.json"] = json.dumps(run_manifest, indent=2).encode()
    manifest = {name: sha(payload) for name, payload in entries.items()}
    entries["PACKAGE_MANIFEST.json"] = json.dumps(manifest, indent=2).encode()
    target = folder / "sibau_retrieval_v32_colab.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, payload in entries.items():
            archive.writestr(name, payload)
    with zipfile.ZipFile(target) as archive:
        assert archive.testzip() is None
        for name, expected in manifest.items():
            assert sha(archive.read(name)) == expected
    print(f"Verified {target}: {target.stat().st_size / 1024**2:.2f} MiB, {len(entries)} files")
    print("Frozen V3.1 matches returned run; index/benchmark unchanged; no neural inference executed.")


if __name__ == "__main__":
    main()
