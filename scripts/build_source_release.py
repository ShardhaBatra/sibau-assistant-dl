"""Create a source-only handover with an explicit allowlist and checksums."""
import hashlib
import json
from pathlib import Path
import re
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ("sibau", "backend", "frontend", "scripts", "training", "tests", "data", "index", "evaluation", "colab", "docs", ".github")
SUFFIXES = {".py", ".md", ".txt", ".json", ".jsonl", ".csv", ".yml", ".yaml", ".npy", ".pdf"}


def main():
    candidates = [ROOT / "README.md", ROOT / ".gitignore", ROOT / ".gitattributes", ROOT / ".env.example"]
    candidates += list(ROOT.glob("requirements*.txt"))
    for folder in FOLDERS:
        candidates += [p for p in (ROOT / folder).rglob("*") if p.is_file()]
    entries = {}
    for path in candidates:
        relative = path.relative_to(ROOT).as_posix()
        if "__pycache__" in path.parts or path.suffix.lower() not in SUFFIXES and relative not in (".gitignore", ".gitattributes", ".env.example"):
            continue
        if path.suffix == ".pdf" and not relative.startswith("data/raw/"):
            continue
        if path.suffix == ".npy" and relative != "index/embeddings.npy":
            continue
        if any(word in relative.lower() for word in ("unofficial_transcript", "siba_unoff")):
            raise ValueError(f"Personal transcript must not be published: {relative}")
        payload = path.read_bytes()
        if path.suffix not in (".pdf", ".npy"):
            text = payload.decode("utf-8")
            # Do not print matched values. Office addresses and blank forms are
            # source data; authentication tokens/private keys are not.
            if re.search(r"hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----", text):
                raise ValueError(f"Credential-shaped material requires review: {relative}")
        entries[relative] = payload
    manifest = {name: hashlib.sha256(payload).hexdigest() for name, payload in sorted(entries.items())}
    entries["SOURCE_MANIFEST.json"] = json.dumps({"files": manifest,
        "excluded": ["credentials", "chat databases", "model weights", "model-containing archives", "virtual environments", "personal report copies"],
        "scope": "English research prototype; not a factual-accuracy certification"}, indent=2).encode()
    output = ROOT / "release/sibau_english_research_prototype_source.zip"
    output.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, payload in sorted(entries.items()):
            archive.writestr(name, payload)
    with zipfile.ZipFile(output) as archive:
        assert archive.testzip() is None
        for name, expected in manifest.items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == expected
    print(f"Verified source release: {output}; {len(entries)} files; {output.stat().st_size / 1024**2:.2f} MiB")


if __name__ == "__main__":
    main()
