# Fresh Colab T4 GPU runtime. Upload sibau_english_generation_v33_colab.zip.
from google.colab import files
from pathlib import Path
import hashlib
import io
import json
import subprocess
import sys
import zipfile

uploaded = files.upload()
name = next((n for n in uploaded if n.endswith(".zip")), None)
if name is None:
    raise ValueError("Upload sibau_english_generation_v33_colab.zip")
root = Path("/content/sibau_english_generation_v33")
root.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(uploaded[name])) as archive:
    if "run_english_generation_v33.py" not in archive.namelist():
        raise ValueError("Wrong package: upload the English generation package")
    for member in archive.namelist():
        if not (root / member).resolve().is_relative_to(root.resolve()):
            raise ValueError("Invalid archive path")
    manifest = json.loads(archive.read("PACKAGE_MANIFEST.json"))
    for member, expected in manifest.items():
        if hashlib.sha256(archive.read(member)).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch: {member}")
    archive.extractall(root)
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                       "transformers>=4.57,<6", "peft>=0.21.2,<1", "accelerate>=1.10,<2", "safetensors>=0.6"])
subprocess.run([sys.executable, "-u", str(root / "run_english_generation_v33.py")], check=True)
files.download(str(root / "english_generation_v33_results.zip"))
