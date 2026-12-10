# Select a T4 GPU runtime first. Upload sibau_retrieval_v32_colab.zip when prompted.
from google.colab import files
from pathlib import Path
import importlib.util
import io
import subprocess
import sys
import zipfile

uploaded = files.upload()
name = next((n for n in uploaded if n.endswith(".zip")), None)
if name is None:
    raise ValueError("Upload sibau_retrieval_v32_colab.zip.")
root = Path("/content/sibau_retrieval_v32_package")
root.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(uploaded[name])) as archive:
    if "run_comparison_v32.py" not in archive.namelist():
        raise ValueError("This is not the retrieval V3.2 package.")
    for member in archive.namelist():
        if not (root / member).resolve().is_relative_to(root.resolve()):
            raise ValueError("Invalid archive path.")
    archive.extractall(root)
missing = [package for module, package in (("sentence_transformers", "sentence-transformers"),
                                          ("sklearn", "scikit-learn"))
           if importlib.util.find_spec(module) is None]
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
subprocess.run([sys.executable, "-u", str(root / "run_comparison_v32.py")], check=True)
files.download(str(root / "comparison_v32_results.zip"))
