"""Download the five pinned model files and verify their upstream fingerprints."""
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
import json
import shutil

ROOT = Path(__file__).resolve().parent
MODELS = {
    "reader": ("Xenova/flan-t5-small", "311454e83bc784267fd7eef5940ee854144abbec",
               ["tokenizer.json", "onnx/encoder_model_quantized.onnx", "onnx/decoder_model_quantized.onnx"]),
    "embedder": ("Xenova/all-MiniLM-L6-v2", "751bff37182d3f1213fa05d7196b954e230abad9",
                 ["tokenizer.json", "onnx/model_quantized.onnx"]),
}


def fetch(item):
    name, repo, rev, filename, entry = item
    target = ROOT / ".models" / name / filename
    target.parent.mkdir(exist_ok=True, parents=True)
    tmp = target.with_suffix(target.suffix + ".partial")
    def valid(path):
        if not path.exists() or path.stat().st_size != entry["size"]:
            return False
        if "lfs" in entry:
            with path.open("rb") as source:
                return hashlib.file_digest(source, "sha256").hexdigest() == entry["lfs"]["sha256"]
        data = path.read_bytes()
        return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == entry["blobId"]
    if not valid(target):
        with urlopen(f"https://huggingface.co/{repo}/resolve/{rev}/{filename}?download=true", timeout=120) as source, tmp.open("wb") as output:
            shutil.copyfileobj(source, output)
        if not valid(tmp):
            raise ValueError(f"Fingerprint or size mismatch for {filename}")
        tmp.replace(target)
    return f"{name}/{filename} verified"


def main():
    jobs = []
    for name, (repo, rev, files) in MODELS.items():
        with urlopen(f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true", timeout=30) as source:
            info = json.load(source)
        entries = {e["rfilename"]: e for e in info["siblings"]}
        jobs.extend((name, repo, rev, f, entries[f]) for f in files)
    with ThreadPoolExecutor(max_workers=5) as pool:
        for status in pool.map(fetch, jobs):
            print(status, flush=True)


if __name__ == "__main__":
    main()
