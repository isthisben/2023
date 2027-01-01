"""Download pinned public benchmark data. No executable code is loaded from a dataset."""
from pathlib import Path
import json
import hashlib
import urllib.request
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache"
FILES = json.loads((ROOT / "test/datasets.lock.json").read_text())


def dataset(key):
    name = key + ".parquet"
    meta = FILES[name]
    path = CACHE / name
    CACHE.mkdir(exist_ok=True)
    if not path.exists():
        url = f"https://huggingface.co/datasets/{meta['repo']}/resolve/{meta['revision']}/{meta['path']}"
        with urllib.request.urlopen(url,timeout=90) as response:
            payload = response.read(64 << 20)
        if hashlib.sha256(payload).hexdigest() != meta["sha256"]:
            raise ValueError(f"Incorrect downloaded dataset hash for {key}")
        path.write_bytes(payload)
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError(f"Incorrect cached dataset hash for {key}")
    return pq.read_table(path).to_pylist()


if __name__ == "__main__":
    for name in FILES:
        rows = dataset(name.removesuffix(".parquet"))
        print(name, len(rows), list(rows[0]), flush=True)

