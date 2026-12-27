"""Build disjoint, class-balanced CIFAR-10 test pairs and local LPIPS weights."""

import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lab"))
from settings import PROJECT, STORE


def asset(path, url, digest):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        part = path.with_suffix(".part")
        subprocess.run(
            ["curl", "-fsSL", "--retry", "5", url + "?download=true", "-o", part], check=True
        )
        if hashlib.sha256(part.read_bytes()).hexdigest() != digest:
            raise ValueError(part)
        part.rename(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(path)
    return path


if __name__ == "__main__":
    asset(
        STORE / "LPIPS/squeezenet1_1-b8a52dc0.pth",
        "https://download.pytorch.org/models/squeezenet1_1-b8a52dc0.pth",
        "b8a52dc049b60e4b6ab68ad0df457362afab8b6304b2febdc1650a5dab4d7e7b",
    )
    path = asset(
        PROJECT / "data/cifar10.parquet",
        "https://huggingface.co/datasets/uoft-cs/cifar10/resolve/0b2714987fa478483af9968de7c934580d0bb9a2/plain_text/test-00000-of-00001.parquet",
        "841389e6f2d64f28bf17310e430aebac20ec3ba611a3c5e231dc93c645ce84de",
    )
    root = PROJECT / "data/cifar100pairs"
    root.mkdir(exist_ok=True)
    labels = "airplane car bird cat deer dog frog horse ship truck".split()
    groups = [[] for _ in labels]
    seen = set()
    for i, r in enumerate(pq.ParquetFile(path).read(use_threads=False).to_pylist()):
        bucket = groups[r["label"]]
        if len(bucket) >= 20:
            continue
        im = (
            Image.open(io.BytesIO(r["img"]["bytes"]))
            .convert("RGB")
            .resize((224, 224), Image.Resampling.BICUBIC)
        )
        digest = hashlib.sha256(im.tobytes()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        im.save(root / f"{i}.png")
        bucket.append(i)
    pairs = []
    for j in range(10):
        for a in range(10):
            b = (a + 1 + j % 9) % 10
            pairs.append(
                dict(
                    id=len(pairs) + 1,
                    source=labels[a],
                    target=labels[b],
                    src=groups[a][j],
                    tgt=groups[b][j + 10],
                )
            )
    (root / "pairs.json").write_text(json.dumps(pairs, indent=2) + "\n")
