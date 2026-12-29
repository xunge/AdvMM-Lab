"""Build disjoint, class-balanced image test pairs and local LPIPS weights."""

import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lab"))
from core.settings import CORPORA, PROJECT, STORE, corpus_dir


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
    for key in sys.argv[1:] or CORPORA:
        spec = CORPORA[key]
        path = asset(PROJECT / "data" / f"{key}.parquet", spec["url"], spec["sha256"])
        root = corpus_dir(key)
        root.mkdir(exist_ok=True)
        labels = list(spec["labels"])
        groups = [[] for _ in labels]
        seen = set()
        for i, r in enumerate(pq.ParquetFile(path).read(use_threads=False).to_pylist()):
            label = r.get("fine_label", r.get("label"))
            if label not in spec["indices"]:
                continue
            bucket = groups[spec["indices"].index(label)]
            if len(bucket) >= 20:
                continue
            im = (
                Image.open(io.BytesIO((r.get("img") or r["image"])["bytes"]))
                .convert("RGB")
                .resize((224, 224), Image.Resampling.BICUBIC)
            )
            digest = hashlib.sha256(im.tobytes()).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            im.save(root / f"{i}.png")
            bucket.append(i)
        if len(seen) != 200:
            raise ValueError(key)
        print(key, len(seen), flush=True)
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
