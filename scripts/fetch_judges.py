"""Install pinned local VLMs and verify LFS SHA-256 or Git blob IDs."""

import concurrent.futures as cf
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lab"))
from core.settings import ROOT, STORE


def verify(p, n, h):
    if not p.is_file() or p.stat().st_size != n:
        return False
    if len(h) == 40:
        return hashlib.sha1(f"blob {n}\0".encode() + p.read_bytes()).hexdigest() == h
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == h


def fetch(job):
    url, mirror, p, i, end = job
    for attempt in range(15):
        if p.exists() and p.stat().st_size == end - i:
            return
        u = (
            mirror
            if attempt % 7 != 6 and p.name.startswith(".model.safetensors.")
            else url + "?download=true"
        )
        r = subprocess.run(
            [
                "curl",
                "-fsSL",
                "--max-time",
                "40",
                "--max-filesize",
                str(max(8192, end - i)),
                "-r",
                f"{i}-{end - 1}",
                u,
                "-o",
                p,
            ]
        )
        if r.returncode == 0 and p.stat().st_size == end - i:
            return
        time.sleep(1)
    raise RuntimeError(str(p))


def install(m):
    root = STORE / m["repo"].split("/")[-1]
    root.mkdir(parents=True, exist_ok=True)
    jobs = []
    files = []
    for name, (n, h) in m["files"].items():
        out = root / name
        if verify(out, n, h):
            continue
        if out.exists():
            raise RuntimeError(f"Existing file failed validation: {out}")
        url = f"https://huggingface.co/{m['repo']}/resolve/{m['rev']}/{name}"
        chunks = []
        size = 32 * 1024**2
        for i in range(0, n, size):
            p = root / f".{name}.{i}.chunk"
            chunks.append(p)
            jobs.append(
                (
                    url,
                    f"https://modelscope.cn/models/{m['repo']}/resolve/master/{name}",
                    p,
                    i,
                    min(i + size, n),
                )
            )
        files.append((out, n, h, chunks))
    with cf.ThreadPoolExecutor(4) as pool:
        tasks = [pool.submit(fetch, j) for j in jobs]
        for out, n, h, chunks in files:
            for _ in chunks:
                tasks.pop(0).result()
            tmp = out.with_suffix(out.suffix + ".part")
            with tmp.open("wb") as f:
                for p in chunks:
                    f.write(p.read_bytes())
            if not verify(tmp, n, h):
                for p in chunks:
                    p.unlink()
                raise RuntimeError(str(tmp))
            tmp.replace(out)
            for p in chunks:
                p.unlink()
            print("OK", out, flush=True)


if __name__ == "__main__":
    registry = json.loads((ROOT / "judges.json").read_text())
    for key in sys.argv[1:] or registry:
        install(registry[key])
