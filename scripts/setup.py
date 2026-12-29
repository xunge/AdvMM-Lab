"""Recreate the pinned upstream checkouts and verified weight store."""

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lab"))
from core.settings import PROJECT, REPOS, STORE, UPSTREAM


def verify(path, checksum):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == checksum


def url(name, checksum):
    folder, file = name.split("/", 1)
    if folder == "stable-diffusion-v1-5":
        return f"https://modelscope.cn/models/AI-ModelScope/{folder}/resolve/master/{file}"
    if folder == "dinov2-base":
        return f"https://modelscope.cn/models/facebook/dinov2-base/resolve/master/{file}"
    if folder == "openai-clip":
        return f"https://openaipublic.azureedge.net/clip/models/{checksum}/{file}"
    if folder == "VL-Lab":
        return None
    repo = {
        "AnyAttack": "jiamingzz/anyattack",
        "clip-vit-base-patch16": "openai/" + folder,
        "clip-vit-base-patch32": "openai/" + folder,
        "Qwen2.5-VL-3B-Instruct": "Qwen/" + folder,
        "CLIP-ViT-g-14-laion2B-s12B-b42K": "laion/" + folder,
    }[folder]
    if folder == "AnyAttack":
        file = "checkpoints/" + file
    return f"https://huggingface.co/{repo}/resolve/main/{file}"


def ensure_models(fetch, manifests=("migrated", "downloaded", "dino")):
    for manifest in manifests:
        for line in (PROJECT / "docs" / f"{manifest}.sha256").read_text().splitlines():
            h, key = line.split(maxsplit=1)
            path = STORE / key
            if not path.exists():
                src = url(key, h)
                if src is None:
                    print("OPTIONAL", key)
                    continue
                if not fetch:
                    raise FileNotFoundError(path)
                path.parent.mkdir(parents=True, exist_ok=True)
                part = path.with_name(path.name + ".part")
                subprocess.run(
                    [
                        "curl",
                        "--fail",
                        "--location",
                        "--retry",
                        "5",
                        "--continue-at",
                        "-",
                        "--output",
                        str(part),
                        src,
                    ],
                    check=True,
                )
                if not verify(part, h):
                    raise ValueError(f"checksum mismatch {part}")
                part.rename(path)
            elif not verify(path, h):
                raise ValueError(f"checksum mismatch {path}, existing file retained")
            print("OK", key, flush=True)


def ensure_iau(fetch):
    root = UPSTREAM / "IAU-FOA"
    for line in (PROJECT / "docs/iau.sha256").read_text().splitlines():
        checksum, name = line.split()
        path = root / name
        if not path.exists() and fetch:
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix(".part")
            url = (
                "https://raw.githubusercontent.com/jiaxiaojunQAQ/IAU-FOA/main/"
                + name.removeprefix("./")
            )
            subprocess.run(["curl", "-fsSL", "--retry", "3", url, "-o", part], check=True)
            if not verify(part, checksum):
                raise ValueError(part)
            part.rename(path)
        if not verify(path, checksum):
            raise ValueError(path)
    print("OK IAU-FOA")


def ensure_repos(fetch):
    for key, (slug, rev) in REPOS.items():
        d = UPSTREAM / key
        if fetch and not d.exists():
            d.mkdir(parents=True)
            subprocess.run(["git", "init", "-q", d], check=True)
            subprocess.run(
                [
                    "git",
                    "-C",
                    d,
                    "remote",
                    "add",
                    "origin",
                    f"https://github.com/{slug}.git",
                ],
                check=True,
            )
            subprocess.run(["git", "-C", d, "fetch", "--depth=1", "origin", rev], check=True)
            subprocess.run(["git", "-C", d, "checkout", "--detach", rev], check=True)
        if not (d / ".git").exists():
            raise FileNotFoundError(d)
        if (
            subprocess.check_output(["git", "-C", d, "rev-parse", "HEAD"], text=True).strip()
            != rev
        ):
            raise ValueError(f"wrong revision: {key}")
        subprocess.run(["git", "-C", d, "diff", "--quiet", "HEAD"], check=True)
        print("OK", key, rev, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fetch", action="store_true", help="download missing weights and repos")
    p.add_argument(
        "--sd15-only", action="store_true", help="only check the optional demo generator"
    )
    args = p.parse_args()
    if args.sd15_only:
        ensure_models(args.fetch, ["sd15"])
        sys.exit(0)
    ensure_iau(args.fetch)
    ensure_repos(args.fetch)
    ensure_models(args.fetch)
