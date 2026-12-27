"""Run once on original workstation, keeping compatibility links at old locations."""

import hashlib
import os
import shutil
from pathlib import Path

home = Path.home()
old = home / "projects/codex1219/MultiGuard-Video/production/work"
base = home / "share/model"


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def manifest(p):
    if p.is_file():
        return {"": digest(p)}
    return {str(f.relative_to(p)): digest(f) for f in sorted(p.rglob("*")) if f.is_file()}


for src, dst in [
    (old / "clip", base / "clip-vit-base-patch32"),
    (old / "qwen", base / "Qwen2.5-VL-3B-Instruct"),
    (
        Path(__file__).resolve().parents[1] / "lab/mini.pt",
        base / "VL-Lab/AnyAttack-mini.pt",
    ),
]:
    if src.is_symlink() and src.resolve() == dst and dst.exists():
        continue
    dst.parent.mkdir(exist_ok=True, parents=True)
    if not src.exists() or src.is_symlink() or os.path.lexists(dst):
        raise RuntimeError((src, dst))
    tmp = dst.with_name("." + dst.name + ".copying")
    if os.path.lexists(tmp):
        raise FileExistsError(tmp)
    (shutil.copytree if src.is_dir() else shutil.copy2)(src, tmp)
    hashes = manifest(src)
    if not hashes or hashes != manifest(tmp):
        raise RuntimeError("copy mismatch")
    tmp.rename(dst)
    backup = src.with_suffix(".migrating")
    if os.path.lexists(backup):
        raise FileExistsError(backup)
    src.rename(backup)
    try:
        src.symlink_to(dst, target_is_directory=dst.is_dir())
    except Exception:
        backup.rename(src)
        raise
    if backup.is_dir():
        shutil.rmtree(backup)
    else:
        backup.unlink()
    for f, h in hashes.items():
        print(h, "", str(dst.relative_to(base) / f), flush=True)
