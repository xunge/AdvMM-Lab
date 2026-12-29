import io
import sys
from pathlib import Path

import torch
from attacks.engines import image, tensor
from attacks.official import revision
from core.files import sha, write
from core.runtime import device
from core.settings import B32, UPSTREAM
from PIL import Image, ImageFilter


def prepare_defenses(folder, inputs, samples, cfg, save):
    chosen = [d for d in cfg["defenses"] if d in ("csr", "ttc")]
    if not chosen:
        return {}
    rev = revision("CSR")
    sys.path.insert(0, str(UPSTREAM / "CSR"))
    from csr.defense import CSRDefense, TTCDefense
    from transformers import CLIPModel

    clip = (
        CLIPModel.from_pretrained(str(B32), local_files_only=True).eval().requires_grad_(False)
    )
    items = [*inputs, *[s["file"] for s in samples]]
    cache = {}
    manifest = {}
    for kind in chosen:
        defense = {"csr": CSRDefense, "ttc": TTCDefense}[kind](clip, device=device)
        for i, key in enumerate(items):
            src = (
                inputs[key] if isinstance(key, int) else Image.open(folder / key).convert("RGB")
            )
            torch.manual_seed(cfg["seed"] + i)
            result = defense.process_images(tensor(src))
            out = image(result)
            path = folder / (kind + "-" + Path(str(key)).stem + ".png")
            out.save(path)
            cache[kind, key] = path
            manifest[path.name] = dict(
                sha256=sha(path),
                flag=bool(defense.last_detection_mask.item()),
                changed=src.tobytes() != out.tobytes(),
            )
            if (i + 1) % 10 == 0 or i + 1 == len(items):
                save("防御 " + kind.upper(), i + 1, len(items))
    write(folder / "defenses.json", dict(revision=rev, backbone="B32", files=manifest))
    return cache


def defend(im, name):
    if name == "jpeg":
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=75)
        return Image.open(buf).convert("RGB")
    if name == "median":
        return im.filter(ImageFilter.MedianFilter(3))
    if name == "resize":
        return im.resize((112, 112), Image.Resampling.LANCZOS).resize(
            (224, 224), Image.Resampling.BICUBIC
        )
    if name != "raw":
        raise ValueError(name)
    return im
