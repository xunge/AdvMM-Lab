"""One image-generation contract for a single pair or a block of pairs."""

import gc
import hashlib
import tempfile
from pathlib import Path

import torch
from core.settings import MINI
from PIL import Image

from attacks.catalog import CATALOG
from attacks.engines import baseline, image, iterate, mini, tensor
from attacks.official import generate


def needs_encoder(method):
    spec = CATALOG[method]
    return spec["clip"] or spec["engine"] == "mini"


def sample_seed(cfg, pair):
    # Legacy studies used seed + id. New submissions start from the single-image seed.
    return cfg["seed"] + pair["id"] - cfg.get("seed_origin", 1)


def generate_block(enc, inputs, group, cfg, method, eps, *, evidence=None, dest=None):
    """Yield RGB PIL images in pair order. Optional metadata is for single-run audit."""
    kind = CATALOG[method]["engine"]
    if not group or (dest is not None and len(group) != 1):
        raise ValueError("检查生成任务的配对数")
    meta = {} if evidence is None else evidence
    if kind == "mini" and cfg.get("backbone", "B32") != "B32":
        raise ValueError("mini 仅支持 B32")
    if kind in ("official", "iau", "ensemble"):
        # Child processes cannot reuse the parent's cached CUDA allocations.
        if torch.cuda.is_initialized():
            gc.collect()
            torch.cuda.empty_cache()
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            if kind == "official" and len(group) == 1:
                pair = group[0]
                for key in ("src", "tgt"):
                    inputs[pair[key]].save(d / (key + ".png"))
                path = dest or d / "sample.png"
                info = generate(
                    method,
                    d / "src.png",
                    d / "tgt.png",
                    path,
                    eps,
                    cfg["steps"],
                    cfg["seed"],
                    cfg["alpha"],
                )
                meta.update(trace=info.pop("trace", []), official=info)
                with Image.open(path) as im:
                    yield im.convert("RGB")
                return
            extra = []
            runner = generate
            if kind == "iau":
                from attacks.papers import generate_iau

                runner = generate_iau
            if kind == "ensemble":
                from attacks.papers import generate_full

                runner = generate_full
                extra = [group]
            for key in ("src", "tgt"):
                (d / key).mkdir()
                for pair in group:
                    inputs[pair[key]].save(d / key / f"{pair['id']:03}.png")
            runner(
                method,
                d / "src",
                d / "tgt",
                d / "out",
                eps,
                cfg["steps"],
                cfg["seed"],
                cfg["alpha"],
                *extra,
            )
            for pair in group:
                with Image.open(d / "out" / f"{pair['id']:03}.png") as im:
                    yield im.convert("RGB")
        return
    if len(group) < 2 or method not in ("FGSM", "MI-FGSM", "Gaussian"):
        for pair in group:
            torch.manual_seed(sample_seed(cfg, pair))
            x, y = inputs[pair["src"]], inputs[pair["tgt"]]
            if kind == "contrast":
                from attacks.papers import contrast

                out, trace = contrast(enc, x, y, cfg, eps), []
            elif kind == "iterate":
                out, trace = iterate(
                    enc,
                    x,
                    y,
                    eps,
                    cfg["steps"],
                    method == "FOA-single",
                    cfg["alpha"],
                    cfg.get("clusters", 6),
                )
            elif kind == "mini":
                if evidence is not None:
                    meta["checkpoint"] = hashlib.sha256(MINI.read_bytes()).hexdigest()
                out, trace = mini(enc, x, y, eps, MINI)
            elif kind == "baseline":
                out, trace = baseline(
                    enc, x, y, method, eps, cfg["steps"], cfg["alpha"], cfg["decay"]
                )
            else:
                raise ValueError(kind)
            meta["trace"] = trace
            yield out
        return
    x = torch.cat([tensor(inputs[p["src"]]) for p in group])
    radius = eps / 255
    if method == "Gaussian":
        noise = []
        for pair in group:
            torch.manual_seed(sample_seed(cfg, pair))
            noise.append(torch.randn_like(x[:1]))
        z = (x + (torch.cat(noise) * radius / 2).clamp(-radius, radius)).clamp(0, 1)
    else:
        goal = enc(torch.cat([tensor(inputs[p["tgt"]]) for p in group]))[0]
        z = x.clone()
        momentum = 0
        for _ in range(1 if method == "FGSM" else cfg["steps"]):
            z.requires_grad_()
            grad = torch.autograd.grad(-(enc(z)[0] * goal).sum(), z)[0]
            if method == "MI-FGSM":
                momentum = cfg["decay"] * momentum + grad / grad.abs().mean(
                    (1, 2, 3), keepdim=True
                ).clamp_min(1e-12)
                grad = momentum
            step = radius if method == "FGSM" else cfg["alpha"] / 255
            z = (x + (z.detach() - step * grad.sign() - x).clamp(-radius, radius)).clamp(0, 1)
    for output in z.split(1):
        yield image(output)
