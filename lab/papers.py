"""Local study adapters. Keep the CLIP preprocessing stage separate from the VLM."""

import sys
from pathlib import Path

import torch
from engines import device, image, tensor
from official import revision
from PIL import Image
from run import sha, write
from settings import B32, UPSTREAM
from torchvision.transforms import RandomResizedCrop


def contrast(enc, src, tgt, cfg, eps):
    """MPCAttack image-only ablation. One CLIP branch, no captions, DINO or InternVL."""
    x = tensor(src)
    with torch.no_grad():
        a, b = enc(x)[0], enc(tensor(tgt))[0]
    delta = torch.randn_like(x) * (16 / 255**2)
    momentum = 0
    crop = RandomResizedCrop(224, scale=(0.5, 0.9))
    for _ in range(cfg["steps"]):
        delta.requires_grad_()
        feat = enc(crop(x + delta).clamp(0, 1))[0]
        logits = torch.stack([(feat * b).sum(-1) * 2, (feat * a).sum(-1)], dim=1) / 0.2
        grad = torch.autograd.grad(logits.log_softmax(1)[0, 0], delta)[0]
        momentum = 0.9 * momentum + grad
        delta = (delta.detach() + cfg["alpha"] / 255 * momentum.sign()).clamp(
            -eps / 255, eps / 255
        )
    return image((x + delta).clamp(0, 1))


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


def generate_iau(method, src, tgt, out, eps, steps, seed, alpha):
    import os
    import subprocess

    from settings import PROJECT, Q3_LIB, ROOT

    root = UPSTREAM / "IAU-FOA"
    subprocess.run(
        ["sha256sum", "--check", "--quiet", PROJECT / "docs/iau.sha256"], cwd=root, check=True
    )
    for d in [src, tgt]:
        (d / "pair").mkdir()
        for p in d.glob("*.png"):
            p.rename(d / "pair" / p.name)
    first = int(min((src / "pair").glob("*.png")).stem)
    # Apply upstream's per-sample seed formula even across 20-image blocks.
    offset = (seed + (first - 1) * pow(1000003, -1, 2**31 - 1)) % (2**31 - 1)
    subprocess.run(
        [
            sys.executable,
            ROOT / "iau.py",
            "--config",
            root / "config/iau_foa_100.yaml",
            f"data.clean_dir={src}",
            f"data.target_dir={tgt}",
            f"data.output={out}",
            f"attack.epsilon={eps}",
            f"attack.steps={steps}",
            f"attack.alpha={alpha}",
            f"seed={offset}",
            *(["model.surrogates=[B16,B32]"] if method == "IAU-FOA-2" else []),
        ],
        env={**os.environ, "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "PYTHONPATH": str(Q3_LIB)},
        check=True,
    )
    log = (out / "generate.log").read_text()
    if "skip copy" in log:
        if "CUDA out of memory" in log:
            raise RuntimeError("IAU-FOA 显存不足，已终止生成。请释放显存后重试。")
        raise RuntimeError("IAU-FOA 增广梯度未全部完成，请检查运行日志")
    for p in (out / "pair").glob("*.png"):
        p.rename(out / p.name)


def generate_full(method, src, tgt, out, eps, steps, seed, alpha, labels):
    import os
    import subprocess

    from settings import Q3_LIB, ROOT

    tmp = src.parent
    for folder in (src, tgt):
        (folder / "pair").mkdir()
        for p in folder.glob("*.png"):
            p.rename(folder / "pair" / p.name)
    config = tmp / "ensemble.json"
    output = tmp / "outputs"
    write(
        config,
        dict(
            method=method,
            src=str(src),
            tgt=str(tgt),
            output=str(output),
            eps=eps,
            steps=steps,
            seed=seed,
            alpha=alpha,
            labels=labels,
        ),
    )
    subprocess.run(
        [sys.executable, ROOT / "ensemble.py", config],
        env={
            **os.environ,
            "PYTHONPATH": str(Q3_LIB),
            "PYTHONHASHSEED": str(seed),
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        },
        check=True,
    )
    out.mkdir()
    for path in (src / "pair").glob("*.png"):
        (generated,) = output.rglob(path.name)
        generated.rename(out / path.name)
