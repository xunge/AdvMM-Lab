"""Local study adapters. Keep the CLIP preprocessing stage separate from the VLM."""

import sys

import torch
from core.files import write
from core.settings import UPSTREAM
from torchvision.transforms import RandomResizedCrop

from attacks.engines import image, tensor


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


def group_inputs(src, tgt):
    for folder in (src, tgt):
        (folder / "pair").mkdir()
        for p in folder.glob("*.png"):
            p.rename(folder / "pair" / p.name)


def generate_iau(method, src, tgt, out, eps, steps, seed, alpha):
    import os
    import subprocess

    from core.settings import PROJECT, Q3_LIB, ROOT

    root = UPSTREAM / "IAU-FOA"
    subprocess.run(
        ["sha256sum", "--check", "--quiet", PROJECT / "docs/iau.sha256"], cwd=root, check=True
    )
    group_inputs(src, tgt)
    first = int(min((src / "pair").glob("*.png")).stem)
    # Apply upstream's per-sample seed formula even across 20-image blocks.
    offset = (seed + (first - 1) * pow(1000003, -1, 2**31 - 1)) % (2**31 - 1)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "attacks.iau",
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
        cwd=ROOT,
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

    from core.settings import Q3_LIB, ROOT

    tmp = src.parent
    group_inputs(src, tgt)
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
        [sys.executable, "-m", "attacks.ensemble", config],
        cwd=ROOT,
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
