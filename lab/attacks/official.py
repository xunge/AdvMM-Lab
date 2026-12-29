"""Run each upstream generation entry in a separate interpreter. No network evaluators."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from core.settings import ANY, B16, B32, LAION, OFFICIAL, OPENAI, REPOS, ROOT, UPSTREAM


def revision(name):
    root = UPSTREAM / name

    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()

    if (
        not (root / ".git").exists()
        or git("rev-parse", "HEAD") != REPOS[name][1]
        or git("status", "--porcelain", "--untracked-files=no")
    ):
        raise RuntimeError(f"{name} 缺少指定版本或有本地改动")
    return REPOS[name][1]


def generate(method, src, tgt, out, eps, steps, seed=2023, alpha=1.0):
    evidence = {"revision": revision(method)}
    if method == "FOA-Attack":
        evidence["kmeans_revision"] = revision("kmeans_pytorch")
    cmd = [
        sys.executable,
        "-m",
        "attacks.official",
        method,
        str(src.resolve()),
        str(tgt.resolve()),
        str(out.resolve()),
        str(eps),
        str(steps),
        str(seed),
        str(alpha),
    ]
    log = out.with_suffix(".log")
    with log.open("w") as f:
        proc = subprocess.run(
            cmd,
            cwd=ROOT,
            stdout=f,
            stderr=subprocess.STDOUT,
            timeout=3600,
            env={**os.environ, "PYTHONHASHSEED": str(seed), "PYTHONPATH": ""},
        )
    if proc.returncode:
        raise RuntimeError(
            log.read_text(errors="replace").strip().splitlines()[-1][:380]
            if log.stat().st_size
            else f"exit {proc.returncode}"
        )
    return {**evidence, **json.loads(out.with_suffix(".meta.json").read_text())}


def execute(method, src, tgt, out, eps, steps, seed=2023, alpha=1.0):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("官方配置需要 CUDA")
    import runpy

    root = UPSTREAM / method
    sys.path.insert(0, str(root))
    torch.cuda.reset_peak_memory_stats()
    evidence = {"gpu": torch.cuda.get_device_name(), "eps": eps, "seed": seed}
    torch.manual_seed(seed)
    if src.is_dir():
        names = sorted(f.name for f in src.glob("*.png"))
        if not names or names != sorted(f.name for f in tgt.glob("*.png")):
            raise ValueError("unpaired input directory")
        out.mkdir()
    if method == "AnyAttack" and src.is_dir():
        import torchvision

        demo = runpy.run_path(str(root / "demo.py"))
        clip = demo["CLIPEncoder"](str(OPENAI)).cuda()
        decoder = demo["Decoder"](embed_dim=512).cuda().eval()
        decoder.load_state_dict(
            torch.load(ANY, map_location="cpu", weights_only=True)["decoder_state_dict"]
        )
        with torch.inference_mode():
            for name in names:
                x = demo["load_image"](src / name).cuda()
                y = demo["load_image"](tgt / name).cuda()
                noise = decoder(clip.encode_img(y)).clamp(-eps / 255, eps / 255)
                torchvision.utils.save_image((x + noise).clamp(0, 1)[0], out / name)
        evidence.update(decoder=ANY.name, encoder=OPENAI.name)
    elif method == "AnyAttack":
        # The author's CLI accepts a local OpenAI .pt as model_name.
        sys.argv = [
            "demo.py",
            "--model_name",
            str(OPENAI),
            "--decoder_path",
            str(ANY),
            "--eps",
            str(eps / 255),
            "--clean_image_path",
            str(src),
            "--target_image_path",
            str(tgt),
            "--output_path",
            str(out),
        ]
        runpy.run_path(str(root / "demo.py"), run_name="__main__")
        evidence.update(decoder=ANY.name, encoder=OPENAI.name)
    else:
        from types import ModuleType

        from omegaconf import OmegaConf
        from transformers import CLIPModel, CLIPProcessor

        sys.path.insert(0, str(UPSTREAM / "kmeans_pytorch"))
        # Redirect only upstream model identifiers to verified local weights.
        paths = {
            "openai/clip-vit-base-patch16": B16,
            "openai/clip-vit-base-patch32": B32,
            "laion/CLIP-ViT-G-14-laion2B-s12B-b42K": LAION,
        }

        def local(cls):
            original = cls.from_pretrained

            def get(key, *args, **kwargs):
                return original(str(paths[key]), *args, local_files_only=True, **kwargs)

            cls.from_pretrained = staticmethod(get)

        local(CLIPModel)
        local(CLIPProcessor)
        # Avoid remote telemetry. The lightning import is unused by both generation files.
        wb = ModuleType("wandb")
        wb.init = wb.define_metric = wb.finish = lambda *a, **kw: None
        trace = []

        def record(metrics):
            if "epoch" in metrics:
                trace.append(metrics)
                if len(trace) % 10 == 0:
                    print("steps", len(trace), flush=True)

        wb.log = record
        sys.modules["wandb"] = wb
        pl = ModuleType("pytorch_lightning")
        pl.seed_everything = torch.manual_seed
        sys.modules["pytorch_lightning"] = pl
        # MainConfig is only an annotation. Python 3.12 rejects upstream mutable dataclass defaults.
        schema = ModuleType("config_schema")
        schema.MainConfig = type(OmegaConf.create({}))
        sys.modules["config_schema"] = schema
        script = (
            "generate_adversarial_samples"
            + ("_foa_attack" if method == "FOA-Attack" else "")
            + ".py"
        )
        entry = runpy.run_path(str(root / script))["main"].__wrapped__
        cfg = OmegaConf.load(root / "config/ensemble_3models.yaml")
        cfg.optim.epsilon = eps
        cfg.optim.steps = steps
        cfg.optim.alpha = alpha
        entry.__globals__["set_environment"].__defaults__ = (seed,)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for label, path in [("src", src), ("tgt", tgt)]:
                d = tmp / label / "pair"
                d.mkdir(parents=True)
                if src.is_dir():
                    for name in names:
                        shutil.copyfile(path / name, d / name)
                else:
                    shutil.copyfile(path, d / "sample.png")
            cfg.data.cle_data_path = str(tmp / "src")
            cfg.data.tgt_data_path = str(tmp / "tgt")
            cfg.data.output = str(tmp / "outputs")
            cfg.data.num_samples = len(names) if src.is_dir() else 1
            entry(cfg)
            for name in names if src.is_dir() else ["sample.png"]:
                (result,) = (tmp / "outputs").rglob(name)
                shutil.copyfile(result, out / name if src.is_dir() else out)
        evidence.update(
            model=OmegaConf.to_container(cfg.model),
            optim=OmegaConf.to_container(cfg.optim),
            attack=cfg.attack,
            trace=trace,
        )
    torch.cuda.synchronize()
    evidence["peak_MiB"] = round(torch.cuda.max_memory_allocated() / 2**20)
    out.with_suffix(".meta.json").write_text(json.dumps(evidence, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("method", choices=OFFICIAL)
    for arg in ["src", "tgt", "out"]:
        p.add_argument(arg, type=Path)
    for arg in ["eps", "steps", "seed"]:
        p.add_argument(arg, type=int)
    p.add_argument("alpha", type=float)
    execute(**vars(p.parse_args()))
