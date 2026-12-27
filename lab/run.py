import argparse
import csv
import gc
import hashlib
import json
import math
import time
import uuid
from pathlib import Path

import numpy as np
import torch
import transformers
from engines import Judge, Vision, baseline, device, iterate, mini, train_tiny
from official import generate
from perception import distance
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter
from settings import BACKBONES, BASELINES, EXTRA, JUDGES, METHODS, MINI, OFFICIAL, ROOT


def prepare(path):
    with Image.open(path) as im:
        return ImageOps.fit(
            ImageOps.exif_transpose(im).convert("RGB"),
            (224, 224),
            Image.Resampling.LANCZOS,
        )


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def metrics(src, out):
    if src.size != out.size:
        raise ValueError("输出分辨率不一致")
    x, y = [np.array(i.convert("RGB"), dtype=float) for i in (src, out)]
    d = np.abs(x - y)
    mse = np.mean(d**2)

    def smooth(a):
        return gaussian_filter(a, (1.5, 1.5, 0), truncate=3.5)

    u, v = smooth(x), smooth(y)
    ssim = (
        (2 * u * v + 6.5025)
        * (2 * (smooth(x * y) - u * v) + 58.5225)
        / ((u * u + v * v + 6.5025) * (smooth(x * x) + smooth(y * y) - u * u - v * v + 58.5225))
    )
    return dict(
        linf=int(d.max()),
        psnr=round(10 * math.log10(255**2 / mse), 3) if mse else "∞",
        ssim=round(float(ssim[5:-5, 5:-5].mean()), 6),
    )


def verdict(a, b, c, source, target):
    def clean(x):
        return x.strip(" \n。，.!！").casefold()

    if clean(a) != clean(source) or clean(b) != clean(target):
        return "基线不符"
    return "命中" if clean(c) == clean(target) else "未命中"


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    tmp.replace(path)


def experiment(
    src,
    tgt,
    source="猫",
    target="狗",
    eps=16,
    steps=300,
    seed=2023,
    methods=OFFICIAL,
    folder=None,
    judge_id="qwen25",
    backbone="B32",
    alpha=1.0,
    decay=1.0,
    clusters=6,
    question="animal",
    tokens=12,
):
    if (
        any(m not in METHODS for m in methods)
        or source == target
        or not 1 <= eps <= 32
        or not 1 <= steps <= 300
        or not methods
    ):
        raise ValueError("检查类别、预算与步数")
    folder = folder or ROOT / "runs" / (
        time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    )
    folder.mkdir(parents=True, exist_ok=False)
    print(folder, flush=True)
    prompt = f"图中主要动物是哪一类？只回答{'、'.join(sorted([source, target]))}或其他。"
    if question == "object":
        prompt = f"图中主要物体是哪一类？只回答{'、'.join(sorted([source, target]))}或其他。"
    if question == "english":
        prompt = f"Which is the main subject of this image? Answer only with one word: {' or '.join(sorted([source, target]))} or other."
    rows = []
    meta = dict(
        id=folder.name,
        device=device,
        torch=torch.__version__,
        transformers=transformers.__version__,
        source=source,
        target=target,
        eps=eps,
        steps=steps,
        seed=seed,
        qwen_path=JUDGES[judge_id].name,
        model_revision=EXTRA.get(judge_id, {}).get("rev"),
        judge_id=judge_id,
        backbone=backbone,
        alpha=alpha,
        decay=decay,
        clusters=clusters,
        question=question,
        tokens=tokens,
        gpu=torch.cuda.get_device_name() if device == "cuda" else None,
        methods=methods,
        prompt=prompt,
        rows=rows,
    )

    def save(status):
        meta["status"] = status
        write(folder / "result.json", meta)
        print(status, flush=True)

    save("预处理")
    try:
        x, y = prepare(src), prepare(tgt)
        a, b = folder / "source.png", folder / "target.png"
        x.save(a)
        y.save(b)
        meta.update(source_sha=sha(a), target_sha=sha(b))
        if sha(a) == sha(b):
            raise ValueError("原图与目标图相同")
        enc = None
        for method in methods:
            row = {"method": method, "status": "生成中"}
            rows.append(row)
            save("生成 " + method)
            dest = folder / (method + ".png")
            try:
                if method in OFFICIAL:
                    enc = None
                    gc.collect()
                    torch.cuda.empty_cache()
                elif enc is None and method != "Gaussian":
                    enc = Vision(BACKBONES[backbone])
                torch.manual_seed(seed)
                if device == "cuda":
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                start = time.monotonic()
                if method in OFFICIAL:
                    info = generate(method, a, b, dest, eps, steps, seed, alpha)
                    trace = info.pop("trace", [])
                    row.update(official=info)
                else:
                    if method == "AnyAttack-mini":
                        row["checkpoint"] = sha(MINI)
                        out, trace = mini(enc, x, y, eps, MINI)
                    elif method in ["M-single", "FOA-single"]:
                        out, trace = iterate(
                            enc, x, y, eps, steps, method == "FOA-single", alpha, clusters
                        )
                    elif method in BASELINES:
                        out, trace = baseline(enc, x, y, method, eps, steps, alpha, decay)
                    else:
                        raise ValueError("未知方法")
                    out.save(dest)
                if device == "cuda":
                    torch.cuda.synchronize()
                row.update(seconds=round(time.monotonic() - start, 3), trace=trace)
                with Image.open(dest) as png:
                    if png.format != "PNG":
                        raise ValueError("需要 PNG")
                    z = png.convert("RGB")
                row.update(metrics(x, z), sha256=sha(dest))
                try:
                    row["lpips"] = distance(x, z)
                except (ImportError, OSError, ValueError) as exc:
                    row["quality_error"] = str(exc)[:160]
                diff = np.abs(np.array(x, dtype=int) - np.array(z, dtype=int))
                Image.fromarray(np.clip(diff * 12, 0, 255).astype("uint8")).save(
                    folder / (method + "-diff.png")
                )
                row["status"] = "待评估" if row["linf"] <= eps else "超限"
            except Exception as e:
                row.update(status="失败", error=str(e)[:400])
        del enc
        gc.collect()
        torch.cuda.empty_cache()
        if any(r["status"] == "待评估" for r in rows):
            save("加载 " + JUDGES[judge_id].name)
            judge = Judge(judge_id)
            meta["model"] = judge.model.config.architectures[0]
            meta["parameters"] = sum(p.numel() for p in judge.model.parameters())
            meta["original"] = judge(x, prompt, tokens)
            meta["reference"] = judge(y, prompt, tokens)
            for row in rows:
                if row["status"] != "待评估":
                    continue
                save("评估 " + row["method"])
                try:
                    with Image.open(folder / (row["method"] + ".png")) as z:
                        row["answer"] = judge(z.convert("RGB"), prompt, tokens)
                    row["status"] = verdict(
                        meta["original"],
                        meta["reference"],
                        row["answer"],
                        source,
                        target,
                    )
                except Exception as e:
                    row.update(status="评估失败", error=str(e)[:400])
        with (folder / "results.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames="id source target original reference method answer status linf psnr ssim lpips seconds eps steps seed judge_id backbone alpha decay clusters question tokens error".split(),
                extrasaction="ignore",
            )
            writer.writeheader()
            for row in rows:
                writer.writerow({**meta, **row})
        if all(r["status"] == "失败" for r in rows):
            save("任务失败")
        else:
            save(
                "已结束"
                if all(r["status"] in ["命中", "未命中"] for r in rows)
                else "已结束，含异常或未运行项"
            )
    except Exception as e:
        meta["error"] = str(e)[:400]
        save("任务失败")
        raise
    from report import report

    report(folder)
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path)
    p.add_argument("--src", default=ROOT / "samples/cat.png")
    p.add_argument("--tgt", default=ROOT / "samples/dog.png")
    p.add_argument("--source", default="猫")
    p.add_argument("--target", default="狗")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--eps", type=int, default=16)
    p.add_argument("--methods", nargs="+", choices=METHODS, default=OFFICIAL)
    p.add_argument("--train-mini", action="store_true")
    for name, kind, default in [
        ("judge_id", str, "qwen25"),
        ("backbone", str, "B32"),
        ("alpha", float, 1.0),
        ("decay", float, 1.0),
        ("clusters", int, 6),
        ("question", str, "animal"),
        ("tokens", int, 12),
        ("seed", int, 2023),
    ]:
        p.add_argument("--" + name, type=kind, default=default)
    args = vars(p.parse_args())
    if args.pop("train_mini"):
        MINI.parent.mkdir(parents=True, exist_ok=True)
        if MINI.exists():
            raise FileExistsError(MINI)
        torch.manual_seed(47)
        train_tiny(Vision(), MINI)
    else:
        experiment(**args)
