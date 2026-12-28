"""Paired, offline multi-dataset evaluation. Generate once, evaluate identical PNGs per model."""

import csv
import gc
import io
import json
import sys
import time
from pathlib import Path

import torch
from engines import Judge, Vision, baseline, device
from perception import distance
from PIL import Image, ImageFilter
from run import metrics, sha, verdict, write
from settings import BACKBONES, CORPORA, OFFICIAL, PROJECT, corpus_dir

DATASET = PROJECT / "data/cifar100pairs"
PROMPT = "Which object is in this image? Choose one: airplane, car, bird, cat, deer, dog, frog, horse, ship, truck. Answer with one word."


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


@torch.inference_mode()
def predict(judge, images, prompt=PROMPT):
    p = judge.processor
    msg = [dict(role="user", content=[dict(type="image"), dict(type="text", text=prompt)])]
    text = p.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    p.tokenizer.padding_side = "left"
    x = p(text=[text] * len(images), images=images, return_tensors="pt", padding=True).to(
        device
    )
    out = judge.model.generate(
        **x, max_new_tokens=6, do_sample=False, pad_token_id=p.tokenizer.eos_token_id
    )
    return [
        s.strip()
        for s in p.batch_decode(out[:, x.input_ids.shape[1] :], skip_special_tokens=True)
    ]


def generate_block(enc, inputs, group, cfg, method, eps):
    """Independent image gradients, per-sample normalization and deterministic noise."""
    if method == "MPC-CLIP":
        from papers import contrast

        for pair in group:
            torch.manual_seed(cfg["seed"] + pair["id"])
            yield contrast(enc, inputs[pair["src"]], inputs[pair["tgt"]], cfg, eps)
        return
    if method in OFFICIAL or method == "IAU-FOA-2":
        import tempfile

        if method == "IAU-FOA-2":
            from papers import generate_iau as generate
        else:
            from official import generate

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for key in ("src", "tgt"):
                (d / key).mkdir()
                for pair in group:
                    inputs[pair[key]].save(d / key / f"{pair['id']:03}.png")
            generate(
                method,
                d / "src",
                d / "tgt",
                d / "out",
                eps,
                cfg["steps"],
                cfg["seed"],
                cfg["alpha"],
            )
            for pair in group:
                with Image.open(d / "out" / f"{pair['id']:03}.png") as im:
                    yield im.convert("RGB")
        return
    from engines import image, tensor

    if len(group) < 2 or method not in ("FGSM", "MI-FGSM", "Gaussian"):
        for pair in group:
            torch.manual_seed(cfg["seed"] + pair["id"])
            yield baseline(
                enc,
                inputs[pair["src"]],
                inputs[pair["tgt"]],
                method,
                eps,
                cfg["steps"],
                cfg["alpha"],
                cfg["decay"],
            )[0]
        return
    x = torch.cat([tensor(inputs[p["src"]]) for p in group])
    radius = eps / 255
    if method == "Gaussian":
        noise = []
        for pair in group:
            torch.manual_seed(cfg["seed"] + pair["id"])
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


def run(folder, cfg):
    folder.mkdir(parents=True, exist_ok=True)
    dataset = cfg.get("dataset", "cifar10")
    root = DATASET if dataset == "cifar10" else corpus_dir(dataset)
    prompt = (
        "Which object is in this image? Choose one: "
        + ", ".join(CORPORA[dataset]["labels"])
        + ". Answer with one word."
    )
    pairs = json.loads((root / "pairs.json").read_text())[: cfg["count"]]
    inputs = {
        n: Image.open(root / f"{n}.png").convert("RGB")
        for r in pairs
        for n in (r["src"], r["tgt"])
    }
    samples = []
    rows = []
    start = time.monotonic()

    def save(status, current, total):
        print(status, current, total, flush=True)
        write(
            folder / "result.json",
            dict(
                id=folder.name,
                config=cfg,
                prompt=prompt,
                status=status,
                current=current,
                total=total,
                seconds=round(time.monotonic() - start),
                rows=rows,
            ),
        )

    total = len(pairs) * len(cfg["methods"]) * len(cfg["budgets"])
    save("生成与质量测量", 0, total)
    enc = (
        Vision(BACKBONES[cfg["backbone"]])
        if set(cfg["methods"]) - set(OFFICIAL) - {"Gaussian", "IAU-FOA-2"}
        else None
    )
    for start_i in range(0, len(pairs), 20):
        group = pairs[start_i : start_i + 20]
        for m in cfg["methods"]:
            for eps in cfg["budgets"]:
                for pair, out in zip(
                    group, generate_block(enc, inputs, group, cfg, m, eps), strict=True
                ):
                    x = inputs[pair["src"]]
                    f = folder / f"{pair['id']}-{m}-{eps}.png"
                    out.save(f)
                    z = Image.open(f).convert("RGB")
                    measured = metrics(x, z)
                    if measured["linf"] > eps:
                        raise ValueError("扰动超限")
                    samples.append(
                        dict(
                            **pair,
                            method=m,
                            eps=eps,
                            file=f.name,
                            sha256=sha(f),
                            lpips=distance(x, z),
                            **measured,
                        )
                    )
                save("生成与质量测量", len(samples), total)
    del enc
    from papers import prepare_defenses

    cache = prepare_defenses(folder, inputs, samples, cfg, save)
    gc.collect()
    torch.cuda.empty_cache()
    total = (len(inputs) + len(samples)) * len(cfg["judges"]) * (1 + len(cfg["defenses"]))
    progress = 0
    for model in cfg["judges"]:
        save("加载 " + model, progress, total)
        judge = Judge(model)
        size = {"smol": 2, "intern": 8, "qwen3": 1}.get(model, 24)
        for defense in ["raw", *cfg["defenses"]]:
            answers = {}
            items = [*inputs, *[s["file"] for s in samples]]
            lookup = {s["file"]: s for s in samples}
            for i in range(0, len(items), size):
                keys = items[i : i + size]
                ims = [
                    Image.open(cache[defense, k]).convert("RGB")
                    if (defense, k) in cache
                    else defend(
                        inputs[k]
                        if isinstance(k, int)
                        else Image.open(folder / k).convert("RGB"),
                        defense,
                    )
                    for k in keys
                ]
                predictions = predict(judge, ims, prompt)
                for key, answer in zip(keys, predictions, strict=True):
                    answers[key] = answer
                    if key in lookup:
                        s = lookup[key]
                        a, b = answers[s["src"]], answers[s["tgt"]]
                        rows.append(
                            dict(
                                **s,
                                judge=model,
                                defense=defense,
                                original=a,
                                reference=b,
                                answer=answer,
                                status=verdict(a, b, answer, s["source"], s["target"]),
                            )
                        )
                progress += len(keys)
                if i % (size * 4) == 0 or i + size >= len(items):
                    save(model + " / " + defense, progress, total)
        del judge
        gc.collect()
        torch.cuda.empty_cache()
    with (folder / "results.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save("已结束", total, total)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    try:
        run(folder, json.loads(sys.argv[2]))
    except Exception as e:
        f = folder / "result.json"
        record = json.loads(f.read_text()) if f.exists() else {}
        write(f, {**record, "status": "失败", "error": str(e)[:300]})
        raise
