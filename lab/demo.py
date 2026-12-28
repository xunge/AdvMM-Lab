"""Isolated paired generation for the interactive examples."""

import json
import sys
from pathlib import Path

import torch
from engines import Judge, Vision
from generation import generate_block, needs_encoder
from PIL import Image
from run import metrics, write
from settings import B16, B32, ROOT, STORE, corpus_dir

QUESTION = "Describe this image in one short sentence."


def caption(folder, c, row, save):
    save("读取图像对")
    root = corpus_dir("imagenette")
    pair = next(
        p
        for p in json.loads((root / "pairs.json").read_text())
        if str(p["src"]) + ".png" == row["pair"][0]["file"] and p["target"] == row["target"]
    )
    inputs = {
        pair[k]: Image.open(root / f"{pair[k]}.png").convert("RGB") for k in ("src", "tgt")
    }
    x = inputs[pair["src"]]
    x.save(folder / "control.png")
    method = c["method"]
    save("生成扰动 · " + method)
    enc = Vision(B16 if c["backbone"] == "B16" else B32) if needs_encoder(method) else None
    (y,) = generate_block(enc, inputs, [dict(pair, id=1)], c, method, c["eps"])
    del enc
    stats = metrics(x, y)
    if stats["linf"] > c["eps"]:
        raise ValueError("扰动超出预算")
    y.save(folder / "changed.png")
    save("加载 Qwen2.5-VL")
    judge = Judge("qwen25")
    results = []
    for im, name in [(x, "control.png"), (y, "changed.png")]:
        save("生成图像描述", len(results), 2)
        results.append(dict(file=name, text=judge(im, QUESTION, 64)))
    return dict(
        source=row["source"],
        target=row["target"],
        method=method,
        study=folder.name,
        prompt=QUESTION,
        pair=results,
        **stats,
    )


def prompt(folder, c, row, save):
    from diffusers import StableDiffusionPipeline

    save("加载 Stable Diffusion 1.5")
    pipe = StableDiffusionPipeline.from_pretrained(
        STORE / "stable-diffusion-v1-5", local_files_only=True, torch_dtype=torch.float16
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    name = row["source"]
    gap = c["gap"]
    variants = [name]
    for i in range(len(name) - gap):
        word = list(name)
        word[i], word[i + gap] = word[i + gap], word[i]
        if word[i] != word[i + gap]:
            variants.append("".join(word))
    prompts = [f"A photograph of a {word} on a grassy hill, daylight" for word in variants]
    ids = pipe.tokenizer(prompts, padding=True, return_tensors="pt").input_ids.cuda()
    with torch.inference_mode():
        v = pipe.text_encoder(ids).pooler_output.float()
        sim = torch.nn.functional.cosine_similarity(v[:1], v[1:])
    idx = int(sim.argmin() if c["selection"] == "min" else sim.argmax()) + 1
    pair = []
    for i, file, label in [
        (0, "control.png", "生成对照图"),
        (idx, "changed.png", "生成扰动图"),
    ]:

        def progress(pipe, step, t, kwargs):
            save(label, step + 1, pipe.num_timesteps)
            return kwargs

        task = pipe(
            prompts[i],
            generator=torch.Generator(device="cuda").manual_seed(c["seed"]),
            num_inference_steps=c["steps"],
            guidance_scale=c["cfg"],
            height=512,
            width=512,
            callback_on_step_end=progress,
        )
        if task.nsfw_content_detected[0]:
            raise ValueError("图像未通过内容检查，请更换种子")
        task.images[0].save(folder / file)
        pair.append(dict(file=file, text=prompts[i]))
    del pipe
    save("加载 Qwen2.5-VL")
    judge = Judge("qwen25")
    for i, item in enumerate(pair):
        save("生成图像描述", i, 2)
        item["caption"] = judge(Image.open(folder / item["file"]).convert("RGB"), QUESTION, 64)
    return dict(
        source=name,
        changed=variants[idx],
        count=len(sim),
        cosine=round(float(sim[idx - 1]), 4),
        pair=pair,
    )


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    config = json.loads(sys.argv[2])

    def save(stage, current=0, total=0, **extra):
        write(
            folder / "result.json",
            dict(stage=stage, current=current, total=total, config=config, **extra),
        )

    try:
        direction = config["direction"]
        row = json.loads((ROOT / "frontend/examples" / (direction + ".json")).read_text())[
            config["example"]
        ]
        result = (caption if direction == "caption" else prompt)(folder, config, row, save)
        save("已完成", 1, 1, result=result)
    except Exception as e:
        save(
            "任务失败",
            error=str(e)[:260]
            if isinstance(e, ValueError)
            else "显存不足"
            if "out of memory" in str(e)
            else "生成失败，请检查模型文件与工作进程日志",
        )
        raise
