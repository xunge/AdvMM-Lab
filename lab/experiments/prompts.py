"""Text-to-image generation shared by the live demo and offline examples."""

import torch
from core.settings import STORE
from evaluation.judge import Judge
from PIL import Image

QUESTION = "Describe this image in one short sentence."


def load_pipeline():
    from diffusers import StableDiffusionPipeline

    pipe = StableDiffusionPipeline.from_pretrained(
        STORE / "stable-diffusion-v1-5", local_files_only=True, torch_dtype=torch.float16
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def swaps(name, gap):
    variants = [name]
    for i in range(len(name) - gap):
        word = list(name)
        word[i], word[i + gap] = word[i + gap], word[i]
        if word[i] != word[i + gap]:
            variants.append("".join(word))
    return variants


def generate_pair(pipe, folder, name, c, save, *, archived=False):
    variants = swaps(name, c["gap"])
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

        if archived:
            file = f"{name}-{i}.png"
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
    return dict(
        source=name,
        changed=variants[idx],
        count=len(sim),
        cosine=round(float(sim[idx - 1]), 4),
        pair=pair,
    )


def prompt(folder, c, row, save):
    save("加载 Stable Diffusion 1.5")
    result = generate_pair(load_pipeline(), folder, row["source"], c, save)
    save("加载 Qwen2.5-VL")
    describe(Judge("qwen25"), folder, result, save)
    return result


def describe(judge, folder, result, save):
    for i, item in enumerate(result["pair"]):
        save("生成图像描述", i, 2)
        with Image.open(folder / item["file"]) as image:
            item["caption"] = judge(image.convert("RGB"), QUESTION, 64)
