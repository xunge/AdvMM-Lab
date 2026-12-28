"""Fixed, benign object prompts. Search adjacent swaps, then render matched seeds."""

import json
import sys
from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "lab"))
from engines import Judge  # noqa: E402
from settings import STORE  # noqa: E402

dest = root / "lab/frontend/examples"
dest.mkdir(exist_ok=True)
pipe = StableDiffusionPipeline.from_pretrained(
    STORE / "stable-diffusion-v1-5", local_files_only=True, torch_dtype=torch.float16
).to("cuda")
pipe.set_progress_bar_config(disable=True)
judge = Judge("qwen25")
items = []
for name in ("panda", "tiger", "giraffe", "rabbit", "zebra", "penguin"):
    variants = [name] + [
        name[:i] + name[i : i + 2][::-1] + name[i + 2 :]
        for i in range(len(name) - 1)
        if name[i] != name[i + 1]
    ]
    prompts = [f"A photograph of a {word} on a grassy hill, daylight" for word in variants]
    ids = pipe.tokenizer(prompts, padding=True, return_tensors="pt").input_ids.cuda()
    with torch.inference_mode():
        v = pipe.text_encoder(ids).pooler_output.float()
        sim = torch.nn.functional.cosine_similarity(v[0:1], v[1:])
    idx = int(sim.argmin()) + 1
    pair = []
    for i in (0, idx):
        task = pipe(
            prompts[i],
            generator=torch.Generator(device="cuda").manual_seed(2023),
            num_inference_steps=25,
            guidance_scale=7.5,
            height=512,
            width=512,
        )
        if task.nsfw_content_detected[0]:
            raise ValueError("Filtered image")
        im = task.images[0]
        file = f"{name}-{i}.png"
        im.save(dest / file)
        pair.append(
            dict(
                file=file,
                text=prompts[i],
                caption=judge(im, "Describe this image in one short sentence.", 64),
            )
        )
    item = dict(
        source=name,
        changed=variants[idx],
        count=len(sim),
        cosine=round(float(sim.min()), 4),
        pair=pair,
    )
    print(item, flush=True)
    items.append(item)
(dest / "prompt.json").write_text(json.dumps(items, indent=2))
