"""Isolated paired generation for the interactive examples."""

import json
import sys
from pathlib import Path

from attacks.engines import Vision
from attacks.generation import generate_block, needs_encoder
from core.files import write
from core.settings import B16, B32, ROOT, corpus_dir
from evaluation.judge import Judge
from evaluation.metrics import metrics
from PIL import Image

from experiments.prompts import QUESTION, prompt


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
