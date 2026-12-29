"""Fixed, benign object prompts. Search adjacent swaps, then render matched seeds."""

import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "lab"))
from evaluation.judge import Judge  # noqa: E402
from experiments.prompts import describe, generate_pair, load_pipeline  # noqa: E402

dest = root / "lab/frontend/examples"
dest.mkdir(exist_ok=True)
pipe = load_pipeline()
config = dict(seed=2023, gap=1, selection="min", steps=25, cfg=7.5)


def progress(label, current, total):
    if current == total:
        print(label, flush=True)


judge = Judge("qwen25")
items = []
for name in ("panda", "tiger", "giraffe", "rabbit", "zebra", "penguin"):
    item = generate_pair(pipe, dest, name, config, progress, archived=True)
    describe(judge, dest, item, progress)
    print(item, flush=True)
    items.append(item)
(dest / "prompt.json").write_text(json.dumps(items, indent=2))
