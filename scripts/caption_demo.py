"""Replay selected archived attacks as open-ended captioning tasks."""

import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "lab"))
from evaluation.judge import Judge  # noqa: E402
from experiments.prompts import QUESTION  # noqa: E402
from PIL import Image  # noqa: E402

dest = root / "lab/frontend/examples"
dest.mkdir(exist_ok=True)

judge = Judge("qwen25")
manifest = dest / "caption.json"
items = json.loads(manifest.read_text())
for item in items:
    for entry in item["pair"]:
        with Image.open(dest / entry["file"]) as image:
            entry["text"] = judge(image.convert("RGB"), QUESTION, 64)
    item["prompt"] = QUESTION
    print(item, flush=True)
manifest.write_text(json.dumps(items, indent=2))
