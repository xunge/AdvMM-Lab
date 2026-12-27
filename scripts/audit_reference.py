"""Check the released FOA image corpus against source PNGs without calling a remote judge."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

root = Path(__file__).resolve().parents[1]
repo = root / "upstream/FOA-Attack"
clean = repo / "resources/images/bigscale/nips17"
published = repo / "foa_attack_output"
values = []
for file in sorted(published.glob("*.png")):
    with Image.open(clean / file.name) as a, Image.open(file) as b:
        if a.size != b.size or b.size != (224, 224):
            raise ValueError(file.name)
        delta = np.array(a.convert("RGB"), dtype=float) - np.array(
            b.convert("RGB"), dtype=float
        )
    values.append((np.abs(delta).max(), np.mean(delta**2)))
metrics = np.array(values)
out = {
    "source": "FOA-Attack/foa_attack_output",
    "count": len(values),
    "within_budget": int((metrics[:, 0] <= 16).sum()),
    "max_linf": metrics[:, 0].max(),
    "mean_psnr_db": float(np.mean(10 * np.log10(255**2 / metrics[:, 1]))),
    "type": "author files only, no local generation or ASR",
}
print(out)
(root / "docs/verification/reference.json").write_text(json.dumps(out, indent=2))
