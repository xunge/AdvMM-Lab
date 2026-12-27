"""Queue the first published pair, using the authors' 224px preprocessing."""

import base64
import io
from pathlib import Path

import httpx
from PIL import Image
from torchvision import transforms as T

root = Path(__file__).resolve().parents[1]


def data(p):
    with Image.open(p) as image:
        crop = T.Compose(
            [
                T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
                T.CenterCrop(224),
            ]
        )(image.convert("RGB"))
    buf = io.BytesIO()
    crop.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


if __name__ == "__main__":
    images = root / "upstream/FOA-Attack/resources/images"
    r = httpx.post(
        "http://127.0.0.1:8765/api/jobs",
        json=dict(
            source="熊猫",
            target="狗",
            src=data(images / "bigscale/nips17/0.png"),
            tgt=data(images / "target_images/1/0.jpg"),
            methods=["M-Attack", "FOA-Attack", "AnyAttack"],
            eps=16,
            steps=300,
        ),
        trust_env=False,
    )
    r.raise_for_status()
    print(r.json())
