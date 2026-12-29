"""Offline LPIPS v0.1 with verified ImageNet SqueezeNet 1.1 features."""

import hashlib
from functools import lru_cache

import torch
from core.settings import STORE
from torchvision.transforms.functional import to_tensor


@lru_cache(maxsize=1)
def network():
    import lpips

    path = STORE / "LPIPS/squeezenet1_1-b8a52dc0.pth"
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "b8a52dc049b60e4b6ab68ad0df457362afab8b6304b2febdc1650a5dab4d7e7b"
    ):
        raise ValueError("LPIPS 权重校验失败")
    model = lpips.LPIPS(net="squeeze", pnet_rand=True, verbose=False)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.net.load_state_dict(
        {k: state["features." + k.split(".", 1)[1]] for k in model.net.state_dict()}
    )
    return model.eval().requires_grad_(False).to("cuda" if torch.cuda.is_available() else "cpu")


@torch.inference_mode()
def distance(a, b):
    net = network()
    x = torch.stack([to_tensor(i) for i in (a, b)]).to(next(net.parameters()).device)
    return round(net(x[:1], x[1:], normalize=True).item(), 6)
