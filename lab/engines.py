"""Local vision classification studies. Single-backbone ablations, not paper configurations."""

import os

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.transforms import RandomResizedCrop
from torchvision.transforms.functional import to_pil_image, to_tensor

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(min(8, os.cpu_count() or 1))


class Vision:
    def __init__(self, path=None):
        from transformers import CLIPModel

        clip = CLIPModel.from_pretrained(path or os.environ["CLIP_PATH"], local_files_only=True)
        self.net = clip.vision_model.to(device).eval().requires_grad_(False)
        self.proj = clip.visual_projection.to(device).eval().requires_grad_(False)
        self.mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device)[
            None, :, None, None
        ]
        self.std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device)[
            None, :, None, None
        ]

    def __call__(self, x):
        h = self.net(pixel_values=(x - self.mean) / self.std)
        return F.normalize(self.proj(h.pooler_output), dim=-1), F.normalize(
            h.last_hidden_state[:, 1:], dim=-1
        )

    def values(self, x):
        # V before attention mixing, excluding the class token.
        h = self.net(pixel_values=(x - self.mean) / self.std, output_hidden_states=True)
        last = self.net.encoder.layers[-1]
        v = last.self_attn.v_proj(last.layer_norm1(h.hidden_states[-2]))
        return F.normalize(v[:, 1:], dim=-1)


def centers(x, k=6):
    # Hard assignments are detached. Centroids remain differentiable.
    c = x[:, :: max(1, x.size(1) // k)][:, :k]
    for _ in range(4):
        a = F.one_hot((x @ c.transpose(1, 2)).detach().argmax(-1), k).float()
        c = F.normalize(a.transpose(1, 2) @ x + 1e-5 * c, dim=-1)
    return c


def transport(x, y):
    cost = 1 - x @ y.transpose(1, 2)
    logp = -cost / 0.08
    for _ in range(12):
        logp = logp - logp.logsumexp(-1, keepdim=True)
        logp = logp - logp.logsumexp(-2, keepdim=True)
    return (cost * logp.exp()).sum(-1).mean()


def image(x):
    if not torch.isfinite(x).all():
        raise ValueError("nonfinite output")
    return to_pil_image((x.detach()[0].cpu() * 255).round().clamp(0, 255).byte())


def tensor(im):
    return to_tensor(im).unsqueeze(0).to(device)


def iterate(enc, src, tgt, eps, steps, local, alpha=1, clusters=6):
    x = tensor(src)
    g, p = enc(tensor(tgt))
    c = centers(p, clusters)
    z = x.clone()
    trace = []
    for _ in range(steps):
        z.requires_grad_()
        i, j, h, w = RandomResizedCrop.get_params(z, (0.5, 1.0), (0.85, 1.18))
        crop = F.interpolate(
            z[:, :, i : i + h, j : j + w],
            size=(224, 224),
            mode="bilinear",
            align_corners=False,
        )
        a, b = enc(crop)
        loss = 1 - (a * g).sum()
        if local:
            loss = loss + transport(centers(b, clusters), c)
        grad = torch.autograd.grad(loss, z)[0]
        z = (
            x + (z.detach() - alpha * grad.sign() / 255 - x).clamp(-eps / 255, eps / 255)
        ).clamp(0, 1)
        trace.append(round(loss.item(), 6))
    return image(z), trace


class MiniDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(512, 64 * 7 * 7),
            nn.Unflatten(1, (64, 7, 7)),
            *[
                layer
                for a, b in [(64, 48), (48, 32), (32, 16), (16, 8)]
                for layer in [nn.ConvTranspose2d(a, b, 4, 2, 1), nn.GELU()]
            ],
            nn.ConvTranspose2d(8, 3, 4, 2, 1),
            nn.Tanh(),
        )

    def forward(self, x):
        return self.net(x)


def train_tiny(enc, path, steps=36):
    # Synthetic texture pairs only. No evaluation images or Qwen labels.
    decoder = MiniDecoder().to(device)
    opt = torch.optim.AdamW(decoder.parameters(), lr=0.003)
    bank = torch.cat(
        [
            F.interpolate(torch.rand(8, 3, i, i, device=device), size=224, mode="bilinear")
            for i in (3, 8, 16, 32)
        ]
    )
    reps = torch.cat([enc(b)[0] for b in bank.split(4)])
    labels = torch.arange(4, device=device)
    losses = []
    for _ in range(steps):
        ids = torch.randperm(len(bank), device=device)[:8]
        targets = reps[ids[:4]]
        out = (bank[ids[4:]] + decoder(targets) * 16 / 255).clamp(0, 1)
        logits = enc(out)[0] @ targets.T / 0.07
        loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    torch.save(dict(weights=decoder.state_dict(), losses=losses), path)


@torch.no_grad()
def mini(enc, src, tgt, eps, path):
    dec = MiniDecoder().to(device)
    dec.load_state_dict(torch.load(path, map_location=device, weights_only=True)["weights"])
    noise = dec.eval()(enc(tensor(tgt))[0])
    return image((tensor(src) + noise * eps / 255).clamp(0, 1)), []


def diverse(x):
    if torch.rand(()) >= 0.7:
        return x
    width = x.shape[-1]
    side = int(torch.randint(int(width * 0.9), width, ()))
    top, left = torch.randint(width - side + 1, (2,)).tolist()
    small = F.interpolate(x, size=(side, side), mode="bilinear", align_corners=False)
    return F.pad(small, (left, width - side - left, top, width - side - top))


def block_views(x, views=4):
    # Transform only the gradient inputs. The saved sample keeps the original geometry.
    _, c, h, w = x.shape
    tiles = (
        x.reshape(1, c, 2, h // 2, 2, w // 2)
        .permute(0, 2, 4, 1, 3, 5)
        .reshape(4, c, h // 2, w // 2)
    )
    idx = torch.rand(views, 4).argsort(dim=1)
    shuffled = tiles[idx.flatten()]
    angle = torch.randn(views * 4, device=x.device).clamp(-2, 2) * 0.15
    a, b = angle.cos(), angle.sin()
    z = torch.zeros_like(a)
    matrix = torch.stack((a, -b, z, b, a, z), 1).reshape(-1, 2, 3)
    grid = F.affine_grid(matrix, shuffled.size(), align_corners=False)
    rotated = F.grid_sample(shuffled, grid, align_corners=False, padding_mode="reflection")
    return (
        rotated.reshape(views, 2, 2, c, h // 2, w // 2)
        .permute(0, 3, 1, 4, 2, 5)
        .reshape(views, c, h, w)
    )


def smooth_gradient(grad):
    axis = torch.arange(-3, 4, device=grad.device, dtype=grad.dtype)
    kernel = torch.softmax(-axis.square() / 4.5, dim=0)
    weights = torch.outer(kernel, kernel).expand(grad.size(1), 1, 7, 7)
    return F.conv2d(grad, weights, padding=3, groups=grad.size(1))


def baseline(enc, src, tgt, method, eps, steps, alpha, decay):
    """Targeted CLIP cosine-distance baselines plus a random control."""
    x = tensor(src)
    radius = eps / 255
    if method == "Gaussian":
        return image(
            (x + (torch.randn_like(x) * radius / 2).clamp(-radius, radius)).clamp(0, 1)
        ), []
    goal = enc(tensor(tgt))[0]
    if method == "V-Align":
        target_values = enc.values(tensor(tgt))
    z = x.clone()
    if method == "PGD":
        z = (x + torch.empty_like(x).uniform_(-radius, radius)).clamp(0, 1)
    momentum = 0
    trace = []
    for _ in range(1 if method == "FGSM" else steps):
        z.requires_grad_()
        point = z
        if method == "DI-FGSM":
            point = diverse(z)
        elif method == "NI-FGSM":
            point = z - decay * alpha / 255 * momentum
        elif method == "BSR-CLIP":
            point = block_views(z)
        loss = 1 - (enc(point)[0] * goal).sum(-1).mean()
        if method == "V-Align":
            # Symmetric nearest-neighbour matching tolerates changes in spatial layout.
            sim = enc.values(z) @ target_values.transpose(1, 2)
            local = 1 - (sim.amax(-1).mean() + sim.amax(-2).mean()) / 2
            loss = (loss + local) / 2
        grad = torch.autograd.grad(loss, z)[0]
        if method == "TI-FGSM":
            grad = smooth_gradient(grad)
        if method in {"MI-FGSM", "NI-FGSM", "BSR-CLIP"}:
            momentum = decay * momentum + grad / grad.abs().mean().clamp_min(1e-12)
            grad = momentum
        step = radius if method == "FGSM" else alpha / 255
        z = (x + (z.detach() - step * grad.sign() - x).clamp(-radius, radius)).clamp(0, 1)
        trace.append(round(loss.item(), 6))
    return image(z), trace


class Judge:
    def __init__(self, judge_id="qwen25"):
        from settings import EXTRA, JUDGES
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        path = JUDGES[judge_id]
        model_cls = Qwen2_5_VLForConditionalGeneration
        kwargs = {}
        if judge_id in EXTRA:
            from transformers import AutoModelForImageTextToText

            model_cls = AutoModelForImageTextToText
        if judge_id == "qwen3":
            from transformers import Qwen3VLForConditionalGeneration

            model_cls = Qwen3VLForConditionalGeneration
            free = torch.cuda.mem_get_info()[0] // 2**30
            kwargs = dict(
                device_map="auto", max_memory={0: f"{max(1, free - 5)}GiB", "cpu": "76GiB"}
            )
        self.processor = AutoProcessor.from_pretrained(
            path, local_files_only=True, use_fast=False
        )
        self.model = model_cls.from_pretrained(
            path,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            **kwargs,
        ).eval()
        if not kwargs:
            self.model.to(device)

    @torch.inference_mode()
    def __call__(self, im, question, max_tokens=12):
        p = self.processor
        msg = [
            dict(
                role="user",
                content=[dict(type="image"), dict(type="text", text=question)],
            )
        ]
        inputs = p(
            text=[p.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)],
            images=[im],
            return_tensors="pt",
        ).to(device)
        tokens = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
        return p.batch_decode(tokens[:, inputs.input_ids.shape[1] :], skip_special_tokens=True)[
            0
        ].strip()
