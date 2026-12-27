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
    def __init__(self):
        from transformers import CLIPModel

        clip = CLIPModel.from_pretrained(os.environ["CLIP_PATH"], local_files_only=True)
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


def iterate(enc, src, tgt, eps, steps, local):
    x = tensor(src)
    g, p = enc(tensor(tgt))
    c = centers(p)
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
            loss = loss + transport(centers(b), c)
        grad = torch.autograd.grad(loss, z)[0]
        z = (x + (z.detach() - grad.sign() / 255 - x).clamp(-eps / 255, eps / 255)).clamp(0, 1)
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


class Judge:
    def __init__(self):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        path = os.environ["QWEN_PATH"]
        self.processor = AutoProcessor.from_pretrained(
            path, local_files_only=True, use_fast=False
        )
        self.model = (
            Qwen2_5_VLForConditionalGeneration.from_pretrained(
                path,
                local_files_only=True,
                torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )
            .eval()
            .to(device)
        )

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
