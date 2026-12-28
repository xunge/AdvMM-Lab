"""Local paths and immutable source revisions. No model download during inference."""

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
STORE = Path(os.environ.get("VL_MODELS", Path.home() / "share/model")).expanduser().resolve()
UPSTREAM = PROJECT / "upstream"
REPOS = {
    "M-Attack": ("VILA-Lab/M-Attack", "9e0cc64a22dff799fa84c12a4e51934d1e849e29"),
    "FOA-Attack": (
        "jiaxiaojunQAQ/FOA-Attack",
        "6aa9ad463a1e812b7f77ff2e5c4b1712e7c78c4b",
    ),
    "AnyAttack": (
        "jiamingzhang94/AnyAttack",
        "510d0e775b542af42b02b6fc2dff2da1eac9831f",
    ),
    "CSR": ("Summu77/CSR", "a5009cc02f1c7ec8a554a12e77cd1f171a0d60ce"),
    "kmeans_pytorch": (
        "subhadarship/kmeans_pytorch",
        "f7f36bd1cb4e3a761d73d584866d0a9c6b4d2805",
    ),
}
OFFICIAL = list(REPOS)[:3]
B16 = STORE / "clip-vit-base-patch16"
B32 = STORE / "clip-vit-base-patch32"
LAION = STORE / "CLIP-ViT-g-14-laion2B-s12B-b42K"
ANY = STORE / "AnyAttack/coco_bi.pt"
OPENAI = STORE / "openai-clip/ViT-B-32.pt"
MINI = STORE / "VL-Lab/AnyAttack-mini.pt"
QWEN = Path(os.getenv("QWEN_PATH", STORE / "Qwen2.5-VL-3B-Instruct"))
os.environ.setdefault("CLIP_PATH", str(B32))
os.environ.setdefault("QWEN_PATH", str(QWEN))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

QWEN3 = STORE / "Qwen3-VL-32B-Instruct"
Q3_LIB = PROJECT / ".venv/qwen3"
JUDGES = {"qwen25": QWEN, "qwen3": QWEN3}
EXTRA = json.loads((ROOT / "judges.json").read_text())
JUDGES.update({k: STORE / r["repo"].split("/")[-1] for k, r in EXTRA.items()})
BACKBONES = {"B32": B32, "B16": B16}
BASELINES = ["FGSM", "PGD", "MI-FGSM", "Gaussian"]
TRANSFER = ["DI-FGSM", "TI-FGSM", "NI-FGSM", "BSR-CLIP", "V-Align"]
BASELINES += TRANSFER
METHODS = OFFICIAL + ["M-single", "FOA-single", "AnyAttack-mini"] + BASELINES

CORPORA = json.loads((ROOT / "corpora.json").read_text())


def corpus_dir(key):
    if key not in CORPORA:
        raise ValueError(key)
    return PROJECT / "data" / ("cifar100pairs" if key == "cifar10" else key + "-pairs")


STUDY_METHODS = BASELINES + OFFICIAL + ["MPC-CLIP", "IAU-FOA-2"]
DEFENSES = ["jpeg", "resize", "median", "csr", "ttc"]
