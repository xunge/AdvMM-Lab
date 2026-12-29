import os
import subprocess

from attacks.catalog import CATALOG, reference
from core.settings import (
    ANY,
    B16,
    B32,
    DINO,
    EXTRA,
    JUDGES,
    LAION,
    METHODS,
    MINI,
    OFFICIAL,
    OPENAI,
    PROJECT,
    Q3_LIB,
    QWEN,
    QWEN3,
    REPOS,
    UPSTREAM,
)
from fastapi import APIRouter, HTTPException

router = APIRouter()


def inventory():
    files = {
        "Qwen2.5-VL-3B-Instruct": [
            QWEN / "config.json",
            QWEN / "model.safetensors.index.json",
            *list(QWEN / f"model-0000{i}-of-00002.safetensors" for i in (1, 2)),
        ],
        "CLIP B/16": [B16 / "pytorch_model.bin"],
        "CLIP B/32": [B32 / "pytorch_model.bin"],
        "LAION g/14": [LAION / "model.safetensors"],
        "OpenAI CLIP": [OPENAI],
        "AnyAttack COCO": [ANY],
        "mini": [MINI],
        "DINOv2 Base": [
            DINO / name
            for name in ("config.json", "model.safetensors", "preprocessor_config.json")
        ],
    }
    files[QWEN3.name] = [
        QWEN3 / name
        for name in [
            "config.json",
            "tokenizer.json",
            "preprocessor_config.json",
            "model.safetensors.index.json",
        ]
        + [f"model-{i:05}-of-00014.safetensors" for i in range(1, 15)]
    ]
    for k, spec in EXTRA.items():
        files[JUDGES[k].name] = [JUDGES[k] / name for name in spec["files"]]
    models = [
        dict(
            name=name,
            path=str(paths[0].parent if paths[0].suffix == ".json" else paths[0]),
            ready=all(p.is_file() for p in paths),
            size=sum(p.stat().st_size for p in paths if p.is_file()),
        )
        for name, paths in files.items()
    ]
    for k, spec in EXTRA.items():
        entry = next(m for m in models if m["name"] == JUDGES[k].name)
        entry["path"] = str(JUDGES[k])
        entry["ready"] = entry["ready"] and all(
            (JUDGES[k] / name).stat().st_size == size
            for name, (size, _) in spec["files"].items()
        )
    available = [m["ready"] for m in models]
    req = {
        "M-Attack": [1, 2, 3],
        "FOA-Attack": [1, 2, 3],
        "AnyAttack": [4, 5],
        "AnyAttack-mini": [2, 6],
        "IAU-FOA-2": [1, 2],
        "IAU-FOA": [1, 2, 3, 7],
        "MPCAttack": [1, 2, 3, 7],
        "V-Attack": [1, 2, 3],
    }
    methods = []
    for m in METHODS:
        ids = req.get(m, [])
        missing = [models[i]["name"] for i in ids if not available[i]]
        if m in OFFICIAL or m in ("MPCAttack", "V-Attack"):
            for repo in [m, "kmeans_pytorch"] if m in ("FOA-Attack", "MPCAttack") else [m]:
                if not (UPSTREAM / repo / ".git").exists():
                    missing.append(repo)
        if m in ("IAU-FOA", "MPCAttack"):
            if not next(
                item["ready"] for item in models if item["name"] == JUDGES["intern"].name
            ):
                missing.append("InternVL3-1B")
        if m in ("IAU-FOA-2", "IAU-FOA"):
            if not (UPSTREAM / "kmeans_pytorch" / ".git").exists() or any(
                not (UPSTREAM / "IAU-FOA" / line.split()[1]).is_file()
                for line in (PROJECT / "docs/iau.sha256").read_text().splitlines()
            ):
                missing.append("IAU-FOA / kmeans_pytorch")
        methods.append(
            dict(**CATALOG[m], missing=missing, revision=REPOS.get(m, ("", None))[1])
        )
    judges = [
        dict(
            id=k,
            name=v.name,
            ready=available[0]
            if k == "qwen25"
            else next(m["ready"] for m in models if m["name"] == v.name)
            and all(
                (Q3_LIB / x / "__init__.py").exists()
                for x in ["transformers", "tokenizers", "accelerate", "psutil"]
            ),
        )
        for k, v in JUDGES.items()
    ]
    return dict(
        models=models,
        methods=methods,
        judges=judges,
        defense_papers=[reference(x) for x in ("CSR", "TTC")],
    )


def check_generators(cfg, inv):
    if any(CATALOG[m]["clip"] for m in cfg.methods) and inv.get("models"):
        if not inv["models"][1 if cfg.backbone == "B16" else 2]["ready"]:
            raise HTTPException(409, "所选 CLIP 权重缺失")
    for m in inv.get("methods", []):
        if m["name"] in cfg.methods and m["missing"]:
            raise HTTPException(409, "缺少文件 " + ", ".join(m["missing"]))


@router.get("/api/methods")
def method_catalog():
    inv = inventory()
    return dict(methods=inv["methods"], defense_papers=inv["defense_papers"])


@router.get("/api/models")
def models():
    result = inventory()
    try:
        result["gpu"] = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            timeout=4,
            text=True,
        ).splitlines()
    except (OSError, subprocess.SubprocessError):
        result["gpu"] = []
    result["device"] = os.getenv("CUDA_VISIBLE_DEVICES", "0")
    return result
