"""Isolated upstream ensemble adapters. Never invoke remote evaluation scripts."""

import json
import runpy
import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType

from core.settings import B16, B32, DINO, JUDGES, LAION, UPSTREAM

from attacks.official import revision


def local_models():
    import transformers as hf

    paths = {
        "openai/clip-vit-base-patch16": B16,
        "openai/clip-vit-base-patch32": B32,
        "laion/CLIP-ViT-G-14-laion2B-s12B-b42K": LAION,
        "OpenGVLab/InternVL3-1B-hf": JUDGES["intern"],
        "facebook/dinov2-base": DINO,
    }
    paths.update({str(p): p for p in paths.values()})

    def local(cls):
        load = cls.from_pretrained

        def get(key, *args, **kwargs):
            # Both entries only use the CLIP processor/tokenizer for text.
            if key == "openai/clip-vit-large-patch14-336" and cls is hf.CLIPProcessor:
                path = B32
            elif key.endswith("laion2B-s12B-b42K") and cls is hf.AutoTokenizer:
                path = B32
            else:
                path = paths[key]
            kwargs["local_files_only"] = True
            return load(str(path), *args, **kwargs)

        cls.from_pretrained = staticmethod(get)

    for cls in (
        hf.CLIPModel,
        hf.CLIPProcessor,
        hf.AutoTokenizer,
        hf.AutoModel,
        hf.AutoProcessor,
        hf.AutoImageProcessor,
        hf.AutoModelForImageTextToText,
    ):
        local(cls)


def stub(name, **attrs):
    module = ModuleType(name)
    vars(module).update(attrs)
    sys.modules[name] = module
    return module


def vattack(root, c):
    from omegaconf import OmegaConf

    # Upstream has no utils.py, imports plotting and CSV packages only for I/O.
    stub("utils", ensure_dir=lambda path: Path(path).mkdir(parents=True, exist_ok=True))
    stub("config.config_schema", MainConfig=dict)
    stub("pytorch_lightning", seed_everything=None)
    stub("matplotlib.pyplot")
    stub("matplotlib", pyplot=sys.modules["matplotlib.pyplot"])
    stub("pandas")
    main = runpy.run_path(str(root / "V-Attack.py"))["main"].__wrapped__
    main.__globals__["load_labels_from_csv"] = lambda path, label_column: [
        r[label_column] for r in c["labels"]
    ]
    main.__globals__["set_environment"].__defaults__ = (c["seed"],)
    cfg = OmegaConf.load(root / "config/ensemble.yaml")
    cfg.model.device = "cuda:0"
    cfg.data.cle_data_path = c["src"]
    cfg.data.output = c["output"]
    cfg.data.num_samples = len(c["labels"])
    cfg.optim.update(steps=c["steps"], epsilon=c["eps"], alpha=c["alpha"])
    main(cfg)


def mpc(root, c):
    import torch

    torch.use_deterministic_algorithms(True)
    # Avoid importing optional, unused model families in the upstream package.
    revision("kmeans_pytorch")
    sys.path.insert(0, str(UPSTREAM / "kmeans_pytorch"))
    pkg = stub("surrogates", __path__=[str(root / "surrogates")])
    stub("surrogates.FeatureExtractors", __path__=[str(root / "surrogates/FeatureExtractors")])
    for key, cls in {
        "Base": "EnsembleFeatureExtractor_our",
        "ClipB16": "ClipB16FeatureExtractor",
        "ClipB32": "ClipB32FeatureExtractor",
        "ClipL336": "ClipL336FeatureExtractor",
        "ClipLaion": "ClipLaionFeatureExtractor",
        "InternVL3_1B": "InternVL3_1B_FeatureExtractor",
        "DINOv2_Base": "DINOv2FeatureExtractor",
    }.items():
        setattr(pkg, cls, getattr(import_module("surrogates.FeatureExtractors." + key), cls))
    stub("config_schema", MainConfig=dict)
    path = root / "generate_adversarial_examples_MPCAttack.py"
    # The release hard-codes 300 despite accepting --steps.
    source = path.read_text().replace("tqdm(range(300),", "tqdm(range(args.steps),")
    # CUDA antialiased resize has a nondeterministic backward. Keep crop gradients on CPU.
    source = source.replace("source_crop(adv_img)", "source_crop(adv_img.cpu()).to(device)")
    scope = {"__name__": "mpc_local", "__file__": str(path)}
    exec(compile(source, str(path), "exec"), scope)
    sys.argv = [str(path)]
    args = scope["get_args"]()
    args.cle_data_path = c["src"]
    args.tgt_data_path = c["tgt"]
    args.output = c["output"]
    args.epsilon = c["eps"]
    args.steps = c["steps"]
    args.alpha = c["alpha"]
    scope["set_seed"](c["seed"])
    scope["run_attack"](args)


if __name__ == "__main__":
    c = json.loads(Path(sys.argv[1]).read_text())
    method = c["method"]
    revision(method)
    root = UPSTREAM / method
    local_models()
    sys.path.insert(0, str(root))
    {"V-Attack": vattack, "MPCAttack": mpc}[method](root, c)
