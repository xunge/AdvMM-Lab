"""Run IAU-FOA in isolation because its resize patches are process-wide."""

import runpy
import sys

from core.settings import B16, B32, DINO, JUDGES, LAION, UPSTREAM

from attacks.official import revision

if __name__ == "__main__":
    from transformers import AutoModel, AutoModelForImageTextToText, CLIPModel

    revision("kmeans_pytorch")
    root = UPSTREAM / "IAU-FOA"
    sys.path[:0] = [str(root), str(UPSTREAM / "kmeans_pytorch")]
    # torch 2.8 backward requires a vector index even for singleton clusters.
    import shutil
    import tempfile
    from pathlib import Path

    stage = tempfile.TemporaryDirectory()
    path = Path(stage.name) / "kmeans_pytorch"
    shutil.copytree(
        UPSTREAM / "kmeans_pytorch" / "kmeans_pytorch",
        path,
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    module = path / "__init__.py"
    module.write_text(
        module.read_text().replace(
            "torch.nonzero(choice_cluster == index).squeeze()",
            "torch.nonzero(choice_cluster == index).flatten()",
        )
    )
    sys.path.insert(0, stage.name)
    load = CLIPModel.from_pretrained

    def local(key):
        paths = {
            "laion/CLIP-ViT-G-14-laion2B-s12B-b42K": LAION,
            "openai/clip-vit-base-patch16": B16,
            "openai/clip-vit-base-patch32": B32,
        }
        return load(str(paths[key]), local_files_only=True)

    CLIPModel.from_pretrained = staticmethod(local)

    def redirect(cls, path):
        original = cls.from_pretrained
        cls.from_pretrained = staticmethod(
            lambda key, **kw: original(str(path), local_files_only=True, **kw)
        )

    redirect(AutoModel, DINO)
    redirect(AutoModelForImageTextToText, JUDGES["intern"])
    runpy.run_path(str(root / "IAU_FOA.py"), run_name="__main__")
