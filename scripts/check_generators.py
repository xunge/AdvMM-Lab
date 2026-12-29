"""GPU smoke check using temporary directories, without publishing experiments."""

import json
import sys
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "lab"), str(root / ".venv/qwen3")]
from api import schemas  # noqa: E402
from core.settings import METHODS, corpus_dir  # noqa: E402
from evaluation.audit_study import audit  # noqa: E402
from experiments import run, study  # noqa: E402


def check():
    images = corpus_dir("imagenette")
    pair = json.loads((images / "pairs.json").read_text())[0]
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        one = run.experiment(
            images / f"{pair['src']}.png",
            images / f"{pair['tgt']}.png",
            pair["source"],
            pair["target"],
            question="english",
            methods=METHODS,
            steps=2,
            eps=8,
            folder=d / "one",
        )
        study.run(
            d / "group",
            schemas.Study(
                dataset="imagenette",
                count=1,
                judges=["qwen25"],
                methods=METHODS,
                steps=2,
                budgets=[8],
            ).model_dump(),
        )
        audit(d / "group")
        rows = json.loads((d / "group" / "result.json").read_text())["rows"]
        for method, a, b in zip(METHODS, one["rows"], rows, strict=True):
            if (
                a["method"] != method
                or b["method"] != method
                or a.get("sha256") != b["sha256"]
                or a["status"] not in ("未命中", "命中", "基线不符")
            ):
                raise ValueError(method)
            print("OK", method, b["sha256"])


if __name__ == "__main__":
    check()
