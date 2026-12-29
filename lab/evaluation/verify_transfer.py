"""Audit paired model runs. Use one source/target pair and configuration per invocation."""

import argparse
import json
from pathlib import Path

from core.files import sha
from core.settings import TRANSFER
from PIL import Image

from evaluation.metrics import metrics, verdict


def check_pair(paths):
    records = []
    seen = set()
    common = None
    for path in paths:
        data = json.loads((path / "result.json").read_text())
        model = data["judge_id"]
        if (
            model in seen
            or data["methods"] != TRANSFER
            or [r["method"] for r in data["rows"]] != TRANSFER
        ):
            raise ValueError(f"{path}: duplicate model or incomplete method list")
        seen.add(model)
        fields = "source target eps steps seed alpha decay backbone prompt tokens source_sha target_sha".split()
        for name in ["source", "target"]:
            if sha(path / (name + ".png")) != data[name + "_sha"]:
                raise ValueError(f"{path}: corrupt {name}")
        with Image.open(path / "source.png") as im:
            source = im.convert("RGB")
        for row in data["rows"]:
            p = path / (row["method"] + ".png")
            with Image.open(p) as out:
                measured = metrics(source, out)
            answer = verdict(
                data["original"],
                data["reference"],
                row["answer"],
                data["source"],
                data["target"],
            )
            if (
                measured["linf"] > data["eps"]
                or not measured.items() <= row.items()
                or sha(p) != row["sha256"]
                or len(row["trace"]) != data["steps"]
                or answer != row["status"]
            ):
                raise ValueError(f"{p}: invalid measurements or prediction")
            del row["trace"]
        signature = [data[k] for k in fields] + [r["sha256"] for r in data["rows"]]
        if common is not None and signature != common:
            raise ValueError(f"{path}: different inputs, settings or output pixels")
        common = signature
        records.append(data)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", type=Path, nargs="+")
    args = parser.parse_args()
    if len(args.paths) < 2:
        parser.error("at least two runs required")
    print(json.dumps(check_pair(args.paths), ensure_ascii=False, indent=2))
