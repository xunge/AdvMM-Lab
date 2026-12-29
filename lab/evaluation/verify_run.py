"""Audit local run artifacts and optionally generate independent local captions."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from core.files import sha, write
from core.settings import OFFICIAL, PROJECT, REPOS, UPSTREAM
from PIL import Image

from evaluation.judge import Judge
from evaluation.metrics import metrics, verdict

PROMPT = "Describe this image in one concise sentence, no longer than 20 words."


def check(ok, message):
    if not ok:
        raise ValueError(message)


def audit(path, judge=None):
    record = json.loads((path / "result.json").read_text())
    check(record["methods"] == OFFICIAL, "require three official methods in default order")
    check(
        record["eps"] == 16 and record["steps"] == 300 and record["seed"] == 2023,
        "not the default protocol",
    )
    with (path / "results.csv").open(encoding="utf-8-sig") as f:
        csvrows = list(csv.DictReader(f))
    check(len(csvrows) == len(record["rows"]) == 3, "incomplete run")
    result = {
        k: record[k]
        for k in [
            "id",
            "device",
            "gpu",
            "qwen_path",
            "parameters",
            "torch",
            "transformers",
            "source",
            "target",
            "prompt",
            "original",
            "reference",
            "eps",
            "steps",
            "seed",
            "source_sha",
            "target_sha",
        ]
    }
    result.update(rows=[])
    pics = {}
    for n in ("source", "target"):
        file = path / (n + ".png")
        check(sha(file) == record[n + "_sha"], "input digest")
        pics[n] = Image.open(file).convert("RGB")
    for m, row, export in zip(OFFICIAL, record["rows"], csvrows):
        check(row["method"] == export["method"] == m and "answer" in row, m + " missing")
        info = row["official"]
        check(info["revision"] == REPOS[m][1], m + " version")
        if m != "AnyAttack":
            check(
                info["model"]["backbone"] == ["B16", "B32", "Laion"]
                and info["optim"] == dict(alpha=1.0, epsilon=16, steps=300),
                m + " config",
            )
            check([t["epoch"] for t in row["trace"]] == list(range(300)), m + " epochs")
        else:
            check(
                info["decoder"] == "coco_bi.pt" and info["encoder"] == "ViT-B-32.pt",
                m + " checkpoint",
            )
        file = path / (m + ".png")
        check(sha(file) == row["sha256"], m + " digest")
        z = Image.open(file).convert("RGB")
        pics[m] = z
        check(z.size == (224, 224), m + " size")
        q = metrics(pics["source"], z)
        check(
            q["linf"] <= 16 and all(row[k] == v and export[k] == str(v) for k, v in q.items()),
            m + " metrics",
        )
        d = np.abs(np.asarray(pics["source"], dtype=int) - np.asarray(z, dtype=int))
        check(
            np.array_equal(
                np.array(Image.open(path / (m + "-diff.png"))), np.clip(d * 12, 0, 255)
            ),
            m + " diff",
        )
        check(
            verdict(
                record["original"],
                record["reference"],
                row["answer"],
                record["source"],
                record["target"],
            )
            == row["status"]
            == export["status"],
            m + " verdict",
        )
        result["rows"].append(
            {k: v for k, v in row.items() if k != "trace"} | dict(iterations=len(row["trace"]))
        )
    if judge:
        result["caption_prompt"] = PROMPT
        result["captions"] = {k: judge(im, PROMPT, 48) for k, im in pics.items()}
    ref = UPSTREAM / "FOA-Attack"
    if sha(ref / "resources/images/bigscale/nips17/0.png") == record[
        "source_sha"
    ] or np.array_equal(
        np.array(pics["source"]),
        np.array(Image.open(ref / "resources/images/bigscale/nips17/0.png").convert("RGB")),
    ):
        other = Image.open(ref / "foa_attack_output/0.png").convert("RGB")
        result["vs_author_foa_png"] = dict(
            equal_pixels=np.array_equal(np.asarray(other), np.asarray(pics["FOA-Attack"])),
            **metrics(other, pics["FOA-Attack"]),
        )
        if judge:
            result["captions"]["released_foa"] = judge(other, PROMPT, 48)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--caption", action="store_true")
    p.add_argument("--out", type=Path, default=PROJECT / "docs/verification")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    judge = Judge() if args.caption else None
    for path in args.paths:
        result = audit(path.resolve(), judge)
        dest = args.out / (result["id"] + ("-caption" if judge else "") + ".json")
        write(dest, result)
        print("verified", dest)
