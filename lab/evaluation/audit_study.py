"""Validate exported study rows, image budgets and paired denominators."""

import argparse
import csv
import json
import math
from collections import Counter
from itertools import product
from pathlib import Path

from core.files import sha
from core.settings import REPOS, corpus_dir
from PIL import Image

from evaluation.metrics import metrics, verdict


def require(ok, where):
    if not ok:
        raise ValueError(where)


def audit(folder):
    data = json.loads((folder / "result.json").read_text())
    cfg = data["config"]
    root = corpus_dir(cfg.get("dataset", "cifar10"))
    pairs = json.loads((root / "pairs.json").read_text())[: cfg["count"]]
    require(
        len({r[k] for r in pairs for k in ("src", "tgt")})
        == 2 * len(pairs)
        == cfg["count"] * 2,
        "invalid pairs",
    )
    if len(pairs) == 100:
        for label in ("source", "target"):
            require(set(Counter(p[label] for p in pairs).values()) == {10}, label)
    with (folder / "results.csv").open(encoding="utf-8-sig") as f:
        csvrows = list(csv.DictReader(f))
    rows = data["rows"]
    require(data["status"] == "已结束" and len(csvrows) == len(rows), "incomplete")
    expected = set(
        product(
            range(1, len(pairs) + 1),
            cfg["methods"],
            cfg["budgets"],
            cfg["judges"],
            ["raw", *cfg["defenses"]],
        )
    )
    checks = {}
    for r, export in zip(rows, csvrows):
        require({k: str(v) for k, v in r.items()} == export, r["file"])
        expected.remove((r["id"], r["method"], r["eps"], r["judge"], r["defense"]))
        pair = pairs[r["id"] - 1]
        require(pair.items() <= r.items(), r["id"])
        require(
            verdict(r["original"], r["reference"], r["answer"], r["source"], r["target"])
            == r["status"],
            r["file"],
        )
        name = f"{r['id']}-{r['method']}-{r['eps']}.png"
        require(r["file"] == name and math.isfinite(r["lpips"]), name)
        if name not in checks:
            path = folder / name
            with Image.open(root / f"{pair['src']}.png") as x, Image.open(path) as z:
                checks[name] = dict(**metrics(x, z), sha256=sha(path), lpips=r["lpips"])
        require(checks[name].items() <= r.items() and r["linf"] <= r["eps"], name)
    require(not expected, "missing rows")
    learned = set(cfg["defenses"]) & {"csr", "ttc"}
    if learned:
        meta = json.loads((folder / "defenses.json").read_text())
        require(
            meta["revision"] == REPOS["CSR"][1] and meta["backbone"] == "B32", "defense version"
        )
        originals = {str(r[k]): root / f"{r[k]}.png" for r in pairs for k in ("src", "tgt")}
        originals.update({Path(name).stem: folder / name for name in checks})
        expected_files = {
            f"{d}-{k}.png": path for d in learned for k, path in originals.items()
        }
        require(expected_files.keys() == meta["files"].keys(), "defense coverage")
        for name, path in expected_files.items():
            info = meta["files"][name]
            require(info["sha256"] == sha(folder / name), name)
            with Image.open(path) as x, Image.open(folder / name) as y:
                require(
                    x.size == y.size and (x.tobytes() != y.tobytes()) == info["changed"], name
                )
                if name.startswith("csr-"):
                    require(info["flag"] or not info["changed"], name)
        print(len(expected_files), "defense images verified")
    print(len(rows), "records", len(checks), "unique files")
    for j, m, b in product(cfg["judges"], cfg["methods"], cfg["budgets"]):
        s = [r for r in rows if (r["judge"], r["method"], r["eps"]) == (j, m, b)]
        grouped = {
            d: {
                r["id"]: r["status"] == "命中"
                for r in s
                if r["defense"] == d and r["status"] != "基线不符"
            }
            for d in ["raw", *cfg["defenses"]]
        }
        raw = grouped.pop("raw")
        print(j, m, b, sum(raw.values()), "/", len(raw))
        for d, other in grouped.items():
            common = raw.keys() & other.keys()
            print(
                d, len(common), sum(raw[k] for k in common), "->", sum(other[k] for k in common)
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    audit(p.parse_args().folder)
