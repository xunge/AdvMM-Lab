"""Build paired tables from the five audited benchmark folders."""

import csv
import json
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lab"))
from core.settings import CORPORA, corpus_dir  # noqa: E402

DEST = ROOT / "docs/benchmark"
MODELS = {"qwen25": "Qwen2.5-VL-3B", "qwen3_2b": "Qwen3-VL-2B"}
METHODS = ["Gaussian", "FGSM", "MI-FGSM"]
PILOT = ["M-Attack", "FOA-Attack", "AnyAttack"]


def export(name, rows):
    with (DEST / name).open("w", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def table(title, columns, rows):
    return (
        "\n".join(
            [
                "## " + title,
                "",
                "|" + columns + "|",
                "|" + "---|" * (1 + columns.count("|")),
                *("|" + "|".join(map(str, row)) + "|" for row in rows),
            ]
        )
        + "\n"
    )


def index(rows, judge, method, eps, defense="raw"):
    return {
        (r["dataset"], r["id"]): r["status"] == "命中"
        for r in rows
        if (r["judge"], r["method"], r["eps"], r["defense"]) == (judge, method, eps, defense)
        and r["status"] != "基线不符"
    }


def ratio(n, total):
    return f"{n}/{total} ({100 * n / total:.2f}%)" if total else "—"


def counts(rows, methods, budgets):
    for judge, name in MODELS.items():
        for eps in budgets:
            cells = [index(rows, judge, m, eps) for m in methods]
            if any(c.keys() != cells[0].keys() for c in cells):
                raise ValueError("inconsistent baselines")
            yield [name, eps, *[ratio(sum(c.values()), len(c)) for c in cells]]


def main(ids):
    studies = {}
    for sid in ids:
        d = json.loads((ROOT / "data/studies" / sid / "result.json").read_text())
        cfg = d["config"]
        key = cfg["dataset"]
        pilot = cfg["count"] == 10
        if pilot:
            key += "-pilot"
        expected = dict(
            count=10 if pilot else 100,
            methods=PILOT if pilot else METHODS,
            budgets=[16] if pilot else [8, 16],
            judges=list(reversed(MODELS)),
            defenses=[] if pilot else ["jpeg"],
            steps=20 if pilot else 10,
            alpha=1 if pilot else 2,
            seed=2023,
            decay=1,
            backbone="B32",
        )
        if (
            d["status"] != "已结束"
            or key in studies
            or any(cfg[k] != v for k, v in expected.items())
            or len(d["rows"]) != (60 if pilot else 2400)
        ):
            raise ValueError(sid)
        studies[key] = d
    if set(studies) != set(CORPORA) | {"imagenette-pilot"}:
        raise ValueError("expected four main studies and one pilot")

    def rows(key):
        d = studies[key]
        return [dict(dataset=d["config"]["dataset"], study_id=d["id"], **r) for r in d["rows"]]

    allrows = [r for k in CORPORA for r in rows(k)]
    pilot = rows("imagenette-pilot")
    export("results.csv", allrows)
    export("pilot.csv", pilot)
    (DEST / "configs.json").write_text(
        json.dumps(
            [
                {k: d[k] for k in ["id", "config", "prompt", "seconds"]}
                for d in studies.values()
            ],
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    pairs = []
    byset = []
    for k, s in CORPORA.items():
        manifest = json.loads((corpus_dir(k) / "pairs.json").read_text())
        pairs.extend(dict(dataset=k, **p) for p in manifest)
        for row in counts(rows(k), METHODS, [8, 16]):
            byset.append([s["name"], *row])
    export("pairs.csv", pairs)
    header = "模型|ε × 255|高斯噪声|FGSM|MI-FGSM"
    sections = [
        table("四组合并的定向命中率（未经 JPEG）", header, counts(allrows, METHODS, [8, 16])),
        table("分测试集结果", "测试集|" + header, byset),
    ]
    clean = []
    changes = []

    def norm(s):
        return s.strip(" \n。，.!！").casefold()

    for j, name in MODELS.items():
        raw = [r for r in allrows if r["judge"] == j and r["defense"] == "raw"]
        for dataset, spec in CORPORA.items():
            base = [
                r
                for r in raw
                if r["dataset"] == dataset and r["method"] == "Gaussian" and r["eps"] == 8
            ]
            clean.append(
                [
                    name,
                    spec["name"],
                    sum(norm(r["original"]) == r["source"] for r in base),
                    sum(norm(r["reference"]) == r["target"] for r in base),
                    sum(r["status"] != "基线不符" for r in base),
                ]
            )
        for eps in (8, 16):
            for method in METHODS:
                sub = [
                    r
                    for r in raw
                    if r["eps"] == eps and r["method"] == method and r["status"] != "基线不符"
                ]
                changes.append(
                    [
                        name,
                        method,
                        eps,
                        len(sub),
                        sum(norm(r["answer"]) != r["source"] for r in sub),
                        sum(r["status"] == "命中" for r in sub),
                        sum(
                            norm(r["answer"]) not in CORPORA[r["dataset"]]["labels"]
                            for r in sub
                        ),
                    ]
                )
    sections.extend(
        [
            table(
                "干净样本识别（每组各 100 对）",
                "模型|测试集|原图答对|目标图答对|两张均对",
                clean,
            ),
            table(
                "回答变化与定向命中（未经 JPEG）",
                "模型|方法|ε × 255|有效对|偏离原类|其中命中目标|其中超出选项",
                changes,
            ),
        ]
    )
    defense = []
    joint = []
    quality = []
    for eps in (8, 16):
        for m in METHODS:
            block = [
                r
                for r in allrows
                if r["judge"] == "qwen25"
                and r["defense"] == "raw"
                and r["method"] == m
                and r["eps"] == eps
            ]
            quality.append(
                [
                    m,
                    eps,
                    *[round(mean(r[k] for r in block), 4) for k in ("psnr", "ssim", "lpips")],
                ]
            )
            a, b = [index(allrows, j, m, eps) for j in MODELS]
            shared = a.keys() & b.keys()
            joint.append(
                [
                    m,
                    eps,
                    len(shared),
                    sum(a[k] for k in shared),
                    sum(b[k] for k in shared),
                    sum(a[k] and b[k] for k in shared),
                ]
            )
            for j, name in MODELS.items():
                raw = index(allrows, j, m, eps)
                jpeg = index(allrows, j, m, eps, "jpeg")
                keys = raw.keys() & jpeg.keys()
                defense.append(
                    [
                        name,
                        m,
                        eps,
                        len(raw),
                        len(jpeg),
                        len(keys),
                        sum(raw[k] for k in keys),
                        sum(jpeg[k] for k in keys),
                        sum(raw[k] and not jpeg[k] for k in keys),
                        sum(jpeg[k] and not raw[k] for k in keys),
                    ]
                )
    sections.extend(
        [
            table(
                "JPEG 质量 75 配对检验",
                "模型|方法|ε × 255|原有效|压缩有效|交集|交集压缩前命中|交集压缩后命中|丢失|新增",
                defense,
            ),
            table(
                "同图跨模型比较（未经 JPEG）",
                "方法|ε × 255|双模型有效对|2.5 命中|3 命中|同时命中",
                joint,
            ),
            table(
                "图像质量（每行 400 张生成图，各计一次）",
                "方法|ε × 255|PSNR ↑ (dB)|SSIM ↑|LPIPS ↓",
                quality,
            ),
            table(
                "Imagenette 前十对探索实验（独立统计）",
                "模型|ε × 255|" + "|".join(PILOT),
                counts(pilot, PILOT, [16]),
            ),
        ]
    )
    (DEST / "tables.md").write_text(
        "# 评测统计表\n\n命中率分母仅包含原图与目标图均答对的配对。JPEG 两列命中数仅统计处理前后均有效的配对。\n\n"
        + "\n".join(sections)
    )


if __name__ == "__main__":
    main(sys.argv[1:])
