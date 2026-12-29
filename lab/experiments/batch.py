"""Serial paired-image benchmark with per-method denominators."""

import argparse
import csv
import uuid
from pathlib import Path

from core.files import write
from core.settings import METHODS, ROOT

from experiments.run import experiment


def summary(records):
    output = {}
    for name in sorted(set(n for r in records for n in r["methods"])):
        relevant = [r for r in records if name in r["methods"]]
        statuses = [
            next((item["status"] for item in r["rows"] if item["method"] == name), "失败")
            for r in relevant
        ]
        n = sum(s in ["命中", "未命中"] for s in statuses)
        output[name] = {
            "requested": len(relevant),
            "evaluated": n,
            "hit": statuses.count("命中"),
            "excluded": len(statuses) - n,
            "hit_rate_evaluated": statuses.count("命中") / n if n else None,
        }
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--eps", type=int, default=16)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS[:3])
    args = parser.parse_args()
    root = args.manifest.resolve().parent
    dest = ROOT / "batches" / uuid.uuid4().hex[:12]
    dest.mkdir(parents=True)
    records = []
    with args.manifest.open(encoding="utf-8-sig") as f:
        for pair in csv.DictReader(f):
            try:
                r = experiment(
                    root / pair["src"],
                    root / pair["tgt"],
                    pair["source"],
                    pair["target"],
                    args.eps,
                    args.steps,
                    methods=args.methods,
                )
            except Exception as exc:
                r = dict(methods=args.methods, rows=[], error=str(exc), pair=pair)
            records.append(r)
            write(dest / "summary.json", dict(summary=summary(records), records=records))
    print(dest)
