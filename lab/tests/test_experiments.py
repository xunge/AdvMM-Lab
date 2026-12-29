"""Small deterministic tests, independent of production queue, CUDA and weights."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from api import schemas
from core.settings import OFFICIAL
from evaluation.report import report
from experiments import run
from experiments.batch import summary
from PIL import Image


class Metrics(unittest.TestCase):
    def test_pixels_and_shape(self):
        x = Image.new("RGB", (224, 224), "red")
        self.assertEqual(run.metrics(x, x), dict(ssim=1, psnr="∞", linf=0))
        self.assertEqual(run.metrics(x, Image.new("RGB", x.size, (247, 0, 0)))["linf"], 8)
        with self.assertRaises(ValueError):
            run.metrics(x, x.resize((12, 12)))

    def test_verdict(self):
        for a, b, c, expected in [
            ("猫", "狗", "狗。", "命中"),
            ("猫", "狗", "猫", "未命中"),
            ("狗", "狗", "狗", "基线不符"),
            ("猫", "猫", "狗", "基线不符"),
        ]:
            self.assertEqual(run.verdict(a, b, c, "猫", "狗"), expected)

    def test_missing_not_zero(self):
        s = summary([dict(methods=OFFICIAL, rows=[dict(method=OFFICIAL[0], status="未命中")])])
        self.assertEqual(s[OFFICIAL[0]]["hit_rate_evaluated"], 0)
        self.assertIsNone(s[OFFICIAL[1]]["hit_rate_evaluated"])

    def test_no_fallback(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch("attacks.generation.generate", side_effect=FileNotFoundError("missing")),
            patch("experiments.run.Judge") as judge,
        ):
            result = run.experiment(
                run.ROOT / "samples/cat.png",
                run.ROOT / "samples/dog.png",
                folder=Path(d) / "failed",
            )
            self.assertEqual(result["status"], "任务失败")
            self.assertEqual([x["method"] for x in result["rows"]], OFFICIAL)
            self.assertFalse(judge.called)

    def test_png_budget_and_report(self):
        def excessive(method, a, b, dest, eps, steps, *args):
            Image.new("RGB", (224, 224), "black").save(dest)
            return {}

        with (
            tempfile.TemporaryDirectory() as d,
            patch("attacks.generation.generate", side_effect=excessive),
            patch("experiments.run.Judge") as judge,
        ):
            path = Path(d) / "test"
            result = run.experiment(
                run.ROOT / "samples/cat.png",
                run.ROOT / "samples/dog.png",
                folder=path,
                methods=["AnyAttack"],
            )
            self.assertEqual(result["rows"][0]["status"], "超限")
            self.assertFalse(judge.called)
            (path / "AnyAttack.png").write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                report(path)


class Extensions(unittest.TestCase):
    def test_english_verdict(self):
        self.assertEqual(run.verdict("Cat.", "Dog.", "dog", "cat", "dog"), "命中")
        self.assertEqual(run.verdict("A cat", "Dog.", "dog", "cat", "dog"), "基线不符")
        self.assertEqual(run.verdict("cat", "dog", "dog and cat", "cat", "dog"), "未命中")

    def test_local_methods(self):
        import torch
        from attacks.engines import baseline
        from core.settings import TRANSFER
        from torch.nn import functional as F

        class Tiny:
            def __call__(self, x):
                return F.normalize(x.mean((-2, -1)), dim=1), None

            def values(self, x):
                return F.normalize(
                    F.adaptive_avg_pool2d(x, (2, 2)).flatten(2).transpose(1, 2), dim=-1
                )

        src = Image.new("RGB", (32, 32), (130, 40, 30))
        tgt = Image.new("RGB", (32, 32), (20, 150, 150))
        for method in TRANSFER:
            with self.subTest(method=method):
                torch.manual_seed(42)
                out, trace = baseline(Tiny(), src, tgt, method, 3, 4, 1, 0.9)
                self.assertEqual(len(trace), 4)
                self.assertTrue(0 < run.metrics(src, out)["linf"] <= 3)

        from experiments.study import generate_block

        pairs = [dict(id=1, src=0, tgt=1), dict(id=2, src=1, tgt=0)]
        for method in ["Gaussian", "FGSM", "MI-FGSM"]:

            def run_group(group):
                return [
                    x.tobytes()
                    for x in generate_block(
                        Tiny(),
                        [src, tgt],
                        group,
                        dict(seed=2023, steps=4, alpha=2, decay=1),
                        method,
                        8,
                    )
                ]

            self.assertEqual(
                run_group(pairs), run_group(pairs[:1]) + run_group(pairs[1:]), method
            )

    def test_new_study_methods(self):
        import torch
        from experiments.study import generate_block

        cfg = schemas.Study(
            methods=["MPC-CLIP", "IAU-FOA-2"],
            judges=["qwen25"],
            defenses=["csr", "ttc", "jpeg", "resize", "median"],
            budgets=[8],
            steps=2,
        )

        def encoder(x):
            return torch.nn.functional.normalize(x.mean((2, 3)), dim=1), None

        x, y = [Image.new("RGB", (224, 224), color) for color in ["red", "blue"]]

        def sample():
            return next(
                generate_block(
                    encoder, [x, y], [dict(src=0, tgt=1, id=1)], cfg.model_dump(), "MPC-CLIP", 8
                )
            )

        z = sample()
        self.assertEqual(z.tobytes(), sample().tobytes())
        self.assertTrue(0 < run.metrics(x, z)["linf"] <= 8)

    def test_registry(self):
        from core.settings import EXTRA, TRANSFER

        for model in EXTRA:
            cfg = schemas.Config(
                source="cat", target="dog", judge_id=model, question="english", methods=TRANSFER
            )
            self.assertEqual(cfg.judge_id, model)


class Robustness(unittest.TestCase):
    def test_transforms(self):
        from experiments.study import defend

        src = Image.new("RGB", (224, 224), "white")
        src.putpixel((12, 12), (0, 0, 0))
        for method in ("resize", "median", "jpeg"):
            out = defend(src, method)
            self.assertEqual(out.size, src.size)
            self.assertNotEqual(out.tobytes(), src.tobytes())
        self.assertEqual(defend(src, "raw").getpixel((12, 12)), (0, 0, 0))
        with self.assertRaises(ValueError):
            defend(src, "invalid")

    def test_paired_inference(self):
        from experiments import study

        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(study, "corpus_dir", return_value=Path(d)),
            patch("experiments.study.Vision"),
            patch("experiments.study.Judge") as judge,
            patch("experiments.study.distance", return_value=0.12),
            patch("attacks.generation.baseline") as generate,
        ):
            root = Path(d)
            (root / "pairs.json").write_text(
                '[{"id":1,"source":"cat","target":"dog","src":1,"tgt":2}]'
            )
            for i, color in [(1, "red"), (2, "blue")]:
                Image.new("RGB", (224, 224), color).save(root / f"{i}.png")
            generate.return_value = Image.new("RGB", (224, 224), (253, 0, 0)), []
            judge.return_value.predict.side_effect = [
                ["cat", "dog", "dog"],
                ["cat", "dog", "cat"],
                ["other", "dog", "dog"],
                ["cat", "dog", "cat"],
            ]
            folder = root / "trial"
            cfg = schemas.Study(
                count=1,
                methods=["FGSM"],
                judges=["intern", "qwen3_2b"],
                budgets=[4],
                defenses=["median"],
            )
            study.run(folder, cfg.model_dump())
            rows = json.loads((folder / "result.json").read_text())["rows"]
            self.assertEqual(generate.call_count, 1)
            self.assertEqual(len({r["sha256"] for r in rows}), 1)
            self.assertEqual(
                [r["status"] for r in rows], ["命中", "未命中", "基线不符", "未命中"]
            )


class SharedGeneration(unittest.TestCase):
    def test_prompt_variants(self):
        from experiments.prompts import swaps

        self.assertEqual(swaps("abc", 1), ["abc", "bac", "acb"])
        self.assertEqual(swaps("abc", 2), ["abc", "cba"])
        self.assertEqual(swaps("aab", 1), ["aab", "aba"])

    def test_same_image_preparation(self):
        import base64

        from api.jobs import normalize

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.png"
            Image.new("RGBA", (310, 180), "green").save(path)
            upload = normalize(base64.b64encode(path.read_bytes()), "sample.png")
            self.assertEqual(upload.size, (224, 224))
            self.assertEqual(upload.mode, "RGB")
            self.assertEqual(run.prepare(path).tobytes(), upload.tobytes())
