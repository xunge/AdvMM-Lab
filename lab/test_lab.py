"""Small deterministic tests, independent of production queue, CUDA and weights."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import app
import run
from batch import summary
from fastapi.testclient import TestClient
from PIL import Image
from report import report
from settings import OFFICIAL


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
            patch("generation.generate", side_effect=FileNotFoundError("missing")),
            patch("run.Judge") as judge,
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
            patch("generation.generate", side_effect=excessive),
            patch("run.Judge") as judge,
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
        from engines import baseline
        from settings import TRANSFER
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

        from study import generate_block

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
        from study import generate_block

        cfg = app.Study(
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
        from settings import EXTRA, TRANSFER

        for model in EXTRA:
            cfg = app.Config(
                source="cat", target="dog", judge_id=model, question="english", methods=TRANSFER
            )
            self.assertEqual(cfg.judge_id, model)


class Robustness(unittest.TestCase):
    def test_transforms(self):
        from study import defend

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
        import study

        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(study, "DATASET", Path(d)),
            patch("study.Vision"),
            patch("study.Judge"),
            patch("study.distance", return_value=0.12),
            patch("generation.baseline") as generate,
            patch("study.predict") as predict,
        ):
            root = Path(d)
            (root / "pairs.json").write_text(
                '[{"id":1,"source":"cat","target":"dog","src":1,"tgt":2}]'
            )
            for i, color in [(1, "red"), (2, "blue")]:
                Image.new("RGB", (224, 224), color).save(root / f"{i}.png")
            generate.return_value = Image.new("RGB", (224, 224), (253, 0, 0)), []
            predict.side_effect = [
                ["cat", "dog", "dog"],
                ["cat", "dog", "cat"],
                ["other", "dog", "dog"],
                ["cat", "dog", "cat"],
            ]
            folder = root / "trial"
            cfg = app.Study(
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


class API(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        for name in ["DATA", "RUNS"]:
            p = patch.object(app, name, base / name)
            p.start()
            self.addCleanup(p.stop)
        inventory = patch(
            "app.inventory",
            return_value={"methods": [{"name": m, "missing": []} for m in OFFICIAL]},
        )
        inventory.start()
        self.addCleanup(inventory.stop)
        app.init()
        self.c = TestClient(app.app, base_url="http://localhost", client=("127.0.0.1", 50000))
        self.addCleanup(self.c.close)
        self.payload = {"source": "猫", "target": "狗", "methods": OFFICIAL}

    def enqueue(self):
        r = self.c.post("/api/jobs", json=self.payload)
        self.assertEqual(r.status_code, 202)
        return r.json()["id"]

    def test_demo_queue(self):
        payload = dict(
            direction="caption", example=0, method="FOA-Attack", steps=3, eps=8, seed=42
        )
        for invalid in [
            dict(example=6),
            dict(eps=33),
            dict(method="other"),
            dict(cfg=9),
            dict(steps=0),
        ]:
            self.assertEqual(self.c.post("/api/demos", json=payload | invalid).status_code, 422)
        key = self.c.post("/api/demos", json=payload).json()["id"]
        url = "/api/demos/" + key
        self.assertEqual(self.c.get(url).json()["config"]["eps"], 8)
        self.assertEqual(self.c.get("/api/jobs").json(), [])
        self.assertEqual(self.c.get("/api/studies").json(), [])
        self.assertEqual(self.c.get("/api/demos").json()[0]["state"], "queued")
        self.assertEqual(self.c.post("/api/jobs/" + key + "/cancel").status_code, 200)
        self.assertEqual(self.c.get(url).json()["state"], "cancelled")

    def test_demo_files(self):
        payload = dict(direction="prompt", example=5, steps=10, gap=2, cfg=6)
        for invalid in [dict(gap=4), dict(cfg=20), dict(selection="unknown"), dict(steps=51)]:
            self.assertEqual(self.c.post("/api/demos", json=payload | invalid).status_code, 422)
        with patch.object(app, "STORE", app.DATA):
            (app.DATA / "stable-diffusion-v1-5").mkdir()
            (app.DATA / "stable-diffusion-v1-5/model_index.json").touch()
            key = self.c.post("/api/demos", json=payload).json()["id"]
        self.assertEqual(app.claim()["id"], key)
        d = app.DATA / "demos" / key
        (d / "worker.log").touch()
        (d / "control.png").touch()
        url = "/api/demos/" + key + "/files/"
        self.assertEqual(self.c.get(url + "control.png").status_code, 404)
        app.setstate(key, "done")
        self.assertEqual(self.c.get(url + "control.png").status_code, 200)
        self.assertEqual(self.c.get(url + "worker.log").status_code, 404)

    def test_shared_catalog(self):
        from collections import Counter

        from catalog import CATALOG, PAPERS

        self.assertEqual(
            Counter(m["group"] for m in CATALOG.values()),
            {
                "多模态对抗攻击方法": 9,
                "传统梯度攻击方法": 7,
                "消融实验方法": 3,
                "随机扰动对照": 1,
            },
        )
        self.assertEqual(
            len({m["paper"] for m in CATALOG.values() if m["group"] == "多模态对抗攻击方法"}), 6
        )
        self.assertTrue(all(m["implementation"] for m in CATALOG.values()))
        self.assertEqual(
            {m["paper"] for m in CATALOG.values() if m["paper"]} | {"CSR", "TTC"}, set(PAPERS)
        )
        for name, spec in CATALOG.items():
            with self.subTest(name=name):
                self.assertTrue(spec["description"] and spec["scope"] and spec["datasets"])
                for cfg, params in [
                    (app.Config, dict(source="cat", target="dog")),
                    (app.Study, dict(judges=["intern"], budgets=[8])),
                ]:
                    self.assertEqual(cfg(methods=[name], **params).methods, [name])
                    with self.assertRaises(ValueError):
                        cfg(methods=[name, name], **params)
                    with self.assertRaises(ValueError):
                        cfg(methods=["AnyAttack-mini"], backbone="B16", **params)

    def test_seed_modes(self):
        from generation import sample_seed

        self.assertEqual(sample_seed(dict(seed=23), dict(id=1)), 23)
        self.assertEqual(sample_seed(dict(seed=23, seed_origin=0), dict(id=1)), 24)
        self.assertEqual(sample_seed(dict(seed=23), dict(id=2)), 24)

    def test_study_validation(self):
        settings = dict(methods=["PGD"], judges=["intern"], budgets=[4, 8])
        for extra in [
            dict(count=0),
            dict(dataset="../invalid"),
            dict(methods=["../bad"]),
            dict(judges=["unlisted"]),
            dict(budgets=[4, 4]),
            dict(budgets=[33]),
            dict(defenses=["raw"]),
        ]:
            self.assertEqual(
                self.c.post("/api/studies", json={**settings, **extra}).status_code, 422
            )

    def test_study_queue_isolation(self):
        with (
            patch("app.corpus", return_value=[]),
            patch("app.inventory", return_value={"judges": [dict(id="intern", ready=True)]}),
        ):
            r = self.c.post(
                "/api/studies", json=dict(methods=["FGSM"], judges=["intern"], budgets=[4])
            )
            self.assertEqual(r.status_code, 202)
            key = r.json()["id"]
            self.assertEqual(self.c.get("/api/studies").json()[0]["state"], "queued")
            self.assertEqual(self.c.get("/api/jobs").json(), [])
            self.assertEqual(
                self.c.get(f"/api/studies/{key}/files/worker.log").status_code, 404
            )
            self.assertEqual(self.c.post(f"/api/jobs/{key}/cancel").status_code, 200)
            self.assertEqual(self.c.get(f"/api/studies/{key}").json()["state"], "cancelled")
            self.assertIsNone(app.claim())

    def test_corpus_access(self):
        self.assertTrue(
            {"cifar10", "imagenette", "fashion_mnist", "cifar100"}
            <= self.c.get("/api/datasets").json().keys()
        )
        self.assertEqual(self.c.get("/api/corpus?dataset=invalid").status_code, 404)
        self.assertEqual(self.c.get("/api/corpus/1.png?dataset=invalid").status_code, 404)
        with patch.object(app, "CORPUS", app.DATA):
            (app.DATA / "pairs.json").write_text('[{"src":1,"tgt":2}]')
            for n in [1, 3]:
                Image.new("RGB", (10, 10)).save(app.DATA / f"{n}.png")
            self.assertEqual(self.c.get("/api/corpus/1.png").status_code, 200)
            self.assertEqual(self.c.get("/api/corpus/3.png").status_code, 404)

    def test_upload(self):
        self.assertEqual(self.c.get("/").status_code, 200)
        self.assertEqual(self.c.get("/api/jobs").json(), [])
        for invalid in [
            {"source": "狗"},
            {"eps": 65},
            {"src": "XXXX"},
            {"methods": ["other"]},
            {"methods": []},
        ]:
            self.assertGreaterEqual(
                self.c.post("/api/jobs", json={**self.payload, **invalid}).status_code,
                400,
            )
        self.assertEqual(
            self.c.post(
                "/api/jobs",
                json=self.payload,
                headers={"Origin": "https://example.org"},
            ).status_code,
            403,
        )

    def test_remote_auth(self):
        app.app.state.auth = app.credential()
        for hostname in (app.DOMAIN, "10.244.179.226"):
            headers = {"Host": hostname + ":8765"}
            self.assertEqual(self.c.get("/api/jobs", headers=headers).status_code, 401)
            headers["Authorization"] = app.app.state.auth.decode()
            self.assertEqual(self.c.get("/api/jobs", headers=headers).status_code, 200)
            headers["Origin"] = "http://" + headers["Host"]
            self.assertEqual(
                self.c.post("/api/jobs", headers=headers, json=self.payload).status_code, 202
            )
        self.assertEqual((app.DATA / "remote-password").stat().st_mode & 0o777, 0o600)

    def test_tuning(self):
        for invalid in [
            dict(alpha=0),
            dict(decay=2),
            dict(clusters=48),
            dict(tokens=100),
            dict(seed=-1),
            dict(backbone="../"),
            dict(judge_id="other"),
        ]:
            self.assertEqual(
                self.c.post("/api/jobs", json={**self.payload, **invalid}).status_code, 422
            )
        config = dict(judge_id="qwen3", alpha=1.5, seed=42, question="object", tokens=20)
        key = self.c.post("/api/jobs", json={**self.payload, **config}).json()["id"]
        new = self.c.post(f"/api/jobs/{key}/retry").json()["id"]
        for name, value in config.items():
            self.assertEqual(app.info(new)[name], value)

    def test_order_cancel_retry(self):
        first, second = self.enqueue(), self.enqueue()
        self.assertEqual(app.claim()["id"], first)
        self.assertEqual(
            self.c.post("/api/jobs/" + second + "/cancel", json={}).status_code, 200
        )
        self.assertIsNone(app.claim())
        self.assertEqual(
            self.c.post("/api/jobs/" + first + "/cancel", json={}).status_code, 200
        )
        app.setstate(first, "failed")
        self.assertEqual(app.info(first)["state"], "cancelled")
        retry = self.c.post("/api/jobs/" + first + "/retry", json={}).json()["id"]
        self.assertNotEqual(first, retry)
        self.assertEqual(app.claim()["id"], retry)
        app.init()
        self.assertEqual(app.info(retry)["state"], "interrupted")

    def test_log_progress(self):
        key = self.enqueue()
        app.claim()
        d = app.RUNS / key
        d.mkdir()
        (d / "result.json").write_text(json.dumps({"status": "生成 FOA-Attack"}))
        (d / "FOA-Attack.log").write_text("Attack progress: 15%| 45/300 [00:33<01:36]")
        self.assertEqual(app.info(key)["progress"]["current"], 45)

    def test_review_bound_to_output(self):
        key = self.enqueue()
        path = app.RUNS / key
        path.mkdir()
        artifact = path / "result.json"
        artifact.write_text(json.dumps(dict(rows=[dict(method="AnyAttack", sha256="a" * 64)])))
        original = artifact.read_bytes()
        url = "/api/jobs/" + key + "/review"
        body = dict(method="AnyAttack", digest="b" * 64, visibility="明显")
        self.assertEqual(self.c.post(url, json=body).status_code, 409)
        body["digest"] = "a" * 64
        self.assertEqual(self.c.post(url, json=body).status_code, 200)
        self.assertEqual(app.info(key)["rows"][0]["visibility"], "明显")
        self.assertIn(key, self.c.get("/api/reviews.csv").text)
        self.assertEqual(artifact.read_bytes(), original)

    def test_artifact_rules(self):
        key = self.enqueue()
        root = app.RUNS / key
        root.mkdir()
        (root / "result.json").write_text('{"rows":[]}')
        self.assertEqual(self.c.get("/api/jobs/" + key + "/files/result.json").status_code, 200)
        for f in ["worker.log", "app.py", "other.png"]:
            self.assertEqual(self.c.get("/api/jobs/" + key + "/files/" + f).status_code, 404)

    def test_queue_archived(self):
        key = self.enqueue()
        result = app.RUNS / key
        result.mkdir()
        (result / "result.json").write_text('{"rows":[{"trace":[1,2]}]}')
        self.assertNotIn("trace", self.c.get("/api/jobs").json()[0]["rows"][0])
        self.assertEqual(self.c.get("/api/jobs/" + key).json()["rows"][0]["trace"], [1, 2])


if __name__ == "__main__":
    unittest.main()
