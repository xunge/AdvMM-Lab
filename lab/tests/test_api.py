"""Small deterministic tests, independent of production queue, CUDA and weights."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import app
from api import demos, jobs, schemas, studies, tasks
from core.settings import OFFICIAL
from fastapi.testclient import TestClient
from PIL import Image


class API(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        for name in ["DATA", "RUNS"]:
            p = patch.object(tasks, name, base / name)
            p.start()
            self.addCleanup(p.stop)
        inventory = patch(
            "api.resources.inventory",
            return_value={"methods": [{"name": m, "missing": []} for m in OFFICIAL]},
        )
        inventory.start()
        self.addCleanup(inventory.stop)
        tasks.init()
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
        with patch.object(demos, "STORE", tasks.DATA):
            (tasks.DATA / "stable-diffusion-v1-5").mkdir()
            (tasks.DATA / "stable-diffusion-v1-5/model_index.json").touch()
            key = self.c.post("/api/demos", json=payload).json()["id"]
        self.assertEqual(tasks.claim()["id"], key)
        d = tasks.DATA / "demos" / key
        (d / "worker.log").touch()
        (d / "control.png").touch()
        url = "/api/demos/" + key + "/files/"
        self.assertEqual(self.c.get(url + "control.png").status_code, 404)
        tasks.setstate(key, "done")
        self.assertEqual(self.c.get(url + "control.png").status_code, 200)
        self.assertEqual(self.c.get(url + "worker.log").status_code, 404)

    def test_shared_catalog(self):
        from collections import Counter

        from attacks.catalog import CATALOG, PAPERS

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
                    (schemas.Config, dict(source="cat", target="dog")),
                    (schemas.Study, dict(judges=["intern"], budgets=[8])),
                ]:
                    self.assertEqual(cfg(methods=[name], **params).methods, [name])
                    with self.assertRaises(ValueError):
                        cfg(methods=[name, name], **params)
                    with self.assertRaises(ValueError):
                        cfg(methods=["AnyAttack-mini"], backbone="B16", **params)

    def test_seed_modes(self):
        from attacks.generation import sample_seed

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
            patch("api.studies.corpus", return_value=[]),
            patch(
                "api.resources.inventory",
                return_value={"judges": [dict(id="intern", ready=True)]},
            ),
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
            self.assertIsNone(tasks.claim())

    def test_corpus_access(self):
        self.assertTrue(
            {"cifar10", "imagenette", "fashion_mnist", "cifar100"}
            <= self.c.get("/api/datasets").json().keys()
        )
        self.assertEqual(self.c.get("/api/corpus?dataset=invalid").status_code, 404)
        self.assertEqual(self.c.get("/api/corpus/1.png?dataset=invalid").status_code, 404)
        with patch.object(studies, "corpus_dir", return_value=tasks.DATA):
            (tasks.DATA / "pairs.json").write_text('[{"src":1,"tgt":2}]')
            for n in [1, 3]:
                Image.new("RGB", (10, 10)).save(tasks.DATA / f"{n}.png")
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
        self.assertEqual((tasks.DATA / "remote-password").stat().st_mode & 0o777, 0o600)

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
            self.assertEqual(jobs.info(new)[name], value)

    def test_order_cancel_retry(self):
        first, second = self.enqueue(), self.enqueue()
        self.assertEqual(tasks.claim()["id"], first)
        self.assertEqual(
            self.c.post("/api/jobs/" + second + "/cancel", json={}).status_code, 200
        )
        self.assertIsNone(tasks.claim())
        self.assertEqual(
            self.c.post("/api/jobs/" + first + "/cancel", json={}).status_code, 200
        )
        tasks.setstate(first, "failed")
        self.assertEqual(jobs.info(first)["state"], "cancelled")
        retry = self.c.post("/api/jobs/" + first + "/retry", json={}).json()["id"]
        self.assertNotEqual(first, retry)
        self.assertEqual(tasks.claim()["id"], retry)
        tasks.init()
        self.assertEqual(jobs.info(retry)["state"], "interrupted")

    def test_log_progress(self):
        key = self.enqueue()
        tasks.claim()
        d = tasks.RUNS / key
        d.mkdir()
        (d / "result.json").write_text(json.dumps({"status": "生成 FOA-Attack"}))
        (d / "FOA-Attack.log").write_text("Attack progress: 15%| 45/300 [00:33<01:36]")
        self.assertEqual(jobs.info(key)["progress"]["current"], 45)

    def test_review_bound_to_output(self):
        key = self.enqueue()
        path = tasks.RUNS / key
        path.mkdir()
        artifact = path / "result.json"
        artifact.write_text(json.dumps(dict(rows=[dict(method="AnyAttack", sha256="a" * 64)])))
        original = artifact.read_bytes()
        url = "/api/jobs/" + key + "/review"
        body = dict(method="AnyAttack", digest="b" * 64, visibility="明显")
        self.assertEqual(self.c.post(url, json=body).status_code, 409)
        body["digest"] = "a" * 64
        self.assertEqual(self.c.post(url, json=body).status_code, 200)
        self.assertEqual(jobs.info(key)["rows"][0]["visibility"], "明显")
        self.assertIn(key, self.c.get("/api/reviews.csv").text)
        self.assertEqual(artifact.read_bytes(), original)

    def test_artifact_rules(self):
        key = self.enqueue()
        root = tasks.RUNS / key
        root.mkdir()
        (root / "result.json").write_text('{"rows":[]}')
        self.assertEqual(self.c.get("/api/jobs/" + key + "/files/result.json").status_code, 200)
        for f in ["worker.log", "app.py", "other.png"]:
            self.assertEqual(self.c.get("/api/jobs/" + key + "/files/" + f).status_code, 404)

    def test_queue_archived(self):
        key = self.enqueue()
        result = tasks.RUNS / key
        result.mkdir()
        (result / "result.json").write_text('{"rows":[{"trace":[1,2]}]}')
        self.assertNotIn("trace", self.c.get("/api/jobs").json()[0]["rows"][0])
        self.assertEqual(self.c.get("/api/jobs/" + key).json()["rows"][0]["trace"], [1, 2])

    def test_unpublished_task_cleanup(self):
        key = "d-" + "a" * 32
        with patch("api.tasks.db", side_effect=RuntimeError("offline")):
            with self.assertRaises(RuntimeError):
                tasks.submit(key, {"kind": "demo"})
        self.assertFalse((tasks.DATA / "demos" / key).exists())
        self.assertIsNone(tasks.claim())

    def test_frontend_assets(self):
        import re

        html = self.c.get("/").text
        assets = re.findall(r'(?:src|href)="(/[^"]+\.(?:css|js))"', html)
        self.assertTrue(assets)
        for url in assets:
            with self.subTest(url=url):
                self.assertEqual(self.c.get(url).status_code, 200)
