"""Local, single-worker FastAPI platform. The request handler never loads the models."""

import base64
import csv
import io
import json
import os
import re
import secrets
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Literal

from catalog import CATALOG, reference
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel, Field, model_validator
from settings import (
    ANY,
    B16,
    B32,
    CORPORA,
    DEFENSES,
    DINO,
    EXTRA,
    JUDGES,
    LAION,
    METHODS,
    MINI,
    OFFICIAL,
    OPENAI,
    PROJECT,
    Q3_LIB,
    QWEN,
    QWEN3,
    REPOS,
    ROOT,
    STORE,
    UPSTREAM,
    corpus_dir,
)
from starlette.middleware.trustedhost import TrustedHostMiddleware

DATA = Path(os.getenv("VL_DATA", PROJECT / "data")).resolve()
RUNS = Path(os.getenv("VL_RUNS", ROOT / "runs")).resolve()
DOMAIN = "jiang6000_8.xungejiang.com"
LOCAL_HOSTS = ["127.0.0.1", "localhost"]


def credential():
    path = DATA / "remote-password"
    if not path.exists():
        with open(path, "x", opener=lambda path, flags: os.open(path, flags, 0o600)) as f:
            f.write(secrets.token_urlsafe(24) + "\n")
    password = path.read_text().strip()
    if len(password) < 16:
        raise RuntimeError("远程访问密码过短")
    return b"Basic " + base64.b64encode(("jiang:" + password).encode())


FILES = re.compile(
    r"(?:[A-Za-z0-9_-]+\.png|(?:result|defenses)\.json|results\.csv|report\.html)"
)


def check_id(v):
    if not re.fullmatch(r"[0-9a-f-]{12,40}", v):
        raise HTTPException(404, "无效任务")
    return v


def inventory():
    files = {
        "Qwen2.5-VL-3B-Instruct": [
            QWEN / "config.json",
            QWEN / "model.safetensors.index.json",
            *list(QWEN / f"model-0000{i}-of-00002.safetensors" for i in (1, 2)),
        ],
        "CLIP B/16": [B16 / "pytorch_model.bin"],
        "CLIP B/32": [B32 / "pytorch_model.bin"],
        "LAION g/14": [LAION / "model.safetensors"],
        "OpenAI CLIP": [OPENAI],
        "AnyAttack COCO": [ANY],
        "mini": [MINI],
        "DINOv2 Base": [
            DINO / name
            for name in ("config.json", "model.safetensors", "preprocessor_config.json")
        ],
    }
    files[QWEN3.name] = [
        QWEN3 / name
        for name in [
            "config.json",
            "tokenizer.json",
            "preprocessor_config.json",
            "model.safetensors.index.json",
        ]
        + [f"model-{i:05}-of-00014.safetensors" for i in range(1, 15)]
    ]
    for k, spec in EXTRA.items():
        files[JUDGES[k].name] = [JUDGES[k] / name for name in spec["files"]]
    models = [
        dict(
            name=name,
            path=str(paths[0].parent if paths[0].suffix == ".json" else paths[0]),
            ready=all(p.is_file() for p in paths),
            size=sum(p.stat().st_size for p in paths if p.is_file()),
        )
        for name, paths in files.items()
    ]
    for k, spec in EXTRA.items():
        entry = next(m for m in models if m["name"] == JUDGES[k].name)
        entry["path"] = str(JUDGES[k])
        entry["ready"] = entry["ready"] and all(
            (JUDGES[k] / name).stat().st_size == size
            for name, (size, _) in spec["files"].items()
        )
    available = [m["ready"] for m in models]
    req = {
        "M-Attack": [1, 2, 3],
        "FOA-Attack": [1, 2, 3],
        "AnyAttack": [4, 5],
        "AnyAttack-mini": [2, 6],
        "IAU-FOA-2": [1, 2],
        "IAU-FOA": [1, 2, 3, 7],
        "MPCAttack": [1, 2, 3, 7],
        "V-Attack": [1, 2, 3],
    }
    methods = []
    for m in METHODS:
        ids = req.get(m, [])
        missing = [models[i]["name"] for i in ids if not available[i]]
        if m in OFFICIAL or m in ("MPCAttack", "V-Attack"):
            for repo in [m, "kmeans_pytorch"] if m in ("FOA-Attack", "MPCAttack") else [m]:
                if not (UPSTREAM / repo / ".git").exists():
                    missing.append(repo)
        if m in ("IAU-FOA", "MPCAttack"):
            if not next(
                item["ready"] for item in models if item["name"] == JUDGES["intern"].name
            ):
                missing.append("InternVL3-1B")
        if m in ("IAU-FOA-2", "IAU-FOA"):
            if not (UPSTREAM / "kmeans_pytorch" / ".git").exists() or any(
                not (UPSTREAM / "IAU-FOA" / line.split()[1]).is_file()
                for line in (PROJECT / "docs/iau.sha256").read_text().splitlines()
            ):
                missing.append("IAU-FOA / kmeans_pytorch")
        methods.append(
            dict(**CATALOG[m], missing=missing, revision=REPOS.get(m, ("", None))[1])
        )
    judges = [
        dict(
            id=k,
            name=v.name,
            ready=available[0]
            if k == "qwen25"
            else next(m["ready"] for m in models if m["name"] == v.name)
            and all(
                (Q3_LIB / x / "__init__.py").exists()
                for x in ["transformers", "tokenizers", "accelerate", "psutil"]
            ),
        )
        for k, v in JUDGES.items()
    ]
    return dict(
        models=models,
        methods=methods,
        judges=judges,
        defense_papers=[reference(x) for x in ("CSR", "TTC")],
    )


@contextmanager
def db():
    con = sqlite3.connect(DATA / "queue.sqlite", timeout=10)
    con.row_factory = sqlite3.Row
    try:
        with con:
            yield con
    finally:
        con.close()


def init():
    DATA.mkdir(exist_ok=True, parents=True)
    RUNS.mkdir(exist_ok=True, parents=True)
    with db() as c:
        c.execute(
            "CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY,state TEXT,config TEXT,created REAL)"
        )
        c.execute(
            "CREATE TABLE IF NOT EXISTS reviews(job TEXT, method TEXT, digest TEXT, visibility TEXT,updated REAL, PRIMARY KEY(job,method,digest))"
        )
        c.execute("UPDATE jobs SET state='interrupted' WHERE state IN ('running','stopping')")


class GenerationConfig(BaseModel):
    methods: list[str] = Field(min_length=1, max_length=len(METHODS))
    backbone: Literal["B16", "B32"] = "B32"
    alpha: float = Field(1, ge=0.1, le=16)
    decay: float = Field(1, ge=0, le=1)
    clusters: int = Field(6, ge=2, le=32)
    seed: int = Field(2023, ge=0, le=2147483647)

    @model_validator(mode="after")
    def validate_methods(self):
        if len(set(self.methods)) != len(self.methods) or not set(self.methods) <= set(METHODS):
            raise ValueError("不支持或重复的生成方法")
        if "AnyAttack-mini" in self.methods and self.backbone != "B32":
            raise ValueError("mini 权重仅适配 B/32")
        return self


class Config(GenerationConfig):
    source: str = Field(pattern=r"^[一-龥A-Za-z]{1,12}$")
    target: str = Field(pattern=r"^[一-龥A-Za-z]{1,12}$")
    eps: int = Field(16, ge=1, le=32)
    steps: int = Field(300, ge=1, le=300)
    judge_id: str = "qwen25"
    tokens: int = Field(12, ge=2, le=64)
    question: Literal["animal", "object", "english"] = "animal"
    src: str = ""
    tgt: str = ""

    @model_validator(mode="after")
    def valid(self):
        if (
            self.judge_id not in JUDGES
            or (self.question == "english" and not (self.source + self.target).isascii())
            or self.source.casefold() == self.target.casefold()
        ):
            raise ValueError("检查方法与类别")
        return self


def normalize(value, name):
    try:
        path = (
            io.BytesIO(base64.b64decode(value, validate=True))
            if value
            else ROOT / "samples" / name
        )
        with Image.open(path, formats=["PNG", "JPEG"]) as im:
            if im.width * im.height > 16000000:
                raise ValueError()
            return ImageOps.fit(
                ImageOps.exif_transpose(im).convert("RGB"),
                (224, 224),
                Image.Resampling.LANCZOS,
            )
    except Exception as e:
        raise HTTPException(400, "请使用 1600 万像素以内的 JPG 或 PNG") from e


def check_generators(cfg, inv):
    if any(CATALOG[m]["clip"] for m in cfg.methods) and inv.get("models"):
        if not inv["models"][1 if cfg.backbone == "B16" else 2]["ready"]:
            raise HTTPException(409, "所选 CLIP 权重缺失")
    for m in inv.get("methods", []):
        if m["name"] in cfg.methods and m["missing"]:
            raise HTTPException(409, "缺少文件 " + ", ".join(m["missing"]))


def enqueue(cfg, images):
    inv = inventory()
    if "judges" in inv and not any(
        j["id"] == cfg.judge_id and j["ready"] for j in inv["judges"]
    ):
        raise HTTPException(409, "评估模型或独立依赖未就绪")
    check_generators(cfg, inv)
    if images[0].tobytes() == images[1].tobytes():
        raise HTTPException(400, "原图与目标图相同")
    key = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:10]
    path = DATA / key
    path.mkdir()
    try:
        for im, name in zip(images, ["source", "target"]):
            im.save(path / (name + ".png"))
        with db() as c:
            c.execute(
                "insert into jobs values(?,?,?,?)",
                (
                    key,
                    "queued",
                    cfg.model_dump_json(exclude={"src", "tgt"}),
                    time.time(),
                ),
            )
    except Exception:
        shutil.rmtree(path)
        raise
    return {"id": key}


def claim():
    with db() as c:
        c.execute("begin immediate")
        row = c.execute(
            "select * from jobs where state='queued' order by created limit 1"
        ).fetchone()
        if row:
            c.execute("update jobs set state='running' where id=?", (row["id"],))
        return row


def setstate(key, state):
    with db() as c:
        c.execute(
            "update jobs set state=case when state='stopping' then 'cancelled' else ? end where id=?",
            (state, key),
        )


def worker(stop):
    while not stop.wait(0.35):
        row = claim()
        if not row:
            continue
        key = row["id"]
        cfg = json.loads(row["config"])
        d = DATA / key
        is_study = cfg.get("kind") == "study"
        is_demo = cfg.get("kind") == "demo"
        if is_demo:
            d = DATA / "demos" / key
            cmd = [sys.executable, str(ROOT / "demo.py"), str(d), row["config"]]
        elif is_study:
            d = DATA / "studies" / key
            cmd = [sys.executable, str(ROOT / "study.py"), str(d), row["config"]]
        else:
            cmd = [
                sys.executable,
                str(ROOT / "run.py"),
                "--folder",
                str(RUNS / key),
                "--src",
                str(d / "source.png"),
                "--tgt",
                str(d / "target.png"),
                "--source",
                cfg["source"],
                "--target",
                cfg["target"],
                "--eps",
                str(cfg["eps"]),
                "--steps",
                str(cfg["steps"]),
                "--methods",
                *cfg["methods"],
            ]
            for keyname in (
                "judge_id",
                "backbone",
                "alpha",
                "decay",
                "clusters",
                "seed",
                "tokens",
                "question",
            ):
                if keyname in cfg:
                    cmd.extend(["--" + keyname, str(cfg[keyname])])
        env = os.environ.copy()
        if is_study or cfg.get("judge_id", "qwen25") != "qwen25":
            env["PYTHONPATH"] = str(Q3_LIB)
        with (d / "worker.log").open("w") as log:
            try:
                p = subprocess.Popen(
                    cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
                )
                while p.poll() is None:
                    with db() as c:
                        state = c.execute(
                            "select state from jobs where id=?", (key,)
                        ).fetchone()[0]
                    if stop.wait(0.4) or state == "stopping":
                        try:
                            os.killpg(p.pid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                        try:
                            p.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            os.killpg(p.pid, signal.SIGKILL)
                            p.wait()
                        break
                result = (d if is_study or is_demo else RUNS / key) / "result.json"
                info = json.loads(result.read_text()) if result.exists() else {}
                state = "failed" if p.returncode or info.get("status") == "任务失败" else "done"
                setstate(key, "interrupted" if stop.is_set() else state)
            except Exception as ex:
                print(ex, file=log)
                setstate(key, "failed")


@asynccontextmanager
async def lifespan(app):
    import fcntl

    DATA.mkdir(parents=True, exist_ok=True)
    with (DATA / "worker.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        init()
        app.state.auth = credential()
        stop = threading.Event()
        thread = threading.Thread(target=worker, args=(stop,), daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join(timeout=15)


app = FastAPI(title="VL Lab", lifespan=lifespan)
app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=LOCAL_HOSTS + [DOMAIN, "10.244.179.226", "10.10.10.103"],
)


@app.middleware("http")
async def local(request: Request, call_next):
    local_client = (
        request.client
        and request.client.host in LOCAL_HOSTS + ["::1"]
        and request.url.hostname in LOCAL_HOSTS
    )
    if not local_client and not secrets.compare_digest(
        request.headers.get("authorization", "").encode(), request.app.state.auth
    ):
        return Response(status_code=401, headers={"WWW-Authenticate": 'Basic realm="VL Lab"'})
    if request.method == "POST":
        if request.headers.get("origin") not in (
            None,
            str(request.base_url).rstrip("/"),
        ):
            return JSONResponse({"detail": "仅接受同源请求"}, 403)
        if (
            not request.headers.get("content-length", "0").isdigit()
            or int(request.headers.get("content-length", "0")) > 24000000
            or "transfer-encoding" in request.headers
        ):
            return JSONResponse({"detail": "请求过大"}, 413)
    return await call_next(request)


class DemoBase(BaseModel, extra="forbid"):
    example: int = Field(ge=0, le=5)
    seed: int = Field(default=2023, ge=0, le=2147483647)


class CaptionDemo(DemoBase):
    direction: Literal["caption"]
    method: Literal["FOA-Attack", "AnyAttack", "IAU-FOA-2", "MPC-CLIP", "M-Attack", "MI-FGSM"]
    eps: int = Field(default=16, ge=1, le=32)
    steps: int = Field(default=20, ge=1, le=300)
    alpha: float = Field(default=1, ge=0.1, le=16)
    backbone: Literal["B16", "B32"] = "B32"
    decay: float = Field(default=1, ge=0, le=1)


class PromptDemo(DemoBase):
    direction: Literal["prompt"]
    steps: int = Field(default=25, ge=5, le=50)
    cfg: float = Field(default=7.5, ge=1, le=15)
    gap: int = Field(default=1, ge=1, le=3)
    selection: Literal["min", "max"] = "min"


@app.post("/api/demos", status_code=202)
def submit_demo(cfg: CaptionDemo | PromptDemo):
    if isinstance(cfg, CaptionDemo):
        check_generators(
            GenerationConfig(methods=[cfg.method], backbone=cfg.backbone), inventory()
        )
    elif not (STORE / "stable-diffusion-v1-5/model_index.json").is_file():
        raise HTTPException(409, "缺少 Stable Diffusion 1.5")
    key = "d-" + uuid.uuid4().hex
    (DATA / "demos" / key).mkdir(parents=True)
    with db() as c:
        c.execute(
            "insert into jobs values(?,?,?,?)",
            (key, "queued", json.dumps(dict(kind="demo", **cfg.model_dump())), time.time()),
        )
    return {"id": key}


@app.get("/api/demos")
def demos():
    with db() as c:
        return [
            dict(
                id=r["id"],
                state=r["state"],
                created=r["created"],
                config=json.loads(r["config"]),
            )
            for r in c.execute(
                "select * from jobs where id like 'd-%' order by created desc limit 100"
            )
        ]


@app.get("/api/demos/{key}")
def demo_detail(key: str):
    with db() as c:
        row = c.execute(
            "select * from jobs where id=? and id like 'd-%'", (check_id(key),)
        ).fetchone()
    if not row:
        raise HTTPException(404)
    file = DATA / "demos" / key / "result.json"
    data = (
        json.loads(file.read_text())
        if file.is_file()
        else dict(config=json.loads(row["config"]))
    )
    return dict(**data, state=row["state"], id=key)


@app.get("/api/demos/{key}/files/{file}")
def demo_file(key: str, file: str):
    path = DATA / "demos" / check_id(key) / file
    if (
        file not in ("control.png", "changed.png", "result.json")
        or not path.is_file()
        or path.is_symlink()
        or demo_detail(key)["state"] != "done"
    ):
        raise HTTPException(404)
    return FileResponse(path, filename=file if file == "result.json" else None)


@app.get("/api/methods")
def method_catalog():
    inv = inventory()
    return dict(methods=inv["methods"], defense_papers=inv["defense_papers"])


@app.get("/api/models")
def models():
    result = inventory()
    try:
        result["gpu"] = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            timeout=4,
            text=True,
        ).splitlines()
    except (OSError, subprocess.SubprocessError):
        result["gpu"] = []
    result["device"] = os.getenv("CUDA_VISIBLE_DEVICES", "0")
    return result


def info(key):
    if key.startswith("d-"):
        raise HTTPException(404)
    check_id(key)
    with db() as c:
        row = c.execute("select * from jobs where id=?", (key,)).fetchone()
        judgments = {
            (r["method"], r["digest"]): r["visibility"]
            for r in c.execute("SELECT * FROM reviews WHERE job=?", (key,))
        }
    file = RUNS / key / "result.json"
    if not row and not file.exists():
        raise HTTPException(404, "记录不存在")
    data = json.loads(file.read_text()) if file.exists() else json.loads(row["config"])
    for sample in data.get("rows", []):
        if "sha256" in sample:
            sample["visibility"] = judgments.get((sample["method"], sample["sha256"]), "待复核")
    data.update(id=key, state=row["state"] if row else "archived")
    data["artifacts"] = [f.name for f in file.parent.glob("*") if FILES.fullmatch(f.name)]
    if data["state"] == "running":
        for m in ("M-Attack", "FOA-Attack"):
            log = file.parent / (m + ".log")
            if log.is_file() and data.get("status") == "生成 " + m:
                with log.open("rb") as f:
                    f.seek(max(0, log.stat().st_size - 8192))
                    steps = re.findall(rb"(\d+)/(\d+) \[", f.read())
                if steps:
                    idx, total = map(int, steps[-1])
                    data["progress"] = dict(current=idx, total=total, method=m)
    return data


@app.get("/api/jobs")
def jobs():
    with db() as c:
        ids = {
            r[0]
            for r in c.execute(
                "select id from jobs where id not like 'b-%' and id not like 'd-%'"
            )
        }
    ids.update(
        f.parent.name
        for f in RUNS.glob("*/result.json")
        if re.fullmatch(r"[0-9a-f-]{12,40}", f.parent.name)
    )
    result = []
    for key in sorted(ids, reverse=True):
        row = info(key)
        for r in row.get("rows", []):
            r.pop("trace", None)
        result.append(row)
    return result


@app.post("/api/jobs", status_code=202)
def submit(cfg: Config):
    return enqueue(cfg, [normalize(cfg.src, "cat.png"), normalize(cfg.tgt, "dog.png")])


@app.get("/api/jobs/{key}")
def detail(key: str):
    return info(key)


class Review(BaseModel):
    method: str
    digest: str = Field(pattern="^[a-f0-9]{64}$")
    visibility: Literal["待复核", "不明显", "明显", "不确定"]


@app.post("/api/jobs/{key}/review")
def review(key: str, body: Review):
    data = info(key)
    if not any(
        s.get("method") == body.method and s.get("sha256") == body.digest
        for s in data.get("rows", [])
    ):
        raise HTTPException(409, "当前图像与复核记录不匹配")
    with db() as c:
        c.execute(
            "INSERT OR REPLACE INTO reviews VALUES(?,?,?,?,?)",
            (key, body.method, body.digest, body.visibility, time.time()),
        )
    return {"visibility": body.visibility}


@app.get("/api/reviews.csv")
def reviews():
    data = io.StringIO()
    writer = csv.writer(data)
    writer.writerow(["job", "method", "sha256", "visibility", "updated_unix"])
    with db() as c:
        writer.writerows(c.execute("select * from reviews order by updated desc"))
    return Response(
        content=data.getvalue().encode("utf-8-sig"),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=reviews.csv"},
    )


@app.post("/api/jobs/{key}/cancel")
def cancel(key: str):
    with db() as c:
        q = c.execute(
            "update jobs set state=case state when 'queued' then 'cancelled' else 'stopping' end where id=? and state in ('queued','running')",
            (check_id(key),),
        )
        if not q.rowcount:
            raise HTTPException(409, "任务未在运行或排队")
    return {"id": key}


@app.post("/api/jobs/{key}/retry", status_code=202)
def retry(key: str):
    prev = info(key)
    if not set(prev.get("methods", [])) <= set(METHODS):
        raise HTTPException(409, "旧版配置需要重新选择算法")
    cfg = Config(**prev)
    base = DATA / key if (DATA / key).exists() else RUNS / key
    images = []
    for n in ("source", "target"):
        path = base / (n + ".png")
        if not path.exists():
            raise HTTPException(409, "缺少原始输入文件")
        with Image.open(path) as im:
            images.append(im.convert("RGB"))
    return enqueue(cfg, images)


@app.get("/api/jobs/{key}/files/{file}")
def artifact(key: str, file: str):
    f = RUNS / check_id(key) / file
    if not FILES.fullmatch(file) or not f.is_file() or not f.resolve().is_relative_to(RUNS):
        raise HTTPException(404)
    return FileResponse(f, filename=file if file.endswith((".csv", ".html", ".json")) else None)


CORPUS = PROJECT / "data/cifar100pairs"


class Study(GenerationConfig):
    seed_origin: Literal[0, 1] = 1
    dataset: str = "cifar10"
    count: Literal[1, 10, 25, 50, 100] = 10
    judges: list[str] = Field(min_length=1, max_length=5)
    budgets: list[int] = Field(min_length=1, max_length=6)
    defenses: list[str] = Field(default_factory=list, max_length=len(DEFENSES))
    steps: int = Field(10, ge=1, le=300)

    @model_validator(mode="after")
    def validate_grid(self):
        if self.dataset not in CORPORA:
            raise ValueError("未知测试集")
        for items, options in [
            (self.judges, JUDGES),
            (self.budgets, range(1, 33)),
            (self.defenses, DEFENSES),
        ]:
            if len(set(items)) != len(items) or not set(items) <= set(options):
                raise ValueError("不支持或重复的参数")
        return self


def corpus_root(dataset):
    if dataset not in CORPORA:
        raise HTTPException(404, "未知测试集")
    return CORPUS if dataset == "cifar10" else corpus_dir(dataset)


@app.get("/api/datasets")
def datasets():
    return {
        key: dict(
            name=s["name"],
            resolution=s["resolution"],
            labels=s["labels"],
            ready=(corpus_root(key) / "pairs.json").exists(),
        )
        for key, s in CORPORA.items()
    }


@app.get("/api/corpus")
def corpus(dataset: str = "cifar10"):
    path = corpus_root(dataset) / "pairs.json"
    if not path.exists():
        raise HTTPException(409, "请先运行 scripts/prepare_benchmark.py")
    return json.loads(path.read_text())


@app.get("/api/corpus/{index}.png")
def sample(index: int, dataset: str = "cifar10"):
    if index not in {r[k] for r in corpus(dataset) for k in ["src", "tgt"]}:
        raise HTTPException(404)
    return FileResponse(corpus_root(dataset) / f"{index}.png")


@app.post("/api/studies", status_code=202)
def start_study(cfg: Study):
    corpus(cfg.dataset)
    inv = inventory()
    check_generators(cfg, inv)
    if not set(cfg.judges) <= {j["id"] for j in inv["judges"] if j["ready"]}:
        raise HTTPException(409, "模型未就绪")
    key = "b-" + time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    (DATA / "studies" / key).mkdir(parents=True)
    with db() as c:
        c.execute(
            "insert into jobs values(?,?,?,?)",
            (key, "queued", json.dumps(dict(kind="study", **cfg.model_dump())), time.time()),
        )
    return {"id": key}


def read_study(key, detail=True):
    f = DATA / "studies" / check_id(key) / "result.json"
    with db() as c:
        r = c.execute("select * from jobs where id=? and id like 'b-%'", (key,)).fetchone()
    if not r and not f.exists():
        raise HTTPException(404)
    data = json.loads(f.read_text()) if f.exists() else dict(config=json.loads(r["config"]))
    state = (
        r["state"]
        if r
        else {"已结束": "done", "失败": "failed"}.get(data.get("status"), "running")
    )
    if not detail:
        data.pop("rows", None)
    return {**data, "state": state, "id": key}


@app.get("/api/studies")
def studies():
    with db() as c:
        keys = {r[0] for r in c.execute("select id from jobs where id like 'b-%'")}
    keys.update(f.parent.name for f in (DATA / "studies").glob("*/result.json"))
    return [
        read_study(k, False)
        for k in sorted(keys, key=lambda k: k.removeprefix("b-"), reverse=True)
    ]


@app.get("/api/studies/{key}")
def study(key: str):
    return read_study(key)


@app.get("/api/studies/{key}/files/{file}")
def study_file(key: str, file: str):
    path = DATA / "studies" / check_id(key) / file
    if not FILES.fullmatch(file) or not path.is_file() or path.is_symlink():
        raise HTTPException(404)
    return FileResponse(path, filename=None if file.endswith(".png") else file)


app.mount("/benchmark", StaticFiles(directory=PROJECT / "docs/benchmark", check_dir=False))
app.mount("/samples", StaticFiles(directory=ROOT / "samples"))
app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True))
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.getenv("VL_HOST", "0.0.0.0"), port=8765, proxy_headers=False)
