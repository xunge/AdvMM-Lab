"""Local, single-worker FastAPI platform. The request handler never loads the models."""

import base64
import csv
import io
import json
import os
import re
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

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel, Field, model_validator
from settings import (
    ANY,
    B16,
    B32,
    LAION,
    MINI,
    OFFICIAL,
    OPENAI,
    PROJECT,
    QWEN,
    REPOS,
    ROOT,
    UPSTREAM,
)
from starlette.middleware.trustedhost import TrustedHostMiddleware

DATA = Path(os.getenv("VL_DATA", PROJECT / "data")).resolve()
RUNS = Path(os.getenv("VL_RUNS", ROOT / "runs")).resolve()
METHODS = OFFICIAL + ["M-single", "FOA-single", "AnyAttack-mini"]
FILES = re.compile(r"(?:[A-Za-z0-9_-]+\.png|result\.json|results\.csv|report\.html)")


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
    }
    models = [
        dict(
            name=name,
            path=str(paths[0].parent if paths[0].suffix == ".json" else paths[0]),
            ready=all(p.is_file() for p in paths),
            size=sum(p.stat().st_size for p in paths if p.is_file()),
        )
        for name, paths in files.items()
    ]
    available = [m["ready"] for m in models]
    req = [[0, 1, 2, 3], [0, 1, 2, 3], [0, 4, 5], [0, 2], [0, 2], [0, 2, 6]]
    methods = []
    for m, ids in zip(METHODS, req):
        missing = [models[i]["name"] for i in ids if not available[i]]
        if m in OFFICIAL:
            for repo in [m, "kmeans_pytorch"] if m == "FOA-Attack" else [m]:
                if not (UPSTREAM / repo / ".git").exists():
                    missing.append(repo)
        methods.append(dict(name=m, missing=missing, revision=REPOS.get(m, ("", None))[1]))
    return dict(models=models, methods=methods)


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


class Config(BaseModel):
    source: str = Field(pattern=r"^[一-龥A-Za-z]{1,12}$")
    target: str = Field(pattern=r"^[一-龥A-Za-z]{1,12}$")
    eps: int = Field(16, ge=1, le=32)
    steps: int = Field(300, ge=1, le=300)
    methods: list[str] = Field(min_length=1, max_length=6)
    src: str = ""
    tgt: str = ""

    @model_validator(mode="after")
    def valid(self):
        if (
            self.source == self.target
            or len(set(self.methods)) != len(self.methods)
            or not set(self.methods) <= set(METHODS)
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


def enqueue(cfg, images):
    for m in inventory()["methods"]:
        if m["name"] in cfg.methods and m["missing"]:
            raise HTTPException(409, "缺少文件 " + ", ".join(m["missing"]))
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
        with (d / "worker.log").open("w") as log:
            try:
                p = subprocess.Popen(
                    cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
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
                result = RUNS / key / "result.json"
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
    TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"]
)


@app.middleware("http")
async def local(request: Request, call_next):
    if request.method == "POST":
        if request.headers.get("origin") not in (
            None,
            str(request.base_url).rstrip("/"),
        ):
            return JSONResponse({"detail": "仅限本机"}, 403)
        if (
            not request.headers.get("content-length", "0").isdigit()
            or int(request.headers.get("content-length", "0")) > 24000000
            or "transfer-encoding" in request.headers
        ):
            return JSONResponse({"detail": "请求过大"}, 413)
    return await call_next(request)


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
        ids = {r[0] for r in c.execute("select id from jobs")}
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


app.mount("/samples", StaticFiles(directory=ROOT / "samples"))
app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True))
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8765)
