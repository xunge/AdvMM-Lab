import base64
import csv
import io
import json
import re
import time
import uuid

from core.images import fit_rgb
from core.settings import (
    METHODS,
    ROOT,
)
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, Response
from PIL import Image

from api import resources, tasks
from api.resources import check_generators
from api.schemas import Config, Review
from api.tasks import FILES, check_id, db

router = APIRouter()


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
            return fit_rgb(im)
    except Exception as e:
        raise HTTPException(400, "请使用 1600 万像素以内的 JPG 或 PNG") from e


def enqueue(cfg, images):
    inv = resources.inventory()
    if "judges" in inv and not any(
        j["id"] == cfg.judge_id and j["ready"] for j in inv["judges"]
    ):
        raise HTTPException(409, "评估模型或独立依赖未就绪")
    check_generators(cfg, inv)
    if images[0].tobytes() == images[1].tobytes():
        raise HTTPException(400, "原图与目标图相同")
    key = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:10]
    return tasks.submit(key, cfg.model_dump(exclude={"src", "tgt"}), images=images)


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
    file = tasks.RUNS / key / "result.json"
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


@router.get("/api/jobs")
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
        for f in tasks.RUNS.glob("*/result.json")
        if re.fullmatch(r"[0-9a-f-]{12,40}", f.parent.name)
    )
    result = []
    for key in sorted(ids, reverse=True):
        row = info(key)
        for r in row.get("rows", []):
            r.pop("trace", None)
        result.append(row)
    return result


@router.post("/api/jobs", status_code=202)
def submit(cfg: Config):
    return enqueue(cfg, [normalize(cfg.src, "cat.png"), normalize(cfg.tgt, "dog.png")])


@router.get("/api/jobs/{key}")
def detail(key: str):
    return info(key)


@router.post("/api/jobs/{key}/review")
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


@router.get("/api/reviews.csv")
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


@router.post("/api/jobs/{key}/cancel")
def cancel(key: str):
    with db() as c:
        q = c.execute(
            "update jobs set state=case state when 'queued' then 'cancelled' else 'stopping' end where id=? and state in ('queued','running')",
            (check_id(key),),
        )
        if not q.rowcount:
            raise HTTPException(409, "任务未在运行或排队")
    return {"id": key}


@router.post("/api/jobs/{key}/retry", status_code=202)
def retry(key: str):
    prev = info(key)
    if not set(prev.get("methods", [])) <= set(METHODS):
        raise HTTPException(409, "旧版配置需要重新选择算法")
    cfg = Config(**prev)
    base = tasks.DATA / key if (tasks.DATA / key).exists() else tasks.RUNS / key
    images = []
    for n in ("source", "target"):
        path = base / (n + ".png")
        if not path.exists():
            raise HTTPException(409, "缺少原始输入文件")
        with Image.open(path) as im:
            images.append(im.convert("RGB"))
    return enqueue(cfg, images)


@router.get("/api/jobs/{key}/files/{file}")
def artifact(key: str, file: str):
    f = tasks.RUNS / check_id(key) / file
    if (
        not FILES.fullmatch(file)
        or not f.is_file()
        or not f.resolve().is_relative_to(tasks.RUNS)
    ):
        raise HTTPException(404)
    return FileResponse(f, filename=file if file.endswith((".csv", ".html", ".json")) else None)
