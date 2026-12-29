import json
import time
import uuid

from core.settings import (
    CORPORA,
    corpus_dir,
)
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from api import resources, tasks
from api.resources import check_generators
from api.schemas import Study
from api.tasks import FILES, check_id, db

router = APIRouter()


def corpus_root(dataset):
    if dataset not in CORPORA:
        raise HTTPException(404, "未知测试集")
    return corpus_dir(dataset)


@router.get("/api/datasets")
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


@router.get("/api/corpus")
def corpus(dataset: str = "cifar10"):
    path = corpus_root(dataset) / "pairs.json"
    if not path.exists():
        raise HTTPException(409, "请先运行 scripts/prepare_benchmark.py")
    return json.loads(path.read_text())


@router.get("/api/corpus/{index}.png")
def sample(index: int, dataset: str = "cifar10"):
    if index not in {r[k] for r in corpus(dataset) for k in ["src", "tgt"]}:
        raise HTTPException(404)
    return FileResponse(corpus_root(dataset) / f"{index}.png")


@router.post("/api/studies", status_code=202)
def start_study(cfg: Study):
    corpus(cfg.dataset)
    inv = resources.inventory()
    check_generators(cfg, inv)
    if not set(cfg.judges) <= {j["id"] for j in inv["judges"] if j["ready"]}:
        raise HTTPException(409, "模型未就绪")
    key = "b-" + time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    return tasks.submit(key, dict(kind="study", **cfg.model_dump()))


def read_study(key, detail=True):
    f = tasks.DATA / "studies" / check_id(key) / "result.json"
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


@router.get("/api/studies")
def studies():
    with db() as c:
        keys = {r[0] for r in c.execute("select id from jobs where id like 'b-%'")}
    keys.update(f.parent.name for f in (tasks.DATA / "studies").glob("*/result.json"))
    return [
        read_study(k, False)
        for k in sorted(keys, key=lambda k: k.removeprefix("b-"), reverse=True)
    ]


@router.get("/api/studies/{key}")
def study(key: str):
    return read_study(key)


@router.get("/api/studies/{key}/files/{file}")
def study_file(key: str, file: str):
    path = tasks.DATA / "studies" / check_id(key) / file
    if not FILES.fullmatch(file) or not path.is_file() or path.is_symlink():
        raise HTTPException(404)
    return FileResponse(path, filename=None if file.endswith(".png") else file)
