import json
import uuid

from core.settings import (
    STORE,
)
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from api import resources, tasks
from api.resources import check_generators
from api.schemas import CaptionDemo, GenerationConfig, PromptDemo
from api.tasks import check_id, db

router = APIRouter()


@router.post("/api/demos", status_code=202)
def submit_demo(cfg: CaptionDemo | PromptDemo):
    if isinstance(cfg, CaptionDemo):
        check_generators(
            GenerationConfig(methods=[cfg.method], backbone=cfg.backbone), resources.inventory()
        )
    elif not (STORE / "stable-diffusion-v1-5/model_index.json").is_file():
        raise HTTPException(409, "缺少 Stable Diffusion 1.5")
    key = "d-" + uuid.uuid4().hex
    return tasks.submit(key, dict(kind="demo", **cfg.model_dump()))


@router.get("/api/demos")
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


@router.get("/api/demos/{key}")
def demo_detail(key: str):
    with db() as c:
        row = c.execute(
            "select * from jobs where id=? and id like 'd-%'", (check_id(key),)
        ).fetchone()
    if not row:
        raise HTTPException(404)
    file = tasks.DATA / "demos" / key / "result.json"
    data = (
        json.loads(file.read_text())
        if file.is_file()
        else dict(config=json.loads(row["config"]))
    )
    return dict(**data, state=row["state"], id=key)


@router.get("/api/demos/{key}/files/{file}")
def demo_file(key: str, file: str):
    path = tasks.DATA / "demos" / check_id(key) / file
    if (
        file not in ("control.png", "changed.png", "result.json")
        or not path.is_file()
        or path.is_symlink()
        or demo_detail(key)["state"] != "done"
    ):
        raise HTTPException(404)
    return FileResponse(path, filename=file if file == "result.json" else None)
