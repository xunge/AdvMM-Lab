"""Local, single-worker FastAPI platform. The request handler never loads the models."""

import base64
import os
import secrets
import threading
from contextlib import asynccontextmanager

from api import demos, jobs, resources, studies, tasks
from core.settings import (
    PROJECT,
    ROOT,
)
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

DOMAIN = "jiang6000_8.xungejiang.com"
LOCAL_HOSTS = ["127.0.0.1", "localhost"]


def credential():
    path = tasks.DATA / "remote-password"
    if not path.exists():
        with open(path, "x", opener=lambda path, flags: os.open(path, flags, 0o600)) as f:
            f.write(secrets.token_urlsafe(24) + "\n")
    password = path.read_text().strip()
    if len(password) < 16:
        raise RuntimeError("远程访问密码过短")
    return b"Basic " + base64.b64encode(("jiang:" + password).encode())


@asynccontextmanager
async def lifespan(app):
    import fcntl

    tasks.DATA.mkdir(parents=True, exist_ok=True)
    with (tasks.DATA / "worker.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tasks.init()
        app.state.auth = credential()
        stop = threading.Event()
        thread = threading.Thread(target=tasks.worker, args=(stop,), daemon=True)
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


for module in (demos, resources, jobs, studies):
    app.include_router(module.router)

app.mount("/benchmark", StaticFiles(directory=PROJECT / "docs/benchmark", check_dir=False))
app.mount("/samples", StaticFiles(directory=ROOT / "samples"))
app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True))
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.getenv("VL_HOST", "0.0.0.0"), port=8765, proxy_headers=False)
