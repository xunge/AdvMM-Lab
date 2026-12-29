import json
import os
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from core.settings import (
    PROJECT,
    Q3_LIB,
    ROOT,
)
from fastapi import HTTPException

DATA = Path(os.getenv("VL_DATA", PROJECT / "data")).resolve()
RUNS = Path(os.getenv("VL_RUNS", ROOT / "runs")).resolve()


FILES = re.compile(
    r"(?:[A-Za-z0-9_-]+\.png|(?:result|defenses)\.json|results\.csv|report\.html)"
)


def check_id(v):
    if not re.fullmatch(r"[0-9a-f-]{12,40}", v):
        raise HTTPException(404, "无效任务")
    return v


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


def submit(key, config, *, images=()):
    """Publish only after all inputs have been saved successfully."""
    folder = workspace(key, config)
    folder.mkdir(parents=True)
    try:
        for image, name in zip(images, ("source.png", "target.png")):
            image.save(folder / name)
        with db() as c:
            c.execute(
                "insert into jobs values(?,?,?,?)",
                (key, "queued", json.dumps(config), time.time()),
            )
    except Exception:
        shutil.rmtree(folder)
        raise
    return {"id": key}


def workspace(key, config):
    subdir = {"study": "studies", "demo": "demos"}.get(config.get("kind"), "")
    return DATA / subdir / key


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
        d = workspace(key, cfg)
        kind = cfg.get("kind")
        if kind in ("demo", "study"):
            cmd = [sys.executable, "-m", f"experiments.{kind}", str(d), row["config"]]
        else:
            cmd = [
                sys.executable,
                "-m",
                "experiments.run",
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
        if kind == "study" or cfg.get("judge_id", "qwen25") != "qwen25":
            env["PYTHONPATH"] = str(Q3_LIB)
        with (d / "worker.log").open("w") as log:
            try:
                p = subprocess.Popen(
                    cmd,
                    cwd=ROOT,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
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
                result = (d if kind in ("study", "demo") else RUNS / key) / "result.json"
                info = json.loads(result.read_text()) if result.exists() else {}
                state = "failed" if p.returncode or info.get("status") == "任务失败" else "done"
                setstate(key, "interrupted" if stop.is_set() else state)
            except Exception as ex:
                print(ex, file=log)
                setstate(key, "failed")
