from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from pipeline import PIPELINE_VERSION, load_config, project_root, run_pipeline

app = FastAPI(title="Web Intelligence", version=PIPELINE_VERSION)

STATIC = ROOT / "web" / "static"
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


class AnalyzeRequest(BaseModel):
    urls: list[str] = Field(min_length=1, max_length=20)

    @field_validator("urls")
    @classmethod
    def urls_norm(cls, v: list[str]) -> list[str]:
        out = []
        for u in v:
            u = (u or "").strip()
            if not u:
                continue
            if not u.startswith(("http://", "https://")):
                u = "https://" + u
            out.append(u)
        if not out:
            raise ValueError("At least one URL is required")
        return out


@app.get("/")
def index():
    p = STATIC / "index.html"
    if not p.is_file():
        raise HTTPException(404, "Missing web/static/index.html")
    return FileResponse(p)


@app.get("/api/defaults")
def defaults():
    p = project_root() / "config.json"
    if not p.is_file():
        return {"urls": []}
    cfg = load_config(p)
    return {"urls": cfg.get("urls") or []}


@app.post("/api/analyze")
def analyze(body: AnalyzeRequest):
    root = project_root()
    p = root / "config.json"
    if not p.is_file():
        raise HTTPException(400, "config.json not found")
    try:
        return run_pipeline(body.urls, config=load_config(p), root=root)
    except Exception as e:
        raise HTTPException(500, str(e)) from e
