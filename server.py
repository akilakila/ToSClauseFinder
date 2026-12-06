"""ClauseFinder web server: JSON API + the Cloudscape UI (web/dist).

    .venv/bin/python server.py            # http://localhost:8600
"""
import os
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from clausefinder.service import Service

app = FastAPI(title="ClauseFinder")
svc = Service()
DIST = Path(__file__).parent / "web" / "dist"


class LoadReq(BaseModel):
    source: str                      # corpus | text | url
    doc_id: int | None = None
    text: str | None = None
    title: str | None = None
    url: str | None = None


class SearchReq(BaseModel):
    key: str
    methods: list[str]
    k: int = 5
    category: str | None = None
    phrasing: str = "question"
    query: str | None = None


class ScanReq(BaseModel):
    key: str
    methods: list[str]
    phrasing: str = "question"


def guard(fn, *a, **kw):
    try:
        return fn(*a, **kw)
    except KeyError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"{type(e).__name__}: {e}")


@app.get("/api/meta")
def meta():
    return svc.meta()


@app.get("/api/corpus")
def corpus():
    return svc.corpus_docs()


@app.post("/api/documents")
def load(req: LoadReq):
    if req.source == "corpus" and req.doc_id is not None:
        return guard(svc.load_corpus, req.doc_id)
    if req.source == "text" and req.text:
        return guard(svc.load_text, req.text, req.title or "Pasted policy", "text")
    if req.source == "url" and req.url:
        return guard(svc.load_url, req.url)
    raise HTTPException(400, "Give doc_id, text or url for the chosen source.")


@app.post("/api/documents/upload")
async def upload(file: UploadFile = File(...), title: str = Form(None)):
    raw = (await file.read()).decode("utf-8", errors="replace")
    return guard(svc.load_text, raw, title or file.filename, "upload")


@app.get("/api/documents/{key}/passages")
def passages(key: str):
    d = guard(svc.doc, key)
    return {"passages": d["passages"], "gold": d["gold"] or {}}


@app.post("/api/search")
def search(req: SearchReq):
    return guard(svc.search, req.key, req.methods, req.k, req.category, req.phrasing, req.query or None)


@app.post("/api/scan")
def scan(req: ScanReq):
    return guard(svc.scan, req.key, req.methods, req.phrasing)


@app.get("/api/results")
def results():
    return svc.results()


if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        f = DIST / path
        return FileResponse(f if path and f.is_file() else DIST / "index.html")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 8600)))
