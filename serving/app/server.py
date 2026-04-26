from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from serving.app.service import ModelContext, build_model_context, colorize_upload
from serving.config import CONFIG

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model_context = build_model_context(
        checkpoint_path=str(CONFIG["checkpoint_path"]),
        device_name=str(CONFIG["device"]),
        image_size=int(CONFIG["image_size"]),
    )
    yield


app = FastAPI(title="Colorization Demo", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/colorize")
async def colorize(image: UploadFile = File(...)) -> Response:
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file.")
    payload = await image.read()
    if not payload:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    context: ModelContext = app.state.model_context
    try:
        png_bytes = colorize_upload(payload, context)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return Response(content=png_bytes, media_type="image/png")


if __name__ == "__main__":
    uvicorn.run(
        "serving.app.server:app",
        host=str(CONFIG["host"]),
        port=int(CONFIG["port"]),
        reload=False,
    )

