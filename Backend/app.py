"""Web API and page. Run from the Backend folder:  uvicorn app:app"""
import os
import tempfile
import time
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

load_dotenv(Path(__file__).with_name(".env"))

import engines  # noqa: E402  (reads settings from .env)
from audio import SAMPLE_RATE, AudioError, load_audio  # noqa: E402

MAX_BYTES = 10 * 1024 * 1024
PAGE = Path(__file__).parent.parent / "Frontend" / "index.html"

app = FastAPI(title="Amharic-English Transcriber")


@app.get("/")
def page():
    return FileResponse(PAGE)


@app.post("/api/transcribe")
def transcribe(
    file: UploadFile = File(...),
    language: Literal["am", "en"] = Form(...),
    engine: Literal["local", "elevenlabs"] = Form(os.getenv("ENGINE", "local")),
):
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "The file is larger than 10 MB.")

    started = time.perf_counter()
    # The recording is deleted as soon as it has been decoded.
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "upload"
        path.write_bytes(data)
        try:
            samples = load_audio(path)
        except AudioError as error:
            raise HTTPException(400, str(error))
    try:
        words = engines.transcribe(samples, language, engine)
    except engines.EngineError as error:
        raise HTTPException(503, str(error))

    segments = engines.to_segments(words)
    return {
        "language": language,
        "engine": engine,
        "duration": round(len(samples) / SAMPLE_RATE, 2),
        "processing_time": round(time.perf_counter() - started, 2),
        "text": " ".join(s["text"] for s in segments),
        "segments": segments,
        "words": [{"text": w.text, "start": round(w.start, 2), "end": round(w.end, 2)} for w in words],
    }
