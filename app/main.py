from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import ml

app = FastAPI(title="PhishGuard API", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
STATIC = Path(__file__).parent / "static"


class UrlIn(BaseModel):
    url: str = Field(..., min_length=3, max_length=2048)
    engine: str = Field("classical", pattern="^(classical|distilbert)$")


class SmsIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=1600)
    engine: str = Field("classical", pattern="^(classical|distilbert)$")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict/url")
def predict_url(body: UrlIn):
    try:
        return ml.predict_url(body.url, body.engine)
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))


@app.post("/predict/sms")
def predict_sms(body: SmsIn):
    try:
        return ml.predict_sms(body.text, body.engine)
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")

@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return FileResponse(STATIC / "favicon.ico")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
