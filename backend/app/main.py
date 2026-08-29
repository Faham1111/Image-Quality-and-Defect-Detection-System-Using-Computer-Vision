import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .database import Base, engine
from .routers import analysis
from .ml.inference import get_model

APP_VERSION = "1.0.0"

Path("./data").mkdir(exist_ok=True)
Path(os.getenv("UPLOAD_DIR", "./uploads")).mkdir(parents=True, exist_ok=True)

Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="AI-Powered Image Quality & Defect Detection API",
    description="Upload an image and receive a structured quality assessment "
                "(blur, exposure, noise, corruption, defect detection).",
    version=APP_VERSION,
)

# CORS: allow the configured frontend origin(s). "*" is fine for this
# assessment/demo context; tighten for real production use.
allowed_origins = os.getenv("CORS_ORIGINS", "*")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in allowed_origins.split(",")] if allowed_origins != "*" else ["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/uploads", StaticFiles(directory=os.getenv("UPLOAD_DIR", "./uploads")), name="uploads")
app.include_router(analysis.router)

_model_ready = {"loaded": False}


@app.on_event("startup")
def _load_model():
    try:
        get_model()
        _model_ready["loaded"] = True
    except Exception as e:
        # Surfaced via /api/health instead of crashing the whole app
        print(f"[startup] WARNING: model failed to load: {e}")


@app.get("/api/health")
def health():
    db_ok = True
    try:
        with engine.connect():
            pass
    except Exception:
        db_ok = False
    return {
        "status": "ok" if (_model_ready["loaded"] and db_ok) else "degraded",
        "model_loaded": _model_ready["loaded"],
        "db_connected": db_ok,
        "version": APP_VERSION,
    }


@app.get("/")
def root():
    return {"message": "Image Quality API is running. See /docs for API documentation."}
