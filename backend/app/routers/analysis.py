import json
import os
import uuid
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, HTTPException, Depends, Query
from sqlalchemy.orm import Session
from sqlalchemy import desc
from PIL import Image
import io

from ..database import get_db
from ..models_db import AnalysisResult
from ..schemas import AnalysisResponse, AnalysisListItem
from ..ml.inference import get_model

router = APIRouter(prefix="/api", tags=["analysis"])

UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "./uploads"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp", "image/tiff"}
MAX_FILE_SIZE_BYTES = 15 * 1024 * 1024  # 15 MB


def _to_response(row: AnalysisResult) -> AnalysisResponse:
    return AnalysisResponse(
        id=row.id,
        original_filename=row.original_filename,
        image_url=f"/uploads/{row.stored_filename}",
        width=row.width,
        height=row.height,
        file_size_bytes=row.file_size_bytes,
        quality_score=row.quality_score,
        quality_label=row.quality_label,
        issues=json.loads(row.issues_json),
        features=json.loads(row.features_json),
        anomaly_score=row.anomaly_score,
        is_anomalous=row.is_anomalous,
        created_at=row.created_at,
    )


@router.post("/analyze", response_model=AnalysisResponse)
async def analyze_image(file: UploadFile = File(...), db: Session = Depends(get_db)):
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported content type '{file.content_type}'. Allowed: {sorted(ALLOWED_CONTENT_TYPES)}",
        )

    raw = await file.read()
    if len(raw) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 15MB limit.")

    model = get_model()
    try:
        img_bgr = model.load_image(raw)
    except ValueError as e:
        # gracefully handle invalid / unreadable / corrupted images
        raise HTTPException(status_code=422, detail=str(e))

    try:
        result = model.predict(img_bgr)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {e}")

    # persist the original upload
    ext = Path(file.filename or "upload.jpg").suffix or ".jpg"
    stored_filename = f"{uuid.uuid4().hex}{ext}"
    with open(UPLOAD_DIR / stored_filename, "wb") as f:
        f.write(raw)

    height, width = img_bgr.shape[:2]

    row = AnalysisResult(
        original_filename=file.filename or stored_filename,
        stored_filename=stored_filename,
        content_type=file.content_type,
        file_size_bytes=len(raw),
        width=width,
        height=height,
        quality_score=result["quality_score"],
        quality_label=result["quality_label"],
        issues_json=json.dumps(result["issues"]),
        features_json=json.dumps(result["features"]),
        anomaly_score=result["anomaly_score"],
        is_anomalous=result["is_anomalous"],
    )
    db.add(row)
    db.commit()
    db.refresh(row)

    return _to_response(row)


@router.get("/analyses", response_model=list[AnalysisListItem])
def list_analyses(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
):
    rows = (
        db.query(AnalysisResult)
        .order_by(desc(AnalysisResult.created_at))
        .offset(offset)
        .limit(limit)
        .all()
    )
    return [
        AnalysisListItem(
            id=r.id,
            original_filename=r.original_filename,
            image_url=f"/uploads/{r.stored_filename}",
            quality_score=r.quality_score,
            quality_label=r.quality_label,
            issue_count=len(json.loads(r.issues_json)),
            created_at=r.created_at,
        )
        for r in rows
    ]


@router.get("/analyses/{analysis_id}", response_model=AnalysisResponse)
def get_analysis(analysis_id: int, db: Session = Depends(get_db)):
    row = db.query(AnalysisResult).filter(AnalysisResult.id == analysis_id).first()
    if row is None:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    return _to_response(row)
