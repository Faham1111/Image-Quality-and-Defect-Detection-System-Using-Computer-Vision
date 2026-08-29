# Scanline — AI-Powered Image Quality & Defect Detection

A full-stack application that accepts an image, runs it through a computer-vision
feature pipeline plus a learned model, and returns a structured quality assessment:
an overall score, an ACCEPTABLE / DEGRADED / DEFECTIVE label, and a list of
detected issues (blur, under/over-exposure, noise, corruption, defect) each with
severity, confidence, and a human-readable explanation.

No external AI/vision APIs are used anywhere in the pipeline.

```
├── backend/          FastAPI app, ML pipeline, SQLite/Postgres persistence
│   └── app/ml/        feature extraction, synthetic data generator, training, inference
├── frontend/          Plain HTML/CSS/JS single-page app (no build step)
├── sample_images/     Seven images spanning each quality condition
├── docker-compose.yml Two-service deployment (backend + frontend)
└── .github/workflows/ci.yml   Backend tests + Docker build on push
```

## 1. Quick start (Docker — recommended)

```bash
docker compose up --build
```

- Frontend: http://localhost:3000
- Backend API: http://localhost:8000 (docs at http://localhost:8000/docs)
- Health check: http://localhost:8000/api/health

The backend image ships with **pre-trained model artifacts already committed**
(`backend/app/ml/artifacts/`), so no training step is required to run the app.
Data persists in named Docker volumes (`backend_data`, `backend_uploads`) across
restarts. To reset, run `docker compose down -v`.

> Deployment note: `frontend`'s `API_URL` environment variable is the URL the
> **user's browser** will call — not an internal Docker network address. The
> default (`http://localhost:8000`) is correct for local use. For a cloud
> deployment, set it to your backend's public URL in `docker-compose.yml` (or
> `.env`, see `.env.example`) before building.

## 2. Quick start (without Docker)

**Backend**
```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
Uses SQLite at `backend/data/imagequality.db` by default — no external database
needed. Pre-trained model artifacts are already in `app/ml/artifacts/`.

**Frontend** (separate terminal — any static file server works)
```bash
cd frontend
python -m http.server 3000
```
Open http://localhost:3000. It talks to the backend at `http://localhost:8000`
(edit `frontend/config.js` to point elsewhere).

## 3. Database setup

Default: **SQLite**, zero configuration, file created automatically at first run.

To use **PostgreSQL** instead, set `DATABASE_URL` before starting the backend:
```bash
export DATABASE_URL=postgresql://user:pass@localhost:5432/imagequality
```
The single `AnalysisResult` table (`app/models_db.py`) is created automatically
via `Base.metadata.create_all()` on startup — no manual migration step needed.
`psycopg2-binary` is already in `requirements.txt`.

## 4. Model — approach, training, and evaluation

**Approach: hybrid engineered-features + learned models** (one of the four
approaches explicitly permitted by the assessment brief). Three models operate
on the same 14-dimensional engineered feature vector (`app/ml/features.py`):

| Feature | What it captures |
|---|---|
| `laplacian_var`, `highfreq_energy_ratio` | sharpness / blur |
| `brightness_mean/std`, `dark_pixel_ratio`, `bright_pixel_ratio` | exposure |
| `contrast`, `entropy` | tonal range, information content |
| `noise_std` | residual noise after median filtering |
| `edge_density` | scratch/line-type defects |
| `colorfulness`, `channel_imbalance` | color-cast / corruption |
| `uniform_block_ratio` | blocky/corrupted regions |
| `saturation_clip_ratio` | clipped highlights/shadows |

**Models** (`app/ml/train.py`):
1. **`MultiOutputClassifier(RandomForestClassifier)`** — multi-label classifier,
   one probability per issue type (an image can have several issues at once).
2. **`GradientBoostingRegressor`** — predicts the continuous 0–100 quality score.
3. **`IsolationForest`**, fit only on "clean" samples — an anomaly-detection
   signal that boosts the "defect" issue's confidence when an image looks
   out-of-distribution in a way the classifier wasn't explicitly trained to
   recognize (e.g. unusual composite degradations).

**Explainability** (`app/ml/inference.py`): each flagged issue returns the
specific feature values behind it in plain language (e.g. *"Low edge-sharpness
variance (12.4); sharp images typically score much higher"*), rather than an
opaque probability alone.

### Training data — synthetic, controlled degradations

The assessment forbids external AI services, and this development environment
has no network access to public image-dataset hosts. Per the brief's explicitly
allowed option ("generate controlled image-quality degradations from clean
images"), `app/ml/synthetic_data.py`:

1. Procedurally generates ~1,800 "clean" base images (smooth gradient fields +
   random geometric shapes + mild texture, giving realistic edge/smooth-region
   statistics without needing an external photo corpus).
2. Applies **controlled, labelled** degradations at 3 severity levels each:
   Gaussian blur, brightness scaling (under/over-exposure), Gaussian noise,
   block corruption + heavy JPEG re-encoding, and scratch/smudge-style defects.
   ~35% of samples combine 2–3 degradations for multi-label training.
3. A synthetic ground-truth quality score is computed from a severity-weighted
   deduction table (+ small jitter), used to train the regressor.

Retrain from scratch anytime with:
```bash
cd backend && python -m app.ml.train
```
This regenerates the dataset, retrains all three models, and overwrites
`app/ml/artifacts/` including `evaluation_report.json`.

### Evaluation results (80/20 split, 1,800 synthetic samples)

| Issue | Precision | Recall | F1 |
|---|---|---|---|
| blur | 0.96 | 0.75 | 0.85 |
| underexposure | 0.99 | 0.99 | 0.99 |
| overexposure | 1.00 | 0.97 | 0.98 |
| noise | 1.00 | 0.91 | 0.95 |
| corruption | 0.84 | 0.65 | 0.73 |
| defect | 0.76 | 0.66 | 0.70 |
| **macro avg** | **0.92** | **0.82** | **0.87** |

- Quality-score regressor: **MAE 9.3** (on a 0–100 scale), **R² 0.83**
- Anomaly detector: flags **87.5%** of held-out non-clean samples as anomalous

Full metrics (confusion matrices, per-label reports) are in
`backend/app/ml/artifacts/evaluation_report.json`, regenerated on every training run.

**Failure cases / limitations (discussed honestly):**
- *Corruption* and *defect* are the weakest classes (F1 0.73 / 0.70) — they're
  the most visually overlapping categories in the synthetic generator (both
  involve localized anomalous regions), and the model sometimes confuses one
  for the other. In practice both still correctly trigger a non-ACCEPTABLE
  label, just occasionally with the wrong specific tag.
- *Blur* recall (0.75) is the softest of the "clean" degradation types — mild
  (severity-1) blur is sometimes missed, since it's genuinely close to natural
  image softness.
- The training corpus is **procedurally generated, not real photographs**.
  Feature-response relationships (e.g. Laplacian variance dropping under blur)
  are physically grounded and transfer well, but a production system should
  validate against a real photo dataset (e.g. KADID-10k, LIVE, or a
  domain-specific corpus) before deployment. `sample_images/` and the
  synthetic generator both make this substitution easy to swap in later.
- The regressor's MAE of ~9 points means score differences smaller than that
  shouldn't be treated as meaningful — the quality *label* thresholds (75/40)
  are deliberately set with margin around this noise floor.

## 5. API reference

Interactive docs (Swagger UI) at `/docs` once the backend is running.

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/analyze` | Upload an image (`multipart/form-data`, field `file`); returns full analysis |
| `GET` | `/api/analyses?limit=&offset=` | List past analyses, most recent first |
| `GET` | `/api/analyses/{id}` | Fetch one past analysis in full |
| `GET` | `/api/health` | Service health (model loaded, DB connected) |

**Example request:**
```bash
curl -X POST http://localhost:8000/api/analyze \
  -F "file=@sample_images/blurry.jpg"
```

**Example response:**
```json
{
  "id": 1,
  "original_filename": "blurry.jpg",
  "image_url": "/uploads/8f2c1a...jpg",
  "width": 256, "height": 256, "file_size_bytes": 11802,
  "quality_score": 38.8,
  "quality_label": "DEFECTIVE",
  "issues": [
    {
      "type": "blur",
      "severity": "high",
      "confidence": 0.994,
      "explanation": [
        "Low edge-sharpness variance (9.9); sharp images typically score much higher.",
        "Low high-frequency energy ratio (0.212), consistent with softened detail."
      ]
    }
  ],
  "features": { "laplacian_var": 9.94, "brightness_mean": 0.51, "...": "..." },
  "anomaly_score": 0.61,
  "is_anomalous": true,
  "created_at": "2026-08-29T16:18:00"
}
```

**Invalid/unreadable images** are handled gracefully: unsupported content types
return `400`, corrupted/unparseable image bytes return `422` with a descriptive
message (never a 500).

## 6. Frontend

Plain HTML/CSS/JS, no build tooling required. Drag-and-drop or click to upload,
live-updating quality gauge, per-issue explanation cards, a feature-statistics
grid, and a session history panel (backed by `GET /api/analyses`). Seven
pre-loaded sample images (one per quality condition) are available as one-click
chips for quick demoing. Loading, success, and error states are all handled
explicitly (see `frontend/app.js`).

## 7. Deployment / reproducibility checklist

- ✅ Runs outside the dev environment via `docker compose up --build`
- ✅ Two-service Docker Compose (`backend`, `frontend`), communicating over HTTP
- ✅ Configurable via environment variables (`DATABASE_URL`, `CORS_ORIGINS`,
  `UPLOAD_DIR`, `API_URL` — see `.env.example`)
- ✅ `/api/health` endpoint (also wired to a Docker `HEALTHCHECK`)
- ✅ Model loading/inference documented above and in `app/ml/inference.py` docstring
- Cloud deployment is optional and not included; the app is fully runnable
  locally via Docker Compose as described above.

## 8. Bonus work included

- ✅ Automated backend tests (`backend/tests/test_api.py`, `pytest -q`) covering
  the happy path, invalid-file handling, history listing/retrieval, and 404s
- ✅ CI workflow (`.github/workflows/ci.yml`): runs tests + builds both Docker
  images on every push/PR
- ✅ Confidence scores + anomaly-detection-based uncertainty signal (`is_anomalous`)
- ✅ Multi-label detection (an image can trigger several simultaneous issues)
- Not implemented (out of scope for the 48h window): batch analysis, quality
  heatmaps/localization, model versioning.

## 9. Sample images

`sample_images/` contains one procedurally generated example per condition
(clean, blurry, underexposed, overexposed, noisy, corrupted, defective) —
these are also wired into the frontend as one-click demo chips.
