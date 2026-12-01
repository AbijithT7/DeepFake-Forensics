---
title: DeepFake Forensics (DeepTrace)
emoji: 🔍
colorFrom: green
colorTo: gray
sdk: docker
app_port: 8000
---

# DeepFake Forensics (`DeepTrace`)

Face-first deepfake and AI-generated image detector with Grad-CAM explainability, served by FastAPI and a React web UI.

## Screenshots

| Landing & Sample Preview | Upload & Sample Selection |
| :---: | :---: |
| ![Landing Page](assets/screenshots/landing.png) | ![Analyze Upload Page](assets/screenshots/analyze.png) |

| Analysis Result & Verdict | Grad-CAM Visual Evidence |
| :---: | :---: |
| ![Analysis Result](assets/screenshots/results.png) | ![Visual Evidence Grad-CAM](assets/screenshots/explainability.png) |

<details>
<summary>Diagnostics & Signal Breakdown</summary>

![Diagnostics Page](assets/screenshots/diagnostics.png)

</details>

## How It Works

Each uploaded image passes through one unified forensic pipeline in `src/image_detection/inference.py`:

1. **Image Decoding & Cutout Detection**: Normalizes EXIF orientation and transparency overlays, flagging alpha-transparent or uniform-border cutouts lacking natural background context.
2. **Face Detection & Quality Gate (`SCRFD-500M`)**: Detects faces and checks minimum size, sharpness, contrast/occlusion, detection confidence, and boundary truncation. Uploads with zero detected faces return `NO_FACE`.
3. **Transformer Forensics (`CommunityForensics-ViT`)**: Runs a single batched forward pass on the full image and usable face crops to score:
   - `portrait_context` (2-view full-image + face-crop head)
   - `authenticity` (crop-level head, plus full-frame `authenticity_full` on cutouts)
   - `community_vit` (pretrained `buildborderless/CommunityForensics-DeepfakeDet-ViT` head)
4. **StyleGAN Check & Explainability (`EfficientNet-B0`)**: Calibrates the StyleGAN/photo component of the ViT heads when `EfficientNet-B0` is decisive (`<= 0.05` or `>= 0.95`), and generates face-crop-resolution Grad-CAM heatmaps and overlays on demand (`?include_gradcam=true` or `?explain=true`). When transformer heads and `EfficientNet-B0` disagree, Grad-CAM explains `EfficientNet-B0`'s predicted class rather than returning an empty map.
5. **Image Verdict**: Flags `FAKE` if any usable face reaches threshold (`0.60`), `INCONCLUSIVE` if any usable face is borderline (`0.40..0.60`), and `REAL` only when all usable faces pass.

## Benchmark (`datasets/image_classifier/test.csv`)

Measured via `python -m src.evaluation.evaluate_external_dataset datasets/image_classifier/test.csv --output-dir outputs/image_accuracy/face_ensemble`:

| Scope | Images | Fake Recall | Authentic FPR | Conclusive Accuracy | Strict Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Images with usable faces** | 570 | 97.03% (196/202) | 5.43% (20/368) | 95.66% (CI: [93.85, 97.29]) | 92.81% |
| **All dataset uploads** (incl. 242 `NO_FACE`, 63 low-quality) | 875 | 53.70% | 3.92% | 95.66% | 60.46% |

> **Note:** Confidence scores are uncalibrated model scores, and Grad-CAM maps indicate classifier attention rather than edited pixel masks.

## Local Setup

```bash
# 1. Create and activate Python virtual environment
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Download CommunityForensics-ViT weights and verify local checkpoints
python scripts/download_pretrained.py

# 4. Build the React frontend (prebuilt frontend/dist is included)
cd frontend && npm install && npm run build && cd ..

# 5. Start API + built UI at http://localhost:8000
uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```

## Deploy with Docker

A single container serves both the FastAPI backend and the built React app (`frontend/dist/`) on port `8000`:

```bash
docker build -t deepfake-forensics .
docker run -p 8000:8000 deepfake-forensics
```

Open `http://localhost:8000` in a browser (or inspect OpenAPI docs at `/docs`).

## API Endpoints

- `GET /health` — Model readiness (`SCRFD-500M`, `CommunityForensics-ViT`, calibrated heads, `EfficientNet-B0`) and device info.
- `GET /models/info` — Active decision rule metadata, input preprocessing specs, and thresholds.
- `POST /predict/image?uncertainty_threshold=0.60&include_gradcam=false` — Multipart image upload (`.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`; optional `?explain=true` alias) returning overall verdict (`REAL`, `FAKE`, `INCONCLUSIVE`, or `NO_FACE`), per-face scores, and optional Grad-CAM heatmaps/overlays.

## Runtime Configuration

Optional environment variables supported by the FastAPI server (`src/api/app.py`):

- `MAX_UPLOAD_BYTES` (default `15728640`, 15 MB) — Maximum accepted upload payload size.
- `MAX_IMAGE_PIXELS` (default `40000000`, 40 MP) — Maximum decoded image pixel count.
- `MAX_CONCURRENCY` (default `1`) — Concurrent inference worker limit.
- `MAX_QUEUE_SIZE` (default `10`) — Maximum queued requests before returning HTTP `503`.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Repository Structure

```text
src/
├── api/                 # FastAPI app and Pydantic schemas
├── evaluation/          # Benchmark runner and bootstrap CI metrics
├── explainability/      # Grad-CAM heatmap generation and overlays
└── image_detection/     # SCRFD, CommunityForensics-ViT, EfficientNet-B0, unified engine
frontend/                # React + Vite web UI (dist/ served by FastAPI)
models/                  # ONNX, PyTorch, NPZ heads, and HF cache directory
scripts/                 # Weight download/verification and head training scripts
tests/                   # Unit, API, quality-gate, Grad-CAM, and regression tests
```
