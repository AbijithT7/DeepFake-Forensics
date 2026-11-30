"""
FastAPI Backend Application for DeepFake Forensics.

Serves the image classifier and face specialists:
- Image model: fitted classification head on frozen Community Forensics ViT
- Face Detector: SCRFD (500M ONNX)
- Explainability: Standard Grad-CAM
- Frontend: Single-page UI served at / and /static

Endpoints:
- GET /health: Operational status, compute device, and checkpoint status.
- GET /models/info: Metadata for EfficientNet-B0 and SCRFD.
- POST /predict/image: Image upload endpoint returning per-face detection predictions.
"""

from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import torch
import uvicorn
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.api.schemas import (
    ErrorResponseSchema,
    HealthResponseSchema,
    ModelDetailSchema,
    ModelsInfoResponseSchema,
    PredictionResponseSchema,
)
from src.image_detection.inference import (
    DEFAULT_UNCERTAINTY_THRESHOLD,
    FACE_AGREEMENT_THRESHOLD,
    DeepFakeInferenceEngine,
    ImageTooLargeError,
    InvalidImageError,
)
from src.image_detection.community_forensics_vit import IMAGE_HEAD_PATH
from src.image_detection.face_ensemble import FACE_ENSEMBLE_PATH, SCORE_KEYS

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("deepfake_api")

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SUPPORTED_MIME_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "image/bmp",
    "image/x-ms-bmp",
    "application/octet-stream",
}

DEFAULT_MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_BYTES", 15 * 1024 * 1024))  # 15 MB
DEFAULT_MAX_IMAGE_PIXELS = int(os.environ.get("MAX_IMAGE_PIXELS", 40_000_000))       # 40 MP
DEFAULT_MAX_CONCURRENCY = int(os.environ.get("MAX_CONCURRENCY", "1"))
DEFAULT_MAX_QUEUE_SIZE = int(os.environ.get("MAX_QUEUE_SIZE", "10"))


class InferenceConcurrencyLimiter:
    """Manages bounded concurrency and queued requests for inference off the event loop."""

    def __init__(self, max_concurrency: int = DEFAULT_MAX_CONCURRENCY, max_queue: int = DEFAULT_MAX_QUEUE_SIZE):
        self.max_concurrency = max_concurrency
        self.max_queue = max_queue
        self.semaphore = asyncio.Semaphore(max_concurrency)
        self.in_flight = 0
        self._lock = asyncio.Lock()

    async def acquire(self) -> bool:
        async with self._lock:
            if self.in_flight >= (self.max_concurrency + self.max_queue):
                return False
            self.in_flight += 1
            return True

    def release(self) -> None:
        self.in_flight = max(0, self.in_flight - 1)


_limiter: Optional[InferenceConcurrencyLimiter] = None


def get_limiter() -> InferenceConcurrencyLimiter:
    global _limiter
    if _limiter is None:
        _limiter = InferenceConcurrencyLimiter(
            max_concurrency=DEFAULT_MAX_CONCURRENCY,
            max_queue=DEFAULT_MAX_QUEUE_SIZE,
        )
    return _limiter


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager: loads EfficientNet-B0, ViT, and SCRFD once when server starts.
    """
    logger.info("Initializing DeepFake Forensic Inference Engine (EfficientNet-B0 + ViT + CommunityForensics + SBI + Hybrid SRM + SCRFD)...")
    engine = DeepFakeInferenceEngine(auto_load=True)
    app.state.engine = engine
    logger.info(
        f"Inference Engine ready. Compute device: {engine.device} "
        f"(CUDA Available: {torch.cuda.is_available()})"
    )
    yield
    logger.info("Shutting down DeepFake Forensic API backend.")


app = FastAPI(
    title="DeepFake Forensics API",
    version="1.0.0",
    description=(
        "Finds human faces and combines detector scores into a single verdict. "
        "An image without a detected face returns NO_FACE."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND_DIR = PROJECT_ROOT / "frontend"
FRONTEND_DIST_DIR = FRONTEND_DIR / "dist"
_serve_dist = (FRONTEND_DIST_DIR / "index.html").is_file() and (FRONTEND_DIST_DIR / "assets").is_dir()

if _serve_dist:
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST_DIR / "assets")), name="assets")
if FRONTEND_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def serve_frontend():
    if _serve_dist:
        index_path = FRONTEND_DIST_DIR / "index.html"
    else:
        index_path = FRONTEND_DIR / "standalone.html"
    if index_path.is_file():
        return FileResponse(str(index_path))
    return JSONResponse(
        {
            "status": "healthy",
            "service": "DeepFake Forensics API",
            "docs": "/docs",
        }
    )


def get_engine(request: Request) -> DeepFakeInferenceEngine:
    """Dependency that returns the preloaded singleton inference engine."""
    engine = getattr(request.app.state, "engine", None)
    if engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Inference engine is not yet initialized.",
        )
    return engine


@app.exception_handler(InvalidImageError)
async def invalid_image_handler(request: Request, exc: InvalidImageError):
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"detail": str(exc)},
    )


@app.get(
    "/health",
    response_model=HealthResponseSchema,
    summary="Backend Health & Model Loading Status",
    tags=["System"],
)
async def health_check(engine: DeepFakeInferenceEngine = Depends(get_engine)):
    """
    Returns real-time operational status, active compute device (CPU/CUDA),
    and EfficientNet-B0 checkpoint loading status.
    """
    is_primary_ready = engine.primary_model is not None
    overall_status = "healthy" if engine.is_ready else "degraded"
    all_loaded = all(
        [
            is_primary_ready,
            engine.secondary_model is not None,
            engine.community_vit_model is not None,
            engine.sbi_model is not None,
            engine.hybrid_srm_model is not None,
        ]
    )

    return HealthResponseSchema(
        status=overall_status,
        active_verdict_engine=getattr(engine, "active_engine", "v3"),
        face_ensemble_loaded=engine.face_ensemble is not None,
        portrait_context_loaded=getattr(engine.community_vit_model, "context_head", None) is not None,
        authenticity_loaded=getattr(engine.community_vit_model, "image_head", None) is not None,
        all_specialists_loaded=all_loaded,
        primary_model_loaded=is_primary_ready,
        secondary_model_loaded=engine.secondary_model is not None,
        community_vit_loaded=engine.community_vit_model is not None,
        sbi_loaded=engine.sbi_model is not None,
        hybrid_srm_loaded=engine.hybrid_srm_model is not None,
        router_loaded=engine.image_type_router is not None,
        router_mode="shadow" if engine.shadow_mode else "disabled",
        routing_policy=getattr(engine, "routing_policy", "safeguard"),
        safeguard_confidence_threshold=getattr(engine, "safeguard_confidence_threshold", 0.85),
        primary_model="EfficientNet-B0",
        face_detector="SCRFD (ONNX)",
        device=str(engine.device),
        cuda_available=torch.cuda.is_available(),
    )


@app.get(
    "/models/info",
    response_model=ModelsInfoResponseSchema,
    summary="Model Registry & Architecture Details",
    tags=["Models"],
)
async def models_info(engine: DeepFakeInferenceEngine = Depends(get_engine)):
    """
    Returns architecture metadata, checkpoint path, resolution requirements,
    and output classification schema for all active classifiers.
    """
    image_mode = engine.active_engine == "v4"
    ensemble_mode = engine.active_engine == "face_ensemble"
    return ModelsInfoResponseSchema(
        active_verdict_engine=engine.active_engine,
        decision_rule={"name": "Face ensemble", "method": "logistic_regression",
                       "inputs": list(SCORE_KEYS), "input_scope": "face", "single_face_portrait_context": True,
                       "minimum_class_score": DEFAULT_UNCERTAINTY_THRESHOLD} if ensemble_mode else None,
        authenticity_model=ModelDetailSchema(
            name="Authenticity classifier", checkpoint=str(FACE_ENSEMBLE_PATH if ensemble_mode else IMAGE_HEAD_PATH),
            status="loaded" if getattr(engine.community_vit_model, "image_head", None) is not None else "unavailable",
            input_resolution="384x384", normalization="Community Forensics CLIP preprocessing",
            classes=["REAL", "FAKE"], score_type="uncalibrated_model_score",
            description="Scores a detected face crop." if ensemble_mode else "Scores the frame with face context.",
        ) if ensemble_mode or image_mode else None,
        specialist_thresholds=({"efficientnet": FACE_AGREEMENT_THRESHOLD, "hybrid_srm": FACE_AGREEMENT_THRESHOLD}
                               if image_mode else engine.v3_thresholds if engine.active_engine == "v3" else {}),
        authenticity_thresholds={"minimum_class_score": DEFAULT_UNCERTAINTY_THRESHOLD} if image_mode else None,
        primary_model=ModelDetailSchema(
            name="EfficientNet-B0",
            checkpoint=str(engine.primary_checkpoint),
            status="loaded" if engine.primary_model is not None else "unavailable",
            input_resolution="224x224",
            normalization="ImageNet (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])",
            classes=["FAKE", "REAL"],
            score_type="uncalibrated_model_score",
            description=(
                "Primary classifier based on pretrained EfficientNet-B0 "
                "with Global Average Pooling and binary classification head. "
                "Evaluates strictly isolated, validated face crops."
            ),
        ),
        secondary_model=ModelDetailSchema(
            name="ViT-v2 (Hugging Face)",
            checkpoint="prithivMLmods/Deep-Fake-Detector-v2-Model",
            status="loaded" if engine.secondary_model is not None else "unavailable",
            input_resolution="224x224",
            normalization="ViTImageProcessor default normalization",
            classes=["FAKE", "REAL"],
            score_type="uncalibrated_model_score",
            description="Vision Transformer fine-tuned for generic deepfake artifact recognition.",
        ),
        community_vit_model=ModelDetailSchema(
            name="Community Forensics ViT (CVPR 2025)",
            checkpoint="buildborderless/CommunityForensics-DeepfakeDet-ViT",
            status="loaded" if engine.community_vit_model is not None else "unavailable",
            input_resolution="384x384 (shortest-edge 440 + center-crop 384)",
            normalization="CLIP normalization (mean=[0.4815, 0.4578, 0.4082], std=[0.2686, 0.2613, 0.2758])",
            classes=["FAKE", "REAL"],
            score_type="uncalibrated_model_score",
            description="ViT-Small trained on 2.7M images across 4,803 generative models for robust generalized synthetic image detection.",
        ),
        sbi_model=ModelDetailSchema(
            name="SBI EfficientNet-B4 (CVPR 2022)",
            checkpoint=str(PROJECT_ROOT / "models" / "sbi" / "FFraw.tar"),
            status="loaded" if engine.sbi_model is not None else "unavailable",
            input_resolution="380x380",
            normalization="[0, 1] float scaling (raw / 255.0)",
            classes=["FAKE", "REAL"],
            score_type="uncalibrated_model_score",
            description="EfficientNet-B4 trained on Self-Blended Images (SBIs) targeting subtle facial synthesis blending boundaries.",
        ),
        hybrid_srm_model=ModelDetailSchema(
            name="Hybrid SRM Detector (Phase 2)",
            checkpoint="AdityaManojShinde/deepfake-detector (deepfake_detector_phase2.pth)",
            status="loaded" if engine.hybrid_srm_model is not None else "unavailable",
            input_resolution="224x224",
            normalization="ImageNet (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])",
            classes=["FAKE", "REAL"],
            score_type="uncalibrated_model_score",
            description=(
                "Dual-stream CNN combining spatial EfficientNet-B4 and SRM frequency "
                "residual Xception stream trained on 140k faces (StyleGAN2 vs FFHQ)."
            ),
        ),
        router={
            "status": "loaded" if engine.image_type_router is not None else "unavailable",
            "mode": "shadow" if engine.shadow_mode else "disabled",
            "backbone": "DINOv2 (facebook/dinov2-base, frozen 768-d)",
            "classifier": "LogisticRegression (L2, C=10.0)",
            "classes": [
                "REAL",
                "STYLEGAN_GAN",
                "DIFFUSION",
                "FACE_SWAP",
                "INPAINTING",
                "OTHER_SYNTHETIC",
                "UNKNOWN",
            ],
            "rejection_threshold": 0.45,
            "routing_strategy": engine.get_specialist_routing_map(),
        },
        default_model="face_ensemble" if ensemble_mode else "authenticity" if image_mode else "efficientnet",
        face_detector="SCRFD",
        device=str(engine.device),
        cuda_available=torch.cuda.is_available(),
        default_uncertainty_threshold=DEFAULT_UNCERTAINTY_THRESHOLD,
    )


@app.post(
    "/predict/image",
    response_model=PredictionResponseSchema,
    responses={
        400: {"model": ErrorResponseSchema, "description": "Invalid image or unreadable payload"},
        503: {"model": ErrorResponseSchema, "description": "Model engine unready"},
    },
    summary="DeepFake Authenticity Detection for Image Uploads",
    tags=["Inference"],
)
async def predict_image_upload(
    request: Request,
    file: UploadFile = File(..., description="Image file to analyze (JPEG, PNG, WEBP, BMP)"),
    uncertainty_threshold: float = Query(
        DEFAULT_UNCERTAINTY_THRESHOLD,
        ge=0.50,
        le=1.00,
        description="Minimum confidence score to assign REAL or FAKE. Predictions below this threshold are labeled INCONCLUSIVE.",
    ),
    include_gradcam: bool = Query(
        False,
        description="Whether to generate and include Grad-CAM spatial attribution heatmaps and overlays.",
    ),
    explain: Optional[bool] = Query(
        None,
        description="Alias for include_gradcam (e.g. explain=true).",
    ),
    engine: DeepFakeInferenceEngine = Depends(get_engine),
):
    """
    Analyzes an uploaded image for deepfake or AI manipulation:
    1. Validates the uploaded file format and decodes image bytes.
    2. Finds human faces and checks their quality. Zero detections return NO_FACE.
    3. Returns one verdict, per-face diagnostics and optional Grad-CAM overlays.
    """
    # 1. Validate Content-Length header if present
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > DEFAULT_MAX_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=(
                        f"Upload size ({content_length} bytes) exceeds the maximum allowed limit "
                        f"of {DEFAULT_MAX_UPLOAD_BYTES} bytes (15 MB)."
                    ),
                )
        except ValueError:
            pass

    # 2. Validate file extension if filename is present
    filename = file.filename or ""
    suffix = Path(filename).suffix.lower()
    if suffix and suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported file format '{suffix}'. "
                f"Supported image extensions: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            ),
        )

    # 3. Validate MIME type if provided and not generic
    if file.content_type and file.content_type not in SUPPORTED_MIME_TYPES:
        if not file.content_type.startswith("image/"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Uploaded file MIME type '{file.content_type}' is not a recognized image format.",
            )

    # 4. Read image bytes and enforce payload limit
    try:
        image_bytes = await file.read()
    except Exception as err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to read upload payload: {err}",
        )

    if not image_bytes or len(image_bytes) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty (0 bytes).",
        )

    if len(image_bytes) > DEFAULT_MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=(
                f"Upload payload size ({len(image_bytes)} bytes) exceeds the maximum allowed limit "
                f"of {DEFAULT_MAX_UPLOAD_BYTES} bytes (15 MB)."
            ),
        )

    # 5. Acquire concurrency slot (bounded semaphore + queue limit)
    limiter = get_limiter()
    if not await limiter.acquire():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Server inference queue is currently at maximum capacity. Please retry shortly.",
            headers={"Retry-After": "5"},
        )

    # 6. Perform inference off the async event loop
    try:
        should_gradcam = bool(explain) if explain is not None else bool(include_gradcam)
        async with limiter.semaphore:
            result = await asyncio.to_thread(
                engine.predict_image,
                image_input=image_bytes,
                model_name="efficientnet",
                uncertainty_threshold=uncertainty_threshold,
                include_gradcam=should_gradcam,
            )
    except ImageTooLargeError as err:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(err),
        )
    except InvalidImageError as err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid or unsupported image file: {err}",
        )
    except ValueError as err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(err),
        )
    except Exception as err:
        logger.exception("Unexpected error during image inference:")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference execution failed: {err}",
        )
    finally:
        limiter.release()

    return result.to_dict()


if __name__ == "__main__":
    uvicorn.run(
        "src.api.app:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
    )
