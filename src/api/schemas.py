"""Pydantic schemas for DeepFake Forensics FastAPI endpoints."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class FacePredictionSchema(BaseModel):
    """Prediction outcome for a detected face or whole-image verdict."""

    face_id: int = Field(..., description="1-indexed face ID (0 for whole-image or NO_FACE)")
    label: str = Field(..., description="REAL, FAKE, INCONCLUSIVE, or NO_FACE")
    score: Optional[float] = Field(None, description="Confidence score in [0, 1] or null if INCONCLUSIVE/NO_FACE")
    score_type: str = Field("uncalibrated_model_score", description="Uncalibrated model confidence score")
    box: Optional[List[int]] = Field(None, description="Bounding box [x, y, width, height]")
    probabilities: Optional[Dict[str, float]] = Field(None, description="FAKE / REAL probability map")
    reason: Optional[str] = Field(None, description="Explanation when INCONCLUSIVE or NO_FACE")
    face_crop_base64: Optional[str] = Field(None, description="Base64 data URL of face crop")
    gradcam_heatmap_base64: Optional[str] = Field(None, description="Base64 data URL of Grad-CAM heatmap")
    gradcam_overlay_base64: Optional[str] = Field(None, description="Base64 data URL of Grad-CAM overlay")
    portrait_context: Optional[Dict[str, Any]] = Field(None, description="CommunityForensics-ViT full-image context head")
    authenticity: Optional[Dict[str, Any]] = Field(None, description="CommunityForensics-ViT face-crop authenticity head")
    community_vit: Optional[Dict[str, Any]] = Field(None, description="CommunityForensics-ViT pretrained raw head")
    efficientnet: Optional[Dict[str, Any]] = Field(None, description="EfficientNet-B0 StyleGAN/Grad-CAM specialist")
    prediction_scope: str = Field("face", description="face or image")
    quality_reason: Optional[str] = Field(None, description="Face quality rejection reason if unusable")
    verdict_details: Optional[Dict[str, Any]] = Field(None, description="Cutout flag, threshold, and adjusted scores")
    fusion: Optional[Dict[str, Any]] = Field(None, description="Fusion policy and evidence face metadata")
    combined_result: Optional[Dict[str, Any]] = Field(None, description="Unified forensic decision details")
    verdict_source: Optional[str] = Field(None, description="Verdict engine source identifier")
    verdict_engine: Optional[str] = Field(None, description="Active verdict engine identifier")
    verdict_reason: Optional[str] = Field(None, description="Reason code for the verdict")
    available_scores: Optional[Dict[str, float]] = Field(None, description="Adjusted per-signal FAKE scores")
    unavailable_models: Optional[List[str]] = Field(None, description="Signals unavailable during evaluation")


class PredictionResponseSchema(BaseModel):
    """Structured response for POST /predict/image."""

    status: str = Field(..., description="success, inconclusive, or no_face_detected")
    faces_detected: int = Field(..., description="Total human faces detected")
    model_name: str = Field(..., description="Unified forensic pipeline name")
    execution_device: str = Field(..., description="Active device (cpu or cuda)")
    uncertainty_threshold: float = Field(..., description="Minimum confidence required for REAL or FAKE")
    message: Optional[str] = Field(None, description="Summary message")
    final_prediction: FacePredictionSchema = Field(..., description="Combined whole-image verdict")
    predictions: List[FacePredictionSchema] = Field(..., description="Per-face predictions")
    verdict_source: Optional[str] = Field("unified_forensics", description="Verdict source identifier")
    active_verdict_engine: Optional[str] = Field("unified_forensics", description="Active verdict engine ID")
    verdict: Optional[str] = Field(None, description="REAL, FAKE, INCONCLUSIVE, or NO_FACE")
    verdict_reason: Optional[str] = Field(None, description="Detailed reason for overall verdict")
    available_scores: Optional[Dict[str, float]] = Field(None, description="Available forensic scores for evidence face")
    unavailable_models: Optional[List[str]] = Field(None, description="Unavailable model signals")


class HealthResponseSchema(BaseModel):
    """Structured response for GET /health."""

    status: str = Field(..., description="healthy or degraded")
    active_verdict_engine: str = Field("unified_forensics", description="Active verdict engine")
    face_ensemble_loaded: bool = Field(False, description="Calibrated face_ensemble.npz availability")
    portrait_context_loaded: bool = Field(..., description="Portrait context ViT head availability")
    authenticity_loaded: bool = Field(..., description="Face authenticity ViT head availability")
    all_specialists_loaded: bool = Field(..., description="Whether all core models are loaded")
    primary_model_loaded: bool = Field(..., description="EfficientNet-B0 availability")
    community_vit_loaded: bool = Field(..., description="CommunityForensics-ViT availability")
    primary_model: str = Field(..., description="Primary CNN specialist name")
    face_detector: str = Field(..., description="Face detector name")
    device: str = Field(..., description="Active execution device")
    cuda_available: bool = Field(..., description="CUDA availability")


class ModelDetailSchema(BaseModel):
    """Metadata for a single loaded model."""

    name: str
    checkpoint: str
    status: str
    input_resolution: str
    normalization: str
    classes: List[str]
    score_type: str
    description: str


class ModelsInfoResponseSchema(BaseModel):
    """Structured response for GET /models/info."""

    active_verdict_engine: str = "unified_forensics"
    decision_rule: Dict[str, Any]
    authenticity_model: ModelDetailSchema
    portrait_context_model: ModelDetailSchema
    community_vit_model: ModelDetailSchema
    primary_model: ModelDetailSchema
    specialist_thresholds: Dict[str, float] = Field(default_factory=dict)
    default_model: str = "unified_forensics"
    face_detector: str
    device: str
    cuda_available: bool
    default_uncertainty_threshold: float


class ErrorResponseSchema(BaseModel):
    """Standard error payload."""

    detail: str
