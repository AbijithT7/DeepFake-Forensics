"""Learn a single binary decision from the detectors' scores on the same face."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import expit, logit


FACE_ENSEMBLE_PATH = Path(__file__).resolve().parents[2] / "models" / "face_ensemble.npz"
SCORE_KEYS = ("authenticity", "portrait_context", "efficientnet", "vit", "community_vit", "sbi", "hybrid_srm")


def score_features(scores):
    """Convert bounded fake scores, including rounded zeros and ones, to log odds."""
    return logit(np.clip(scores, 1e-4, 1 - 1e-4))


@dataclass(frozen=True)
class FaceEnsemble:
    weights: np.ndarray
    intercept: float

    @classmethod
    def load(cls, path=FACE_ENSEMBLE_PATH):
        with np.load(path, allow_pickle=False) as model:
            if model["score_keys"].tolist() != list(SCORE_KEYS):
                raise ValueError("Face ensemble inputs do not match the detector scores.")
            weights = model["ensemble_weights"].astype(float)
            intercept = float(model["ensemble_intercept"].item())
        if weights.shape != (len(SCORE_KEYS),) or not np.isfinite(weights).all() or not np.isfinite(intercept):
            raise ValueError("Invalid face ensemble coefficients.")
        return cls(weights, intercept)

    def predict_fake(self, scores: dict[str, float]) -> float:
        features = score_features([scores[key] for key in SCORE_KEYS])
        return float(expit(self.intercept + self.weights @ features))
