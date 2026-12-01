"""Download and verify runtime model weights for DeepFake Forensics.

Usage:
    python scripts/download_pretrained.py
    python scripts/download_pretrained.py --verify
"""

import argparse
import os
from pathlib import Path
import sys

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.image_detection.community_forensics_vit import (
    DEFAULT_COMMUNITY_VIT_CACHE,
    MODEL_REVISION,
    REPO_ID,
    CommunityForensicsViTDetector,
)

REQUIRED_LOCAL_WEIGHTS = (
    PROJECT_ROOT / "models" / "scrfd_500m.onnx",
    PROJECT_ROOT / "models" / "efficientnet_b0_best.pth",
    PROJECT_ROOT / "models" / "image_classifier.npz",
    PROJECT_ROOT / "models" / "face_ensemble.npz",
)


def verify_local_weights() -> bool:
    missing = [p for p in REQUIRED_LOCAL_WEIGHTS if not p.exists()]
    if missing:
        for path in missing:
            print(f"[MISSING] {path.relative_to(PROJECT_ROOT)}")
        return False
    for path in REQUIRED_LOCAL_WEIGHTS:
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"[OK] {path.relative_to(PROJECT_ROOT)} ({size_mb:.2f} MB)")
    return True


def download_community_vit() -> None:
    print(f"Fetching {REPO_ID} (rev={MODEL_REVISION[:12]}) into {DEFAULT_COMMUNITY_VIT_CACHE} ...")
    detector = CommunityForensicsViTDetector(cache_dir=DEFAULT_COMMUNITY_VIT_CACHE, local_files_only=False)
    print(f"[OK] CommunityForensicsViT ready on {detector.device}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and verify DeepFake Forensics runtime models.")
    parser.add_argument("--verify", action="store_true", help="Only verify local files without downloading from HF.")
    args = parser.parse_args()

    local_ok = verify_local_weights()
    if args.verify:
        if DEFAULT_COMMUNITY_VIT_CACHE.exists():
            CommunityForensicsViTDetector(cache_dir=DEFAULT_COMMUNITY_VIT_CACHE, local_files_only=True)
            print(f"[OK] Cached CommunityForensicsViT verified at {DEFAULT_COMMUNITY_VIT_CACHE}")
        else:
            print(f"[MISSING] {DEFAULT_COMMUNITY_VIT_CACHE.relative_to(PROJECT_ROOT)}")
            local_ok = False
        return 0 if local_ok else 1

    download_community_vit()
    return 0 if local_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
