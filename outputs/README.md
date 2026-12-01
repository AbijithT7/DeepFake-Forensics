# Outputs

Generated evaluation reports and optional runtime artifacts:

- `outputs/image_accuracy/face_ensemble/` — Benchmark reports (`summary.json`, `report.md`, `predictions.csv`) on `datasets/image_classifier/test.csv`.
- `outputs/gradcam/` — Optional Grad-CAM exports saved during manual pipeline inspection.
- `outputs/web_sessions/` & `outputs/test_crops/` — Ephemeral per-request crops/overlays when `save_outputs=True`.
