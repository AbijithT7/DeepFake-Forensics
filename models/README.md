# Models

Runtime checkpoints required by `DeepFakeInferenceEngine`:

| File / Directory | Role |
| --- | --- |
| `scrfd_500m.onnx` | SCRFD-500M face detector |
| `efficientnet_b0_best.pth` | EfficientNet-B0 StyleGAN check & Grad-CAM backbone |
| `image_classifier.npz` | Calibrated `v4` 2-view CommunityForensics-ViT head |
| `face_ensemble.npz` | Calibrated face authenticity & portrait context ViT heads |
| `community_forensics/` | Cached `buildborderless/CommunityForensics-DeepfakeDet-ViT` weights |

Populate `community_forensics/` and verify all local weights with:

```bash
python scripts/download_pretrained.py
```
