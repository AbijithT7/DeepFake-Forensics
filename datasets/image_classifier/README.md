# Face ensemble and image authenticity classifier

The default face ensemble evaluates usable SCRFD crops. Its crop head learns from the training split, using original crops and a quality-80 JPEG view. A contextual head trained on the same project's development data pairs each usable crop with its portrait frame. Logistic regression combines seven detector scores using 483 single-face validation images. The crop classifier used 2,293 training images. Both classification heads and the combiner share one deployed checkpoint. The test split is reserved for evaluation.

```sh
python scripts/train_face_ensemble.py datasets/image_classifier/manifest.csv
python -m src.evaluation.evaluate_external_dataset datasets/image_classifier/test.csv --output-dir outputs/image_accuracy/face_ensemble
```

## Face ensemble results

The test manifest contains 875 images. SCRFD found no face in 242. All detected faces failed quality checks in another 63. The following comparison covers the same 570 uploads with at least one usable face at the default 0.60 threshold.

| Detector | Correct | Real labeled fake | Fake labeled real | Inconclusive | Accuracy when classified |
| --- | ---: | ---: | ---: | ---: | ---: |
| Earlier v4 | 549 | 6 | 10 | 5 | 97.2% |
| Face ensemble | 545 | 6 | 3 | 16 | 98.4% |

Counting inconclusive results as misses gives 95.6% for the face ensemble and 96.3% for v4 on these images. The project-labeled fake cutout `frontend/samples/fake_face_sample.png` still receives a real verdict. The bundled `fake_sample.jpg`, `real_sample.jpg` and `trump.jpg` receive their labeled outcomes. [Evaluation report](../../outputs/image_accuracy/face_ensemble/report.md) · [Per-image results](../../outputs/image_accuracy/face_ensemble/predictions.csv)

## Earlier whole-image classifier

The earlier v4 engine scores each uploaded image with a fitted classifier on frozen Community Forensics ViT features. When SCRFD finds a usable face, the classifier also receives features from the largest usable crop. EfficientNet-B0 and Hybrid SRM can flag another manipulated face if they both reach 0.95 on that face. The image needs a winning class score of 0.60 for a decision at the default operating point. The scores are uncalibrated.

On a single portrait, agreement between both face specialists on a genuine face can reduce the score attributed to StyleGAN. This correction only redistributes the part of the fitted classifier's output assigned to the RVF10K photograph and StyleGAN groups. Other sources retain their scores. The API exposes the original classifier scores in `final_prediction.authenticity` and the adjusted fake score in `final_prediction.fusion.image_fake_score`.

## Historical v4 held-out results

Both engines analyzed the same 875 original images at the default operating point. Strict accuracy counts an inconclusive answer as a miss. The v3 decision rule returned 805 inconclusive answers and could only make a positive identification of a fake.

| Test group | Images | Previous v3 correct | Historical v4 correct |
| --- | ---: | ---: | ---: |
| Genuine photos and fully generated images | 637 | 48 (7.5%) | 616 (96.7%) |
| Matched original portraits and face swaps | 238 | 4 (1.7%) | 207 (87.0%) |
| **All images** | **875** | **52 (5.9%)** | **823 (94.1%)** |

| Ground truth | Labeled real | Labeled fake | Inconclusive |
| --- | ---: | ---: | ---: |
| 510 real photographs | 482 | 20 | 8 |
| 365 generated or manipulated images | 20 | 341 | 4 |

V4 identified 243 of 246 fully generated images and 98 of 119 face swaps. All 120 reserved CelebA portraits received a real verdict. Training and test include several of the same collections. The counts measure performance on these sources and image formats. [V4 predictions](../../outputs/image_accuracy/v4/predictions.csv) · [V3 predictions](../../outputs/image_accuracy/v3/predictions.csv) · [Results by subset](../../outputs/image_accuracy/v4/summary.json)

For a compression check, 112 of the scene images were exported at JPEG quality 80 and uploaded through `POST /predict/image` under the same filename. These were the first 56 real scenes and the first eight scenes from each of seven generators in manifest order. The detector got 107 of the originals right and 93 of the JPEG exports right. The exports are separate from the 875-image accuracy calculation.

The upload endpoint correctly labeled both bundled photographs and `fake_sample.jpg`. It labeled the project-supplied fake `fake_face_sample.png` as real. Transparent pixels are composited on white before scoring.

## Training and validation

The training split has 3,880 images and validation has 887. Each original and its quality-80 JPEG stay in the same split. Training gives equal total weight to real and fake examples and balances the sources within each class. The classifier learns one output per source and class, then sums the outputs by class. Regularization is selected by strict accuracy on validation, with an abstention counted as a miss.

- The router manifest supplies FFHQ photographs, StyleGAN faces, Stable Diffusion portraits and BitMind face swaps. Only its training and validation splits enter fitting. [Router manifest](../image_type_router/manifest.csv)
- Tiny GenImage supplies photographs and images from ADM, GLIDE, Midjourney, Stable Diffusion 1.5, VQDM and Wukong. The first training shard supplies development images. BigGAN is held out of local fitting. The GenImage test scenes come from the first validation shard. File stems give zero-based shard row indices. [Tiny GenImage revision](https://huggingface.co/datasets/TheKernel01/Tiny-GenImage/tree/89c4fe9efd0ebc7ce5c7641ef57d578ccd639c69)
- Labeled Faces in the Wild and CelebA supply genuine portraits. The manifest records LFW filenames and CelebA identity IDs and source filenames. Identities are disjoint between development and test within each collection. CelebA uses the first training shard and reserves a photograph from each of 120 further identities for the false-positive check. [LFW](https://vis-www.cs.umass.edu/lfw/) · [CelebA revision](https://huggingface.co/datasets/flwrlabs/celeba/tree/2d738f56e0e7f925ea36ae7c808ea925264aacec)
- The DeepFakeFace pairs use a genuine IMDB-WIKI photo and its corresponding InsightFace swap. Both receive the same 512×512 resize and quality-90 JPEG export. Each pair stays together, and the held-out pairs have distinct person IDs from the development pairs. [DeepFakeFace revision](https://huggingface.co/datasets/desingh/DeepFakeFace/tree/67a3fb4479f79c21e7a1e843f607dc50f97fcb51)
- The portrait evaluation also includes FACET synthetic portraits and additional Stable Diffusion profession portraits. The FACET collection is held out of local fitting. [FACET synthetic people](https://huggingface.co/datasets/facet/interesting_humans_synthetic) · [Stable Diffusion profession portraits](https://huggingface.co/datasets/sasha/prof_images_blip__runwayml-stable-diffusion-v1-5)

## Reproduce

The fitted weights ship in `models/image_classifier.npz`. The manifests record the local image paths, source items and file hashes. Training and test images are stored separately from the tracked manifests. A fresh checkout needs the source images to repeat the evaluation or refit the model. Inference needs only the fitted weights and model checkpoints.

Run these commands from the repository root using the project Python environment.

```sh
python scripts/download_pretrained.py --model community_vit
python scripts/train_image_classifier.py datasets/image_classifier/manifest.csv refitted_image_classifier.npz
```

Current inference requires a detected face for every engine. The archived v3 and v4 tables record the earlier policies. The evaluator verifies each test file's SHA-256 and reports false positives, strict accuracy, recall for both classes and abstentions. [Training manifest](manifest.csv) · [Test manifest](test.csv)
