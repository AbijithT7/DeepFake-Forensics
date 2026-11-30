# Brag Plan: DeepTrace (DeepFake Forensics)

## What is this app?
DeepTrace (DeepFake Forensics) is a modular, multi-specialist deepfake detection platform that classifies photographs and AI-generated images as `REAL`, `FAKE`, or `INCONCLUSIVE` with SCRFD face localization, five specialist detectors, and Grad-CAM visual explainability.

## The angle
An Apple-style, dark-mode forensic product launch film. Instead of generic AI hype, it showcases the real engineering: five complementary detectors, face-first SCRFD localization, and transparent Grad-CAM attention maps—rendered in the app's own `#10120f` / `#c3f550` visual identity.

## Hook (first 2-3 seconds)
A slow, dramatic reveal of the classical marble sculpture (`sculpture.webp`) framed by an animated `#c3f550` forensic targeting reticle and scan line, introducing **DeepTrace** and the hero line: **"Look beyond the surface."**

## Key moments (the middle)
- **The Problem**: StyleGAN, Diffusion, Face Swaps, and Inpainting—generalist detectors suffer from cross-manipulation blind spots.
- **The Product**: The actual DeepTrace interface—capability strip, interactive sample portrait explorer, and dark forensic aesthetic.
- **Feature Showcase**: Live user flow from sample selection → `FAKE` verdict & specialist scores → Grad-CAM attention heatmap (`example-face.jpg`, `example-attention.jpg`, `example-overlay.jpg`).
- **Technical Overview**: Clean animated architecture diagram of SCRFD (ONNX), the 5 specialist detectors, DINOv2 typology router, FastAPI + PyTorch backend, and React + Vite frontend.

## Outro / punchline
Return to the main DeepTrace interface and hero visual with the closing tagline: **"Examine a face. Explore the evidence. See what the pixels reveal."**

## User flow worth showing
Select sample portrait → Run multi-specialist analysis → Inspect `FAKE` verdict & per-model table → Explore Grad-CAM attention overlay.

## Tone
- Preset: `polished` (with `cinematic` scale)
- Creative direction: Apple-style dark-mode forensic product launch
- Interpretation: Confident, restrained pacing with smooth camera zooms, crisp typography, and zero clutter.

## Format: landscape — 1920x1080 (30fps)
## Duration: 50s (explicitly requested 45–60s showcase)

## Visual identity (from the project)
- Background: `#10120f`
- Surface: `#191c17` / `#22261e`
- Accent: `#c3f550`
- Text: `#f1f3ec` (muted: `#a9b09f`)
- Danger / Fake: `#ff8984`
- Display font: `Outfit`
- Body font: `Manrope`
- Strongest visual element: `sculpture.webp` with animated forensic reticle, plus the Grad-CAM 3-panel evidence grid.

## Share copy (draft)
Introducing DeepTrace (DeepFake Forensics): multi-specialist deepfake detection with SCRFD face localization, five complementary detectors, and Grad-CAM visual evidence.

## Audio direction
- Role: Cinematic support
- Music: `happy-beats-business-moves-vol-10-by-ende-dot-app.mp3` (modern, clean, driving electronic/corporate bed)
- Music treatment: Smooth fade-in (0.8s), steady bed at 0.35 volume, gentle fade-out over the final 2.5s.
- SFX posture: Sparse, motion-matched UI clicks and subtle whooshes/impacts on major scene transitions.
- Restraint rule: Keep SFX subtle; never overpower the visual clarity.

## Storyboard

### Scene 1 — Introduction — 7s (0s–7s)
Dark `#10120f` canvas. Subtle `#c3f550` radial glow. `sculpture.webp` fades in with animated forensic reticle & scan line. Title **DeepTrace** (*DeepFake Forensics*) and tagline **"Look beyond the surface."**
- Sequential/interaction: Reticle locks onto face, scan line sweeps, title & tagline settle.
- Transition mood: soft → Scene 2

### Scene 2 — The Problem — 7s (7s–14s)
Minimalist typography: **"Synthetic media isn't one problem."** Four clean cards animate in: `STYLEGAN`, `DIFFUSION`, `FACE SWAP`, `INPAINTING` — showing why single generalist models miss cross-manipulation artifacts.
- Sequential/interaction: 4 paradigm cards stagger in cleanly.
- Transition mood: clean → Scene 3

### Scene 3 — The Product — 9s (14s–23s)
Reveal the actual **DeepTrace** web application UI frame. Smooth camera pan and zoom across the hero section, the 4-pillar capability strip (`Face-first analysis`, `Five perspectives`, `Visible evidence`, `The complete picture`), and the interactive Sample Portrait viewer.
- Sequential/interaction: Smooth camera zoom/pan across real UI elements.
- Transition mood: clean → Scene 4

### Scene 4 — Feature Showcase — 11s (23s–34s)
Demonstrate the working analysis flow: Results screen (`"The results are in."`, `FAKE` verdict badge, score, faces detected) transitioning to the Explainability view (`"See what the model sees."`) with `example-face.jpg`, `example-attention.jpg`, and `example-overlay.jpg`.
- Sequential/interaction: Verdict badge pops in, then 3-panel Grad-CAM evidence grid reveals left-to-right.
- Transition mood: clean → Scene 5

### Scene 5 — Technical Overview — 9s (34s–43s)
Clean animated architecture diagram: Input Image → **SCRFD 500M (ONNX)** → **5 Specialist Detectors** (EfficientNet-B0, Original ViT, Community Forensics ViT, SBI EfficientNet-B4, Hybrid SRM) + **DINOv2 Router** → **FastAPI + PyTorch** → **React + Vite**.
- Sequential/interaction: Pipeline nodes and connecting lines animate sequentially.
- Transition mood: soft → Scene 6

### Scene 6 — Final Reveal — 7s (43s–50s)
Return to the main DeepTrace hero composition with **DeepTrace** (*DeepFake Forensics*) and closing tagline: **"Examine a face. Explore the evidence. See what the pixels reveal."**
- Sequential/interaction: Clean settle and hold for final 2.5s.

**Music mood for this video:** polished / modern electronic
**Audio summary:** A clean, modern electronic bed with subtle UI accents that supports a confident 50-second product launch.
