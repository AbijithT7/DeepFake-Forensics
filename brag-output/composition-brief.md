# Hyperframes Composition Brief: DeepTrace (DeepFake Forensics)

## Objective
Create a 50-second, 1920x1080 (30fps) Apple-style dark-mode product launch video for DeepTrace (DeepFake Forensics).

## Output
- Composition directory: `brag-output/composition/`
- Rendered video: `brag-output/brag.mp4`
- Format: landscape — 1920x1080 (30fps)
- Duration: 50s

## Source Material
- Project root: `C:\Users\abijith\Desktop\PROJECTS\DeepFake-Forensics`
- Primary files read: `README.md`, `frontend/src/pages/LandingPage.jsx`, `frontend/src/pages/ResultsPage.jsx`, `frontend/src/pages/ExplainabilityPage.jsx`, `frontend/src/index.css`
- Product name: DeepTrace (DeepFake Forensics)
- Tagline: "Look beyond the surface." / "Deepfake forensics, made clear."
- Key UI/visuals: `sculpture.webp` with forensic reticle, 4-pillar capability strip, Results verdict panel, 3-panel Grad-CAM evidence (`example-face.jpg`, `example-attention.jpg`, `example-overlay.jpg`).

## Creative Direction
- Tone preset: `polished`
- Creative direction: Apple-style dark-mode forensic product launch
- Visual Identity:
  - Background: `#10120f`
  - Surface: `#191c17`, `#22261e`
  - Text: `#f1f3ec`, Muted: `#a9b09f`
  - Accent: `#c3f550`
  - Danger: `#ff8984`
  - Display font: `Outfit` (`assets/fonts/outfit-latin.woff2`)
  - Body font: `Manrope` (`assets/fonts/manrope-latin.woff2`)

## Storyboard Summary (50s total)
1. **Introduction (0–7s)**: Dark `#10120f` canvas, `sculpture.webp` with animated `#c3f550` reticle & scan line, DeepTrace title & "Look beyond the surface."
2. **The Problem (7–14s)**: "Synthetic media isn't one problem." + 4 paradigm cards (`STYLEGAN`, `DIFFUSION`, `FACE SWAP`, `INPAINTING`).
3. **The Product (14–23s)**: Actual DeepTrace UI showcase with smooth camera zoom/pan across hero, capability strip, and sample portrait viewer.
4. **Feature Showcase (23–34s)**: Results screen (`FAKE` verdict, score, faces detected) → Explainability Grad-CAM 3-panel grid (`example-face.jpg`, `example-attention.jpg`, `example-overlay.jpg`).
5. **Technical Overview (34–43s)**: Clean animated architecture diagram (SCRFD 500M ONNX → 5 Specialist Detectors + DINOv2 Router → FastAPI + PyTorch → React + Vite).
6. **Final Reveal (43–50s)**: Return to main product interface, DeepTrace logo & closing tagline: "Examine a face. Explore the evidence. See what the pixels reveal."

## Audio
- Music: `assets/music/happy-beats-business-moves-vol-10-by-ende-dot-app.mp3`
- Volume: 0.35, fade-in 0.8s, fade-out 2.5s at end.
