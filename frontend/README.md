# Frontend (`DeepTrace`)

React + Vite single-page interface for uploading images, inspecting per-face verdicts, viewing Grad-CAM overlays, and exporting PDF/JSON reports.

## Development & Build

```bash
npm install
npm run dev      # local dev server (proxies or targets VITE_API_BASE_URL)
npm run build    # outputs production bundle to frontend/dist/
```

The FastAPI server (`src.api.app:app`) automatically serves `frontend/dist/` at `/` when built.
