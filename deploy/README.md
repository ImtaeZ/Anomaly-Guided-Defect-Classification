---
title: Pill Defect Inspection
emoji: 💊
colorFrom: teal
colorTo: slate
sdk: docker
app_port: 7860
pinned: false
---

# Pill Defect Inspection (ONNX + FastAPI)

Production-style demo of the **PatchCore (DINOv2) + OpenCLIP** two-stage pill defect inspection pipeline, exported to **ONNX Runtime** and served via **FastAPI + Uvicorn**.

## Local Run

1. From the repository root, export the ONNX models, FAISS index, SVM, and preset images:
   ```bash
   python scripts/export_demo.py
   ```
2. Build and run with Docker:
   ```bash
   cd deploy
   docker build -t pill-demo .
   docker run -p 7860:7860 pill-demo
   ```
   Open `http://127.0.0.1:7860`.

## Deploying to Hugging Face Spaces

1. Create a new **Docker** Space on Hugging Face.
2. Run `python scripts/export_demo.py` so `deploy/artifacts/` and `deploy/app/static/presets/` are populated.
3. Push the `deploy/` directory to your Hugging Face Space remote (with Git LFS enabled for `*.onnx`, `*.faiss`, and `*.pkl`):
   ```bash
   git subtree push --prefix deploy <hf-space-remote> main
   ```
   *(Or initialize a git repo inside `deploy/`, run `git lfs install`, and push directly to your HF Space.)*

## Dec-48's Google Cloud Run Deployment
 - current workspace : `deploy/`
 - gcloud run deploy pill --source . --region asia-southeast1 --cpu 4 --memory 4Gi --set-env-vars OMP_NUM_THREADS=4,ORT_INTRA_OP_THREADS=4 --min-instances 1 --max-instances 3 --allow-unauthenticated