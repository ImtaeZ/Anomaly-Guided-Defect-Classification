# Anomaly-Guided Defect Classification (AGDC)

An academic research and full-stack computer vision project extending **PatchCore** (*Towards Total Recall in Industrial Anomaly Detection*) with:
1. **Modern Backbone Architectures:** Self-Supervised Vision Transformers (`DINOv2`), Modern ConvNets (`ConvNeXt`), and Lightweight Edge Backbones (`MobileNetV3` / `EfficientNet`).
2. **Stage-2 Anomaly-Guided Defect Classification:** Using Stage-1 spatial anomaly heatmaps as attention masks over intermediate patch embeddings to classify specific defect types (e.g., *crack*, *scratch*, *color*, *contamination*, *faulty imprint* on MVTec AD `pill`).
3. **Pipeline & Scoring Optimization:** Density-aware neighborhood re-weighting (Paper Eq. 3) and fast approximate nearest-neighbor indexing (`FAISS HNSW` / `IVFPQ`).
4. **Interactive Live Inspection Demo:** FastAPI backend + React frontend supporting live mobile/webcam pill inspection with automatic foreground segmentation and heatmap visualization.

## Project Structure

```text
Anomaly-Guided-Defect-Classification/
├── pyproject.toml              # Package configuration (`agdc`)
├── requirements.txt            # Python dependencies
├── data/
│   └── baselines/              # Official PatchCore paper baseline CSV results
├── src/
│   └── agdc/                   # Core Python package
│       ├── core/               # Detector, backbones, feature aggregation, coreset samplers
│       ├── classification/     # Stage-2 anomaly-guided defect classification
│       ├── datasets/           # MVTec AD and custom dataset loaders
│       ├── preprocessing/      # Live camera pill cropping & background masking
│       └── evaluation/         # Retrieval/classification metrics & visualization utilities
├── scripts/                    # CLI scripts for training, evaluation, and experiments
└── tests/                      # Unit tests (`pytest`)
```

## Quick Start

```bash
# Install package in editable mode
pip install -e .

# Run unit tests
pytest
```
