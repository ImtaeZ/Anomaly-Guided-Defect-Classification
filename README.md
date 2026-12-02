# Anomaly-Guided Defect Classification

PatchCore anomaly detection extended to compare the original WideResNet-50 CNN backbone against Vision Transformers (`dinov2`, `vit`, `swin`) on MVTec AD.

Given only normal training images, PatchCore builds a FAISS memory bank of patch embeddings and outputs an anomaly score and a pixel-level heatmap for each test image.

## Project Structure

```text
Anomaly-Guided-Defect-Classification/
├── src/
│   ├── core/
│   │   ├── backbones.py   # backbone registry + default layers & embed dims
│   │   ├── hooks.py       # layer hooks + ViT/Swin 4D spatial adapter
│   │   ├── detector.py    # PatchCore & PatchMaker
│   │   ├── nn_search.py   # FAISS memory bank & k-NN scorer
│   │   ├── pooling.py     # feature pooling & heatmap upsampling
│   │   └── sampler.py     # greedy coreset subsampling
│   ├── datasets/
│   │   └── mvtec.py       # MVTec AD dataset loader
│   ├── evaluation/        # AUROC metrics, device/seed helpers, plots
│   └── runner.py          # training and evaluation workflow
├── scripts/
│   ├── train_patchcore.py     # build memory bank + score test set
│   └── evaluate_patchcore.py  # score test set using a saved model
├── tests/                 # offline pytest suite
├── docs/                  # project guide (Typst + TikZ diagrams)
├── data/baselines/        # original PatchCore paper CSV results
└── requirements.txt
```

## Setup

Create a Python environment (conda or `venv`), install dependencies, and run the offline tests:

```bash
# Option 1: conda
conda create -n agdc python=3.11 -y
conda activate agdc

# Option 2: venv
python -m venv .venv
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
pytest -v
```

`pytest` uses synthetic images offline and checks all four backbones, the ViT/Swin adapter, save/load, and both scripts.

## Dataset

Download the [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) `pill` category (Fisherman's Friend lozenges) and place it under `data/mvtec/`:

```text
data/mvtec/
└── pill/
    ├── train/
    │   └── good/              # normal images only (used to build memory bank)
    ├── test/
    │   ├── good/              # normal test images (label = 0)
    │   ├── crack/             # defect folders (label = 1, separated by defect type)
    │   └── scratch/           # ...other defect folders
    └── ground_truth/
        ├── crack/             # black-and-white pixel masks marking defect locations
        └── scratch/           # (used only to compute pixel-level AUROC)
```

## Usage

### 1. Train

Fits the PatchCore memory bank on `train/good/`, then scores `test/` automatically. Default layers, embedding size, and device (`cuda` if available, else `cpu`) are picked from `--backbone`.

```bash
python scripts/train_patchcore.py \
  --backbone dinov2 \
  --data-dir data/mvtec \
  --category pill \
  --save-model \
  --save-heatmaps
```

```bash
# (Optional) If you want reproduce all the backbones at once
for b in wideresnet50 dinov2 vit swin; do
  python scripts/train_patchcore.py \
    --backbone $b --data-dir data/mvtec --category pill \
    --save-model --save-heatmaps
done
```

- `--backbone`: `wideresnet50`, `dinov2`, `vit`, or `swin`
- `--data-dir` / `--category`: MVTec root folder and class name
- `--save-model`: saves FAISS index and config for later reuse
- `--save-heatmaps`: optional, saves input / mask / heatmap PNGs

**Output** under `results/<backbone>_<category>/`:
- `results.csv` — `instance_auroc`, `full_pixel_auroc`, and `anomaly_pixel_auroc`
- `model/` — `nnscorer_search_index.faiss` and `patchcore_params.pkl`
- `heatmaps/` — side-by-side PNG comparisons

### 2. Evaluate a saved model

Runs inference on `test/` using a previously saved `model/` folder without rebuilding the memory bank.

```bash
python scripts/evaluate_patchcore.py \
  --model-dir results/dinov2_pill/model \
  --data-dir data/mvtec \
  --category pill \
  --output-dir eval_results
```

- `--model-dir`: `model/` folder created by `--save-model`
- `--output-dir`: where `results.csv` (and optional `heatmaps/`) are written

Run `python scripts/train_patchcore.py --help` to see all flags (`--resize`, `--imagesize`, `--coreset-ratio`, `--device`, `--layers`, `--embed-dim`).

### 3. Classify pill defects with CLIP

After installing `requirements.txt`, evaluate a saved `pill` PatchCore model with `--clip`:

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_patchcore.py --model-dir results/dinov2_pill/model --data-dir data/mvtec --category pill --output-dir eval_results --clip
```

Use the same `--resize` and `--imagesize` as the PatchCore training run. The first CLIP run downloads the OpenAI ViT-B/32 checkpoint. The evaluator thresholds each PatchCore heatmap, maps the padded box back to the original image, and ranks seven MVTec `pill` defect prompts against the crop.

`clip_predictions.csv` records the image, ground-truth label, raw PatchCore score, status, predicted defect, cosine similarity, and original-image crop coordinates. `--clip-roi-threshold` and `--clip-roi-margin` adjust the crop. By default, all test images with a usable region receive a candidate defect label. For an anomaly gate, set `--clip-anomaly-threshold` to a raw PatchCore score chosen on separate validation data. The logged defect top-1 metric counts skipped defective images in its denominator.

## Backbones

| `--backbone` | Type | Default layers | Embed dim |
| :--- | :--- | :--- | :--- |
| `wideresnet50` | CNN baseline | `layer2`, `layer3` | `1024` |
| `dinov2` | Self-supervised ViT (Small/14) | `blocks.7`, `blocks.11` | `384` |
| `vit` | Supervised ViT (Base/16) | `blocks.7`, `blocks.11` | `768` |
| `swin` | Hierarchical Transformer (Base) | `layers.1`, `layers.2` | `512` |

## Docs

See [docs/project_guide.pdf](docs/project_guide.pdf) for a short walkthrough of PatchCore, the Transformer backbone changes, and the original CLIP and live demo plan.

To rebuild the diagrams and PDF after editing `docs/project_guide.typ` or `docs/diagrams/*.tex`:

```bash
for f in docs/diagrams/*.tex; do
  name=$(basename "$f" .tex)
  pdflatex -interaction=nonstopmode -output-directory=docs/diagrams "$f"
  pdftoppm -png -r 300 -singlefile "docs/diagrams/${name}.pdf" "docs/diagrams/${name}"
  rm -f "docs/diagrams/${name}".{aux,log,pdf}
done
typst compile docs/project_guide.typ docs/project_guide.pdf
```
