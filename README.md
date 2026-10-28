# Anomaly-Guided Defect Classification (`agdc`)

Research implementation extending **PatchCore** (*Towards Total Recall in Industrial Anomaly Detection*, CVPR 2022) with modern vision backbones (DINOv2, ConvNeXt, MobileNetV3) and anomaly-guided defect classification.

---

## Installation

```bash
pip install -e .
```

Run unit tests:
```bash
pytest
```

---

## Dataset Setup (MVTec AD)

Place MVTec AD categories (e.g., `pill`) under `data/mvtec/`:
```text
data/mvtec/
└── pill/
    ├── train/
    │   └── good/
    ├── test/
    │   ├── good/
    │   ├── color/
    │   ├── combined/
    │   ├── contamination/
    │   ├── crack/
    │   ├── faulty_imprint/
    │   ├── pill_type/
    │   └── scratch/
    └── ground_truth/
```

---

## Training & Evaluation

### 1. Train & Evaluate PatchCore (`scripts/train_patchcore.py`)

If `-le` (`--layers_to_extract_from`) is omitted, default intermediate layers for the chosen backbone are selected automatically.

**Baseline (`wideresnet50`, layers `layer2`, `layer3`):**
```bash
python scripts/train_patchcore.py --gpu 0 --seed 0 --save_patchcore_model results \
  patch_core -b wideresnet50 --pretrain_embed_dimension 1024 --target_embed_dimension 1024 --patchsize 3 --anomaly_scorer_num_nn 1 \
  sampler -p 0.1 approx_greedy_coreset \
  dataset --resize 256 --imagesize 224 -d pill mvtec data/mvtec
```

**DINOv2 (`dinov2_vits14`, layers `blocks.7`, `blocks.11`):**
```bash
python scripts/train_patchcore.py --gpu 0 --seed 0 --save_patchcore_model results \
  patch_core -b dinov2_vits14 --pretrain_embed_dimension 384 --target_embed_dimension 384 --patchsize 3 --anomaly_scorer_num_nn 1 \
  sampler -p 0.1 approx_greedy_coreset \
  dataset --resize 256 --imagesize 224 -d pill mvtec data/mvtec
```

**ConvNeXt (`convnext_tiny`, layers `stages.1`, `stages.2`):**
```bash
python scripts/train_patchcore.py --gpu 0 --seed 0 --save_patchcore_model results \
  patch_core -b convnext_tiny --pretrain_embed_dimension 512 --target_embed_dimension 512 --patchsize 3 --anomaly_scorer_num_nn 1 \
  sampler -p 0.1 approx_greedy_coreset \
  dataset --resize 256 --imagesize 224 -d pill mvtec data/mvtec
```

**Lightweight Edge (`mobilenetv3_large`, layers `blocks.2`, `blocks.4`):**
```bash
python scripts/train_patchcore.py --gpu 0 --seed 0 --save_patchcore_model results \
  patch_core -b mobilenetv3_large --pretrain_embed_dimension 256 --target_embed_dimension 256 --patchsize 3 --anomaly_scorer_num_nn 1 \
  sampler -p 0.1 approx_greedy_coreset \
  dataset --resize 256 --imagesize 224 -d pill mvtec data/mvtec
```

### 2. Evaluate Saved Model (`scripts/evaluate_patchcore.py`)

```bash
python scripts/evaluate_patchcore.py --gpu 0 --seed 0 eval_results \
  patch_core_loader -p results/project/group/models/mvtec_pill \
  dataset --resize 256 --imagesize 224 -d pill mvtec data/mvtec
```

---

## Supported Backbones & Default Layers

| Family | Backbone Flag (`-b`) | Default Layers (`-le`) |
| :--- | :--- | :--- |
| **Baseline CNN** | `wideresnet50`, `wideresnet101`, `resnet50`, `resnext101` | `layer2`, `layer3` |
| **DenseNet** | `densenet121`, `densenet201` | `features.denseblock2`, `features.denseblock3` |
| **Modern ConvNet** | `convnext_tiny`, `convnext_small`, `convnext_base`, `convnextv2_tiny`, `convnextv2_base` | `stages.1`, `stages.2` |
| **Self-Supervised ViT** | `dinov2_vits14`, `dinov2_vitb14` | `blocks.7`, `blocks.11` |
| **Self-Supervised ViT (Large)** | `dinov2_vitl14` | `blocks.15`, `blocks.23` |
| **Supervised ViT** | `vit_small`, `vit_base`, `vit_deit_base` | `blocks.7`, `blocks.11` |
| **Swin Transformer** | `vit_swin_base` | `layers.1`, `layers.2` |
| **Lightweight / Edge** | `mobilenetv3_large`, `efficientnet_b0`, `efficientnet_b3`, `efficientnetv2_s`, `efficientnetv2_m` | `blocks.2`, `blocks.4` |

---

## Repository Layout

- `src/agdc/core/` — `detector.py` (`PatchCore`), `backbones.py`, `features.py`, `sampler.py`
- `src/agdc/datasets/` — `mvtec.py`
- `src/agdc/evaluation/` — `metrics.py`, `utils.py`
- `scripts/` — `train_patchcore.py`, `evaluate_patchcore.py`
- `data/baselines/` — Official paper benchmark CSVs
- `doc.md` — Research & engineering log by phase
