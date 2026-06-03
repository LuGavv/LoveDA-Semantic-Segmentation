# 🛰️ Semantic Segmentation of Satellite Imagery — LoveDA

> DeepLabV3+ encoder-decoder with ResNet-50 backbone and CBAM attention module trained on the LoveDA dataset for land-cover classification.

---

## 📋 Overview

This project implements a semantic segmentation pipeline for satellite imagery using the **LoveDA** dataset, developed as the final project for the Software Engineering elective at **Universidad de San Buenaventura, Facultad de Ingeniería de Sistemas (2026)**.

The model classifies each pixel of a satellite image into one of **7 land-cover categories**:

| Class | Color |
|-------|-------|
| Background | ⬜ White |
| Building | 🟥 Red |
| Road | 🟨 Yellow |
| Water | 🟦 Blue |
| Barren | 🟫 Brown |
| Forest | 🟩 Green |
| Agricultural | 🟧 Orange |

---

##  Architecture

```
Input Image (256×256×3)
        │
        ▼
┌─────────────────────┐
│   Encoder           │
│   ResNet-50         │  ← Pretrained on ImageNet (transfer learning)
│   (multi-scale      │
│    feature maps)    │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│   Decoder           │
│   DeepLabV3+        │  ← ASPP (Atrous Spatial Pyramid Pooling)
│   (spatial          │     reconstructs original resolution
│    upsampling)      │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│   CBAM              │  ← Channel Attention + Spatial Attention
│   Attention Module  │     focuses on WHAT and WHERE
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│   Final Conv 1×1    │  → 7 class segmentation map
└─────────────────────┘
```

---

## Results

| Metric | Value |
|--------|-------|
| **mIoU** | 0.4497 |
| **Accuracy** | 64.31% |
| **mF1-Score** | 0.5642 |
| **Best epoch** | 17 / 24 (early stopping) |

### IoU per class

| Class | IoU | F1-Score |
|-------|-----|----------|
| Background | 0.2878 | 0.4469 |
| Building | 0.4041 | 0.5756 |
| Road | 0.4415 | 0.6125 |
| Water | **0.4977** | **0.6646** |
| Barren | 0.2937 | 0.4540 |
| Forest | 0.3335 | 0.5002 |
| Agricultural | **0.5335** | **0.6958** |
| **Average** | **0.3988** | **0.5642** |

---

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam |
| Learning rate | 1×10⁻⁴ |
| Weight decay | 1×10⁻⁴ |
| Batch size | 4 |
| Image size | 256×256 px |
| Max epochs | 50 |
| Early stopping patience | 7 |
| LR scheduler | ReduceLROnPlateau (factor=0.5, patience=3) |
| Loss function | CrossEntropyLoss (inverse frequency weighted) |

### Data Augmentation
- Horizontal & vertical flip (p=0.5)
- Random 90° rotation (p=0.5)
- Color jitter (brightness, contrast, saturation, hue)
- Gaussian noise (p=0.2)
- Normalization: ImageNet mean & std

---

## Dataset

**LoveDA** (Land-cOVEr Domain Adaptive semantic segmentation) — a challenging benchmark for remote sensing semantic segmentation with an intentional Urban/Rural domain gap.

- **Train**: Urban + Rural scenes
- **Val**: Urban + Rural scenes
- **Resolution**: 1024×1024 px (resized to 256×256 for training)
- **Source**: [Kaggle — mohammedjaveed/loveda-dataset](https://www.kaggle.com/datasets/mohammedjaveed/loveda-dataset)

---

## How to Run

1. Open `SemanticSeg_final1.ipynb` in **Google Colab**
2. Enable GPU runtime: `Runtime → Change runtime type → T4 GPU`
3. Run cells in order from **CELDA 1** to **CELDA 17**
4. At CELDA 2, authenticate with your Kaggle API key when prompted

> **Note:** Full training takes approximately 2–3 hours on a Colab T4 GPU. The best model checkpoint is saved automatically to Google Drive.

---

## 🛠️ Dependencies

```
torch
torchvision
segmentation-models-pytorch
albumentations
kagglehub
matplotlib
seaborn
scikit-learn
pandas
numpy
tqdm
Pillow
```

---

## Notebook Structure

| Cell | Content |
|------|---------|
| CELDA 1 | Dependencies |
| CELDA 2 | Dataset download (Kaggle) |
| CELDA 3 | Class definitions & color palette |
| CELDA 4 | Dataset statistics |
| CELDA 5 | Class distribution analysis |
| CELDA 6 | Sample visualization |
| CELDA 7 | Preprocessing & augmentation |
| CELDA 8 | PyTorch Dataset & DataLoaders |
| CELDA 9 | Model architecture (DeepLabV3+ + CBAM) |
| CELDA 10 | Training configuration |
| CELDA 11 | Evaluation metrics |
| CELDA 12 | Training loop with early stopping |
| CELDA 13 | Training curves |
| CELDA 14 | Final evaluation & per-class results |
| CELDA 15 | IoU bar chart & confusion matrix |
| CELDA 16 | Prediction visualization |
| CELDA 17 | Results summary |

---

## Authors

**Gaviria Andrade, Luna María — Sarria Carreño, Valentina**
Universidad de San Buenaventura · Facultad de Ingeniería de Sistemas · 2026
