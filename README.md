# CTECH4982-braintumor-project
# 2D Semantic Segmentation of Brain Tumors in Multi-Modal MRI Slices (BraTS 2020)

**Course:** TECH 4982 / CPS 4841 — Final Project  
**Author:** Brandon Justin Pizzarelli  
**Repository:** [https://github.com/pizzareb/TECH4982-braintumor-project](https://github.com/pizzareb/TECH4982-braintumor-project)

---

## Project Overview

Manual slice-by-slice delineation of brain tumors on magnetic resonance imaging (MRI) is time-consuming and subject to inter-observer variability, yet accurate tumor boundary identification is critical for surgical resection, radiation therapy planning, and longitudinal monitoring. Because different MRI pulse sequences highlight different tumor compartments, automated multi-modal segmentation provides a consistent decision-support tool.

This project investigates **whole-tumor 2D semantic segmentation** on axial MRI slices from the **BraTS 2020 2D** dataset (`240 × 240` pixels) by benchmarking three distinct approaches under identical overlap and pixel-level metrics:
1. **Method 1 (Baseline):** Unsupervised Otsu Global Intensity Thresholding on `T2-FLAIR`
2. **Method 2:** Custom 4-Channel 2D U-Net Trained From Scratch (`T1`, `T1ce`, `T2`, `T2-FLAIR`)
3. **Method 3:** ResNet-34 Encoder + U-Net Decoder (`segmentation_models_pytorch`, 3-Channel `T1ce`, `T2`, `T2-FLAIR`)

---

## Dataset Summary & Class Imbalance

The dataset consists of pre-processed **HDF5 (`.h5`)** 2D axial brain MRI slices derived from Kaggle's BraTS 2020 2D dataset:

* **Total Files Scanned:** `36,507` `.h5` files (`36,506` valid slices parsed; `1` corrupted/unreadable file skipped)
* **Input Image Shape:** `(240, 240, 4)` across four MRI modalities (`T1`, `T1ce`, `T2`, `T2-FLAIR`)
* **Ground-Truth Mask Shape:** `(240, 240, 3)` representing three binary tumor sub-region channels (`[0, 1]`), unified into a single whole-tumor binary mask for segmentation

### Slice-Level Distribution
| Slice Category | Slice Count | Percentage (%) |
| :--- | :---: | :---: |
| Tumor Present | 15,724 | 43.07% |
| Background Only | 20,782 | 56.93% |
| **Total Valid Slices** | **36,506** | **100.00%** |

### Pixel-Level Distribution (2,102,745,600 Total Pixels)
| Label / Channel | Pixel Count | Percentage (%) |
| :--- | :---: | :---: |
| Background (`0`) | 2,078,172,820 | 98.8314% |
| Channel 0 (Necrotic / Non-Enhancing Core) | 5,233,641 | 0.2489% |
| Channel 1 (Peritumoral Edema) | 14,299,716 | 0.6800% |
| Channel 2 (Enhancing Tumor) | 5,039,423 | 0.2397% |

Because **98.83%** of pixels are background and **56.93%** of slices contain no tumor at all, naive models can achieve near-99% pixel accuracy while missing tumor regions completely. To counter this imbalance, both neural network models were trained with a hybrid **Binary Cross-Entropy + Soft Dice Loss** (`0.5 * BCEWithLogitsLoss + 0.5 * SoftDiceLoss`).

---

## Evaluation Metrics

All three methods were evaluated using three standard semantic segmentation metrics:

1. **Dice Similarity Coefficient (DSC — Primary Metric):**
   $$\text{Dice}(P, G) = \frac{2\vert{}P \cap G\vert{}}{\vert{}P\vert{} + \vert{}G\vert{}} = \frac{2TP}{2TP + FP + FN}$$
   Measures spatial overlap between predicted ($P$) and ground-truth ($G$) tumor masks while discounting true-negative background pixels.
2. **Intersection over Union (IoU / Jaccard Index):**
   $$\text{IoU}(P, G) = \frac{\vert{}P \cap G\vert{}}{\vert{}P \cup G\vert{}} = \frac{TP}{TP + FP + FN}$$
   Penalizes false positives and false negatives more strictly than Dice to evaluate boundary precision.
3. **Pixel Accuracy:**
   $$\text{Pixel Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$$
   Included as a reference metric to illustrate the impact of class imbalance alongside DSC and IoU.

---

## Methods & Implementation Details

### Method 1: Otsu Global Intensity Thresholding (Baseline)
* **Input:** Single-channel `T2-FLAIR` (`channel 3`) normalized to 8-bit grayscale `[0, 255]`.
* **Approach:** Computes a single slice-level threshold $t^*$ maximizing between-class intensity variance via OpenCV (`cv2.THRESH_BINARY + cv2.THRESH_OTSU`) with no training required.

### Method 2: Custom 2D U-Net From Scratch (4-Channel MRI)
* **Input:** All 4 MRI channels (`T1`, `T1ce`, `T2`, `T2-FLAIR`) normalized per channel to `[0, 1]` and resized to `128 × 128` (`(4, 128, 128)`).
* **Architecture:** Symmetric 3-stage encoder-decoder (`32 → 64 → 128 → 256` channels) with `3×3` convolutions, BatchNorm, ReLU, `2×2` max pooling, transposed convolutions, and skip connections.
* **Training Setup:** Deterministic 80/20 split on `n = 3,000` slices (`2,400` train / `600` test), `Adam` (`lr = 1e-3`), `batch_size = 32`, `5 epochs`, hybrid `BCE + Soft Dice` loss.

### Method 3: ResNet-34 Encoder + U-Net Decoder (3-Channel MRI)
* **Input:** 3-channel MRI composite (`T1ce`, `T2`, `T2-FLAIR`) normalized to `[0, 1]` and resized to `128 × 128` (`(3, 128, 128)`).
* **Architecture:** `segmentation_models_pytorch` (`smp.Unet`) with `encoder_name="resnet34"`, `encoder_weights=None`, `in_channels=3`, and `classes=1`.
* **Training Setup:** Identical `2,400` train / `600` test split at `128 × 128`, `AdamW` (`lr = 5e-4`, `weight_decay = 1e-4`), `batch_size = 32`, `5 epochs`, hybrid `BCE + Soft Dice` loss.

---

## Results & Ranked Comparison (Best to Worst)

| Rank | Method Name | Setup | Mean Dice ↑ | Mean IoU ↑ | Pixel Accuracy ↑ |
| :---: | :--- | :--- | :---: | :---: | :---: |
| **1 (Best)** | **Method 2: 2D U-Net From Scratch** | 4-Ch MRI, `128×128`, `n=3,000`, 5 epochs | **0.3543** | **0.3195** | **0.9981** |
| **2** | **Method 3: ResNet-34 + U-Net** | 3-Ch MRI, `128×128`, `n=3,000`, 5 epochs | 0.2259 | 0.1814 | 0.9957 |
| **3 (Worst)** | **Method 1: Otsu Thresholding (Baseline)** | 1-Ch `T2-FLAIR`, `240×240`, `11,439` test slices | 0.0659 | 0.0380 | 0.8571 |

### Key Findings
* **1st — Method 2 (`0.3543` Mean Dice):** Achieved a **5.38×** higher Mean Dice and **8.41×** higher Mean IoU than Otsu thresholding by fusing all four MRI sequences—preserving pre-contrast `T1` alongside `T1ce`—while converging efficiently within 5 epochs.
* **2nd — Method 3 (`0.2259` Mean Dice):** Outperformed Otsu by **3.43×** in Mean Dice, but trailed Method 2 because dropping `T1` removed pre-contrast baseline tissue reference and training a deeper ResNet-34 encoder without pretrained weights required additional epochs to converge.
* **3rd — Method 1 (`0.0659` Mean Dice):** Highlighted the class-imbalance "accuracy trap"—achieving `85.71%` pixel accuracy despite poor tumor overlap due to false positives on bright cranial/ventricular borders and empty tumor-free slices.

---

## Key Engineering Lessons & Limitations

* **I/O Bottleneck Resolution:** Streaming thousands of individual `.h5` files off disk per epoch on a CPU runtime stalled training. Pre-caching normalized `128 × 128` tensors in RAM and saving `.pt` checkpoints enabled fast, repeatable training and evaluation.
* **Boundary & Condition Trade-Offs:** Under a constrained 5-epoch, `n = 3,000` slice budget from random initialization, the compact custom U-Net outperformed ResNet-34 U-Net; however, scaling to all `36,506` slices at native `240 × 240` resolution for `25+` epochs on GPU with pretrained weights and strict patient-level volume splits would likely reverse that ranking.

---

## Repository Structure

```text
├── notebooks/
│   ├── 01_dataset_inspection.ipynb          # HDF5 verification, class counts, distribution plots
│   ├── 02_method1_otsu_baseline.ipynb       # Otsu T2-FLAIR thresholding & 10-slice visual overlay demo
│   ├── 03_method2_unet_scratch.ipynb        # Custom 4-channel 2D U-Net training & evaluation
│   └── 04_method3_resnet34_unet.ipynb       # ResNet-34 U-Net (smp) training & evaluation
├── figures/
│   └── BraTS2D_Method_Comparison_Chart.png  # Ranked bar chart comparing Dice, IoU, and Pixel Accuracy
├── presentation/
│   └── BraTS2D_Tumor_Segmentation_Presentation.pptx
└── README.md
