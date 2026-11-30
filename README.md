# Glacier Segmentation Using Lightweight Attention U-Net and CBAM

**Case Study:** Gangotri Glacier Basin, Garhwal Himalaya (`RGI60-15.06881`, EPSG:32644, 30 m)  
**Cross-Sensor Comparison:** Sentinel-2 MSI vs. Landsat 9 OLI-2

---

## Abstract
Automated glacier delineation in the Garhwal Himalaya is challenged by rugged topography, deep terrain shadows, debris-covered ablation zones, and seasonal snow. This repository provides a reproducible, end-to-end multispectral glacier segmentation and cross-sensor evaluation pipeline rebuilt from scratch using a lightweight **CBAM-enhanced Attention U-Net** (`1,988,223` trainable parameters, `15.96×` smaller than the `31.74M`-parameter full-width equivalent). Using authentic **Sentinel-2 Level-2A** (2021–2024), **Landsat 9 Collection 2 Level-2** (2024), and **Randolph Glacier Inventory (RGI) 6.0** polygons harmonized to a common `30 m` UTM Zone 44N grid (`650` total `256 × 256` 8-channel patches), the model trains to full 15-epoch convergence in `3.184 minutes` on a Google Colab `Tesla T4` GPU, achieving **`0.6226` Dice / `0.4520` IoU** (`0.9063` ROC AUC) on the independent 2024 Sentinel-2 test set and **`0.6683` Dice / `0.5018` IoU** (`0.9124` ROC AUC) in zero-shot cross-sensor transfer to paired 2024 Landsat 9 observations.

---

## Problem Statement & Research Objectives
1. **Objective 1 — Deep Learning Glacier Segmentation:** Develop and evaluate an 8-channel (`B02, B03, B04, B08, B11, B12, NDSI, NDVI`) lightweight CBAM-enhanced Attention U-Net using multi-temporal Sentinel-2 L2A imagery over the Gangotri Glacier basin.
2. **Objective 2 — Cross-Sensor Statistical Comparison:** Evaluate zero-shot cross-sensor transfer between Sentinel-2 MSI and Landsat 8/9 OLI on `75` spatially and temporally paired `30 m` patches using Shapiro–Wilk normality tests, Wilcoxon signed-rank tests, paired *t*-tests, 5,000-resample bootstrap 95% confidence intervals, paired Cohen's *d*, Cliff's $\delta$, Pearson *r*, Spearman $\rho$, Bland–Altman agreement analysis, and Moran's *I* spatial autocorrelation diagnostics.

---

## Study Area & Authentic Data Sources
- **Basin:** Gangotri Glacier catchment, Uttarakhand, India (RGI Region 15).
- **Primary Glacier:** `RGI60-15.06881` (*Gangotri Glacier*, `121.89 km²`, inventory date `2001-08-01`).
- **Common Grid:** `EPSG:32644` (WGS 84 / UTM Zone 44N), `30.0 m` spatial sampling, `1380 × 2499` px (`bounds_utm = [300660.0, 3391980.0, 342060.0, 3466950.0]`).
- **Official Data Endpoints:**
  - **Sentinel-2 L2A COGs:** [AWS Earth Search v1](https://earth-search.aws.element84.com/v1) / [Copernicus Data Space](https://dataspace.copernicus.eu/)
  - **Landsat 8/9 C2 L2 COGs:** [Microsoft Planetary Computer STAC](https://planetarycomputer.microsoft.com/api/stac/v1) / [USGS EarthExplorer](https://earthexplorer.usgs.gov/) / [USGS Landsat Missions](https://www.usgs.gov/landsat-missions)
  - **Glacier Outlines:** [GLIMS GeoServer WFS](https://www.glims.org/) / [NSIDC RGI 6.0](https://nsidc.org/)
  - **Harmonization Standard:** [NASA HLS User Guide](https://hls.gsfc.nasa.gov/)

### Dataset Distribution (`650` Total Patches)
| Split | Sensor | Acquisition Years | Patches | Mean Glacier Fraction | Mean Valid Fraction |
|---|---|---|---:|---:|---:|
| `train` | Sentinel-2 MSI | 2021–2022 (8 scenes) | `400` | `0.1869` | `0.9991` |
| `validation` | Sentinel-2 MSI | 2023 (2 scenes) | `100` | `0.1959` | `0.9960` |
| `test` | Sentinel-2 MSI | 2024 (2 scenes) | `75` | `0.1782` | `0.9564` |
| `landsat_paired` | Landsat 9 OLI-2 | 2024-10-26 (`146038+146039`) | `75` | `0.1782` | `0.9564` |
| **Total** | | **2021–2024** | **`650`** | | |

Full per-patch provenance is recorded in [`dataset_manifest.csv`](dataset_manifest.csv) and [`docs/DATA_SOURCES.md`](docs/DATA_SOURCES.md).

---

## System & Model Architecture
- **8-Channel Input (`[B, 8, 256, 256]`):** Blue (`B02`), Green (`B03`), Red (`B04`), NIR (`B08`), SWIR1 (`B11`), SWIR2 (`B12`), $\text{NDSI} = (\text{Green} - \text{SWIR1}) / (\text{Green} + \text{SWIR1})$, $\text{NDVI} = (\text{NIR} - \text{Red}) / (\text{NIR} + \text{Red})$.
- **Lightweight Attention U-Net + CBAM ([`src/attention_unet.py`](src/attention_unet.py), [`src/cbam.py`](src/cbam.py)):**
  - Encoder channels: `16 -> 32 -> 64 -> 128` (`DoubleConv + MaxPool2d`)
  - Bottleneck: `256` channels + `CBAM(reduction=8, kernel_size=7)`
  - Decoder: `ConvTranspose2d` upsampling + additive `AttentionGate` + `CBAM` skip refinement + `DoubleConv`
  - **Trainable Parameters:** `1,988,223` (`15.96×` smaller than `31,741,719`-parameter `[64, 128, 256, 512, 1024]` equivalent).

---

## Repository Structure
```text
Glacier-Segmentation-Attention-UNet-CBAM/
├── notebooks/           # 10 sequential Google Colab notebooks (01–10)
├── src/                 # Modular acquisition, preprocessing, model, training, evaluation & stats
├── configs/config.yaml  # Reproducible parameters, scene IDs, and study grid
├── results/
│   ├── figures/         # Training curves, evaluation plots, architecture & statistical plots
│   └── metrics/         # Global & per-patch metrics, statistical summaries
├── docs/                # DATA_SOURCES.md, METHODOLOGY.md, EXPERIMENT_RESULTS.md
├── dataset_manifest.csv # Full 650-patch provenance manifest
├── requirements.txt
└── CITATION.cff
```

---

## Google Colab Notebooks (Executed on `Tesla T4` GPU)
| # | Notebook | Colab Link |
|---:|---|---|
| 01 | Environment Setup | [Open in Colab](https://colab.research.google.com/drive/1UfXLCLJttZEXJmt__jPT_wlAlTEUNPzr) |
| 02 | Real Data Acquisition | [Open in Colab](https://colab.research.google.com/drive/1He5OSOzlDu-xZgAVSKAc_oLIiw5yRzqG) |
| 03 | Data Preprocessing | [Open in Colab](https://colab.research.google.com/drive/1SbbhWObyy_wscbWb70Sur3BBSoe0EClF) |
| 04 | Dataset Visualization | [Open in Colab](https://colab.research.google.com/drive/1s4yZF71lBXjhvHr_hv-H8lmybl0-UWRZ) |
| 05 | Lightweight Attention U-Net + CBAM | [Open in Colab](https://colab.research.google.com/drive/1H6BLlCeAGwWFeQXJ_h9kVXPk0orWisXP) |
| 06 | GPU Model Training | [Open in Colab](https://colab.research.google.com/drive/117S5UynOmdsYk0IthLGQRiF42BGsUh0D) |
| 07 | Independent Test Evaluation | [Open in Colab](https://colab.research.google.com/drive/1L2iS7I4cCfrZDMYJorztpVuJomzHILEC) |
| 08 | Landsat Cross-Sensor Comparison | [Open in Colab](https://colab.research.google.com/drive/1-y1mswLIIJWIwvRNW62fY0Bdbvk8dRBL) |
| 09 | Paired Statistical Analysis | [Open in Colab](https://colab.research.google.com/drive/1X3Ih-zP1tEiw0KAEy1cTcKdZdgM2ufoq) |
| 10 | Consolidated Final Results | [Open in Colab](https://colab.research.google.com/drive/1GAmzX0rniU_o1-wsiNXDUIXoKZUAoOqD) |

- **Google Drive Project Folder:** [Glacier_Segmentation_Project](https://drive.google.com/drive/folders/1H-NlhTCYt1eEc8lNQZIbeYyx7_5NoOQV) (`3,142.92 MB` total raw/processed data, models, checkpoints, and results).

---

## Installation & Dataset Preparation
```bash
git clone https://github.com/rchandravanshi084btech2023-web/Glacier-Segmentation-Attention-UNet-CBAM.git
cd Glacier-Segmentation-Attention-UNet-CBAM
pip install -r requirements.txt
```
To reproduce end-to-end in Google Colab:
1. Place `src/` and `configs/config.yaml` inside `MyDrive/Glacier_Segmentation_Project/notebooks/`.
2. Execute notebooks `01` through `10` sequentially with a Colab GPU runtime (`T4` or better).

---

## Training Configuration & Actual Experimental Results
- **Training Configuration:** PyTorch CUDA AMP, `AdamW(lr=2e-4, weight_decay=1e-4)`, `CosineAnnealingLR(T_max=15)`, batch size `16`, `0.5 BCE + 0.5 Dice` masked loss, threshold `0.50`, seed `42`, early stopping patience `4`.
- **Training Duration:** `15` epochs completed in `191.02 s` (`3.184 min`) on `Tesla T4`; best validation Dice `0.7048` (`IoU = 0.5441`) at Epoch `15`.

### Independent 2024 Test & Cross-Sensor Results (`75` Paired Patches)
| Sensor | Dice | IoU | Precision | Recall | Accuracy | ROC AUC | PR AP | Inference (ms/patch) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Sentinel-2 MSI (2024 Test)** | `0.6226` | `0.4520` | `0.8389` | `0.4949` | `0.8997` | `0.9063` | `0.7499` | `86.42` |
| **Landsat 9 OLI-2 (Transfer)** | `0.6683` | `0.5018` | `0.8278` | `0.5603` | `0.9071` | `0.9124` | `0.7660` | `57.78` |

### Statistical Comparison (`Sentinel-2 − Landsat`, `n = 75` Pairs)
- **Dice paired difference:** `-0.0588` (95% bootstrap CI `[-0.0936, -0.0242]`, Wilcoxon `p = 0.00152`, Cohen's `d = -0.3834`, Pearson `r = 0.8800`, Spearman `ρ = 0.8752`).
- **Predicted area difference:** `-0.8558 km²/patch` (95% CI `[-1.4113, -0.3711]`, Bland–Altman LoA `[-5.3311, +3.6195]`, Wilcoxon `p = 0.00092`, Pearson `r = 0.9636`).

Full tables and epoch-by-epoch logs are in [`docs/EXPERIMENT_RESULTS.md`](docs/EXPERIMENT_RESULTS.md).

---

## Limitations & Future Scope
- **Limitations:** (1) RGI 6.0 `RGI60-15.06881` represents a `2001-08-01` outline, introducing a ~20–23 year temporal offset relative to 2021–2024 imagery; (2) no controlled ablation was run separating plain Attention U-Net from CBAM; (3) adjacent basin patches exhibit spatial autocorrelation (`Moran's I = 0.19–0.41`); (4) recall over heavily debris-covered ablation ice remains moderate (`0.4949` S2, `0.5603` LS).
- **Future Scope:** Incorporate DEM derivatives (elevation, slope, aspect), Sentinel-1 SAR coherence/backscatter, controlled Attention-U-Net vs. CBAM ablation studies, and multi-basin generalization across the Garhwal and Karakoram Himalaya.

---

## References
1. Ronneberger, O., Fischer, P., & Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI.
2. Oktay, O., et al. (2018). *Attention U-Net: Learning Where to Look for the Pancreas*. arXiv:1804.03999.
3. Woo, S., Park, J., Lee, J.-Y., & Kweon, I. S. (2018). *CBAM: Convolutional Block Attention Module*. ECCV.
4. RGI Consortium (2017). *Randolph Glacier Inventory — A Dataset of Global Glacier Outlines: Version 6.0, Region 15 (South Asia East)*. GLIMS / NSIDC.
5. European Space Agency (2023). *Copernicus Sentinel-2 Level-2A Product Specification & Documentation*.
6. U.S. Geological Survey (2021). *Landsat 8–9 Collection 2 Level-2 Science Product Guide*.
7. NASA (2022). *Harmonized Landsat Sentinel-2 (HLS) User Guide*.
