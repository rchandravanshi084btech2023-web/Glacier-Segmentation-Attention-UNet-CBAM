# Experimental Results & Cross-Sensor Statistical Analysis

All metrics reported below are directly computed from the executed Google Colab notebooks (`01`–`10`) using authentic Sentinel-2 L2A, Landsat 9 C2 L2, and RGI 6.0 datasets (`final_report_summary.json`).

---

## 1. Dataset & Storage Summary
- **Study Grid:** `EPSG:32644` (WGS 84 / UTM Zone 44N), `30.0 m` resolution, `1380 × 2499` pixels (`bounds_utm = [300660.0, 3391980.0, 342060.0, 3466950.0]`).
- **RGI 6.0 Polygons (`GLIMS:RGI_SouthAsiaEast`):** `504` glaciers (`832.752 km²`), primary glacier `RGI60-15.06881` (*Gangotri Glacier*, `121.89 km²`, `BGNDATE=20010801`), rasterized glacier ratio `0.1875`.
- **Total Patches:** `650` (`[8, 256, 256]` input, `[1, 256, 256]` RGI mask):
  - `train` (`2021–2022`, 8 Sentinel-2 scenes, stride `192`): `400` patches (`mean_glacier_frac = 0.1869`, `mean_valid_frac = 0.9991`)
  - `validation` (`2023`, 2 Sentinel-2 scenes, stride `160`): `100` patches (`mean_glacier_frac = 0.1959`, `mean_valid_frac = 0.9960`)
  - `test` (`2024`, 2 Sentinel-2 scenes, stride `128`): `75` patches (`mean_glacier_frac = 0.1782`, `mean_valid_frac = 0.9564`)
  - `landsat_paired` (`2024-10-26`, mosaicked `LC09_L2SP_146038+146039_20241026_02_T1`): `75` spatially paired patches (`mean_glacier_frac = 0.1782`, `mean_valid_frac = 0.9564`)
- **Normalization (computed on `26,190,980` valid training pixels only):**
  - `B02_Blue`: mean `0.57357`, std `0.33644`
  - `B03_Green`: mean `0.57913`, std `0.33071`
  - `B04_Red`: mean `0.58022`, std `0.32522`
  - `B08_NIR`: mean `0.51304`, std `0.29448`
  - `B11_SWIR1`: mean `0.13087`, std `0.08939`
  - `B12_SWIR2`: mean `0.12084`, std `0.07354`
  - `NDSI`: mean `0.49504`, std `0.47563`
  - `NDVI`: mean `-0.06248`, std `0.15236`
- **Google Drive Storage Footprint (`3,142.92 MB` total):**
  - `data/raw/`: `872.88 MB` (`729.40 MB` Sentinel-2, `141.94 MB` Landsat, `1.54 MB` RGI)
  - `data/processed/`: `2,208.47 MB`
  - `models/`: `7.68 MB` (`best_attention_unet_cbam.pth`)
  - `checkpoints/`: `22.95 MB` (`last_checkpoint.pth`)
  - `results/`: `17.76 MB`

---

## 2. Model Complexity & GPU Training Performance
- **Lightweight Model (`[16, 32, 64, 128]`, bottleneck `256`):** `1,988,223` trainable parameters.
- **Original-Scale Equivalent (`[64, 128, 256, 512]`, bottleneck `1024`):** `31,741,719` trainable parameters (`15.96×` compression).
- **Hardware & Runtime:** Google Colab `Tesla T4` (`15.64 GB` VRAM), CUDA AMP enabled.
- **Duration:** `15 / 15` epochs completed in **`191.02 s` (`3.184 min`)**.
- **Best Checkpoint:** Epoch `15` — `val_loss = 0.5168`, `val_dice = 0.7048`, `val_iou = 0.5441`, `val_precision = 0.7121`, `val_recall = 0.6976`.

| Epoch | Train Loss | Train Dice | Train IoU | Val Loss | Val Dice | Val IoU | Time (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.6525 | 0.4034 | 0.2527 | 0.7180 | 0.5366 | 0.3667 | 12.6 |
| 2 | 0.6033 | 0.5924 | 0.4209 | 0.6197 | 0.6016 | 0.4302 | 12.1 |
| 3 | 0.5809 | 0.6410 | 0.4717 | 0.5691 | 0.5488 | 0.3781 | 12.6 |
| 4 | 0.5644 | 0.6688 | 0.5024 | 0.5437 | 0.6712 | 0.5051 | 13.0 |
| 5 | 0.5500 | 0.6923 | 0.5294 | 0.5452 | 0.6656 | 0.4988 | 12.8 |
| 6 | 0.5497 | 0.6705 | 0.5044 | 0.5375 | 0.6702 | 0.5040 | 11.7 |
| 7 | 0.5385 | 0.6953 | 0.5330 | 0.5307 | 0.6695 | 0.5032 | 11.4 |
| 8 | 0.5332 | 0.6999 | 0.5384 | 0.5356 | 0.6873 | 0.5236 | 12.7 |
| 9 | 0.5274 | 0.7090 | 0.5492 | 0.5461 | 0.6767 | 0.5113 | 12.8 |
| 10 | 0.5232 | 0.7112 | 0.5518 | 0.5171 | 0.6785 | 0.5134 | 12.9 |
| 11 | 0.5189 | 0.7175 | 0.5594 | 0.5225 | 0.6989 | 0.5372 | 12.7 |
| 12 | 0.5180 | 0.7175 | 0.5595 | 0.5197 | 0.6994 | 0.5378 | 11.9 |
| 13 | 0.5135 | 0.7319 | 0.5771 | 0.5174 | 0.6951 | 0.5327 | 11.6 |
| 14 | 0.5143 | 0.7264 | 0.5704 | 0.5167 | 0.6966 | 0.5345 | 13.4 |
| 15 | 0.5195 | 0.7089 | 0.5491 | 0.5168 | 0.7048 | 0.5441 | 13.0 |

---

## 3. Independent 2024 Evaluation & Cross-Sensor Transfer (`75` Paired Patches, `4,700,670` Valid Pixels)

| Metric | Sentinel-2 MSI (Test) | Landsat-9 OLI-2 (Cross-Sensor Transfer) |
|---|---:|---:|
| **Dice / F1** | `0.6226` | `0.6683` |
| **IoU** | `0.4520` | `0.5018` |
| **Precision** | `0.8389` | `0.8278` |
| **Recall** | `0.4949` | `0.5603` |
| **Specificity** | `0.9809` | `0.9766` |
| **Accuracy** | `0.8997` | `0.9071` |
| **BCE Loss** | `0.3259` | `0.3196` |
| **ROC AUC** | `0.9063` | `0.9124` |
| **PR Average Precision** | `0.7499` | `0.7660` |
| **TP / FP / FN / TN** | `406,513 / 78,057 / 414,817 / 4,015,813` | `460,187 / 95,698 / 361,143 / 3,998,172` |
| **Inference Time** | `6.4812 s` (`86.416 ms/patch`) | `4.3337 s` (`57.783 ms/patch`) |

---

## 4. Paired Statistical Comparison (`Sentinel-2 − Landsat`, `n = 75` Pairs, `5,000` Bootstrap Resamples)

| Metric | S2 Mean ± SD | LS Mean ± SD | Mean Diff (`S2−LS`) | 95% Bootstrap CI | Shapiro–Wilk *p* | Wilcoxon *p* | Paired *t* *p* | Cohen's *d* | Cliff's $\delta$ | Pearson *r* | Spearman $\rho$ | Bland–Altman LoA | Moran's *I* |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **Dice** | `0.3814 ± 0.3147` | `0.4402 ± 0.3110` | `-0.0588` | `[-0.0936, -0.0242]` | `1.87e-4` | `0.00152` | `0.00140` | `-0.3834` | `-0.1152` | `0.8800` | `0.8752` | `[-0.3593, +0.2417]` | `0.1905` |
| **IoU** | `0.2865 ± 0.2704` | `0.3348 ± 0.2723` | `-0.0483` | `[-0.0753, -0.0223]` | `3.83e-3` | `0.00097` | `0.00070` | `-0.4086` | `-0.1152` | `0.9052` | `0.8752` | `[-0.2799, +0.1833]` | `0.2361` |
| **Precision** | `0.5967 ± 0.4165` | `0.6136 ± 0.3814` | `-0.0169` | `[-0.0728, +0.0412]` | `4.47e-12` | `0.14268` | `0.57845` | `-0.0644` | `+0.0516` | `0.7869` | `0.8301` | `[-0.5315, +0.4977]` | `-0.0407` |
| **Recall** | `0.3151 ± 0.2820` | `0.3671 ± 0.2835` | `-0.0520` | `[-0.0848, -0.0198]` | `1.68e-2` | `0.00294` | `0.00271` | `-0.3583` | `-0.1138` | `0.8682` | `0.8510` | `[-0.3365, +0.2325]` | `0.2610` |
| **Pred Area (km²)** | `5.8148 ± 7.7799` | `6.6706 ± 8.4412` | `-0.8558` | `[-1.4113, -0.3711]` | `1.39e-7` | `0.00092` | `0.00176` | `-0.3748` | `-0.0873` | `0.9636` | `0.9411` | `[-5.3311, +3.6195]` | `0.4116` |

### Key Scientific Takeaways & Statistical Limitations
1. **Cross-Sensor Transfer Performance:** On the `30 m` harmonized 2024 dataset, the Sentinel-2-trained model transferred effectively to Landsat 9 OLI-2, achieving slightly higher recall (`0.5603` vs `0.4949`) and global Dice (`0.6683` vs `0.6226`) with comparable precision (`0.8278` vs `0.8389`).
2. **Correlation vs. Agreement:** High correlation (`r = 0.880` for Dice, `r = 0.964` for predicted area) coexists with a statistically significant systematic difference (`-0.0588` Dice, `p = 0.00152`; `-0.8558 km²` per-patch area bias, `p = 0.00092`), confirming that correlation alone does not establish sensor interchangeability.
3. **Normality & Spatial Dependence:** Shapiro–Wilk rejected normality (`p < 0.05`) on all five paired difference distributions, making Wilcoxon signed-rank and 5,000-resample bootstrap CIs the primary inferential evidence. Positive Moran's *I* (`0.1905–0.4116` across `225` adjacent patch pairs) confirms spatial dependence among neighboring basin patches, meaning nominal *p*-values should be interpreted alongside effect sizes and spatial context.
4. **RGI Temporal Offset:** RGI 6.0 `RGI60-15.06881` reflects a `2001-08-01` inventory state, ~23 years older than the 2024 imagery; glacier terminus retreat and debris evolution contribute to apparent false negatives along ablation margins.

---

## 5. Summary of Changes from the Original Project Report
| Aspect | Original Report | Rebuilt Implementation |
|---|---|---|
| **Architecture Size** | `31,037,761` params (`[64, 128, 256, 512, 1024]`) | **`1,988,223` params** (`[16, 32, 64, 128, 256]`, `15.96×` smaller) |
| **Dataset Size** | `1,466` S2 + `756` paired patches | **`650` patches total** (`400` train / `100` val / `75` test / `75` paired LS) |
| **Training Completion** | Stopped at Epoch `4 / 15` on Apple MPS | **Full `15 / 15` epochs** on Colab `Tesla T4` (`3.184 min`) |
| **Sentinel-2 Test Dice / IoU** | `0.6013` Dice / `0.4299` IoU | **`0.6226` Dice / `0.4520` IoU** (`+0.0213` Dice, `+0.0221` IoU) |
| **Sentinel-2 Test Recall** | `0.4595` | **`0.4949`** (`+0.0354`) |
| **Landsat Cloud/Snow QC** | Generic scene masking | Refined `QA_PIXEL` retaining bright snow & steep terrain shadows + same-pass `146038+146039` mosaic |
| **Cross-Sensor Framing** | Framed as general S2 > LS | Explicitly framed as zero-shot cross-sensor transfer; reported actual `LS > S2` recall/Dice on 2024 `30 m` grid |
| **Reproducibility** | Single monolithic workflow | Modular `src/` package + `config.yaml` + 10 executed Colab notebooks + `dataset_manifest.csv` |
