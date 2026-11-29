# Methodology: Lightweight CBAM-Enhanced Attention U-Net & Cross-Sensor Comparison

## 1. Study Area and Common Spatial Grid
- **Basin:** Gangotri Glacier catchment, Garhwal Himalaya, Uttarakhand, India (RGI Region 15).
- **Primary Glacier:** `RGI60-15.06881` (`121.89 km²`).
- **CRS & Grid:** WGS 84 / UTM Zone 44N (`EPSG:32644`), common `30.0 m` pixel spacing, `256 × 256` pixel patches (`7.68 km × 7.68 km`).
- **Bounding Box (WGS 84):** `[78.92°E, 30.65°N, 79.34°E, 31.32°N]`, chosen inside the verified spatial overlap of both west-swath (`2021-11-20`, `2024-10-15`) and full-tile (`2022-10-28`, `2023-11-12`) Sentinel-2 `44RLV` acquisitions as well as Landsat WRS `145/038` and `146/038`.

## 2. Automated Preprocessing & Quality Control
1. **Windowed COG Streaming:** Only spectral bands intersecting the study grid are streamed and reprojected onto the exact `EPSG:32644` 30 m grid (`bilinear` for reflectance, `nearest` for SCL/QA masks).
2. **Reflectance Scaling:**
   - Sentinel-2 L2A uses STAC `raster:bands` scale (`0.0001`) and verified ESA PB>=04.00 radiometric offset (`-0.1` when dark-target DN check confirms PB>=04.00 shift).
   - Landsat C2 L2 uses official USGS scale (`2.75e-5`) and offset (`-0.2`).
3. **Cloud & Invalid Pixel Exclusion:**
   - Sentinel-2 `SCL` classes `{0, 1, 3, 8, 9, 10}` (nodata, saturated, cloud shadow, medium/high cloud, thin cirrus) are masked out.
   - Landsat `QA_PIXEL` bits `0–4` (fill, dilated cloud, cirrus, cloud, cloud shadow) are masked out.
   - For the 75 paired test patches, a **common valid-pixel mask** (`valid_s2 & valid_landsat`) ensures identical evaluation support across both sensors.
4. **Spectral Indices:**
   - $\text{NDSI} = (\text{Green} - \text{SWIR1}) / (\text{Green} + \text{SWIR1} + \epsilon)$
   - $\text{NDVI} = (\text{NIR} - \text{Red}) / (\text{NIR} + \text{Red} + \epsilon)$
5. **Temporal Splitting & Anti-Leakage:**
   - Training (`400` patches): 2021–2022 acquisitions (`stride = 192 px`, 25% linear overlap).
   - Validation (`100` patches): 2023 acquisitions (`stride = 160 px`).
   - Testing (`75` Sentinel-2 patches + `75` paired Landsat patches): 2024 acquisitions (`stride = 128 px`).
   - Total dataset: `650` patches (`[8, 256, 256]` input, `[1, 256, 256]` binary RGI reference mask).
   - Channel normalization (`mean`, `std`) is computed exclusively over valid pixels of the **training split**.

## 3. Model Architecture Optimization
The original report used an Attention U-Net + CBAM with `[64, 128, 256, 512]` encoder channels and a `1024`-channel bottleneck (`31,037,761` trainable parameters), which required stopping at Epoch 4 on Apple MPS.

We rebuild the exact Attention U-Net + CBAM formulation using a lightweight `[16, 32, 64, 128]` encoder and `256`-channel bottleneck:
- **Encoder:** 4 stages of `DoubleConv (Conv3x3 -> BN -> ReLU) × 2` + `MaxPool2d(2)`.
- **Bottleneck:** `DoubleConv(128 -> 256)` followed by `CBAM(256, reduction=8, kernel=7)`.
- **Decoder:** 4 stages of `ConvTranspose2d(2×2)` upsampling, additive `AttentionGate`, `CBAM` skip refinement, concatenation, and `DoubleConv`.
- **Output Head:** `1×1 Conv` producing logits; sigmoid threshold `0.50` produces binary glacier masks.

## 4. Training & Evaluation Protocol
- **Hardware:** Google Colab NVIDIA GPU with CUDA Automatic Mixed Precision (AMP) and local SSD `.npz` caching.
- **Optimizer & Schedule:** `AdamW(lr=2e-4, weight_decay=1e-4)`, `CosineAnnealingLR(T_max=15)`, batch size `16`, max `15` epochs, early stopping patience `4` on validation Dice.
- **Loss Function:** $0.5 \times \text{Masked BCEWithLogits} + 0.5 \times \text{Masked Soft Dice}$.
- **Cross-Sensor Transfer Evaluation:** The Sentinel-2-trained model is applied directly (zero-shot transfer) to the 75 paired 30 m Landsat 8/9 patches. Paired differences (`Sentinel-2 − Landsat`) are tested using Shapiro–Wilk, Wilcoxon signed-rank, paired *t*-test, 5,000-resample bootstrap 95% CIs, paired Cohen's *d*, Cliff's $\delta$, Pearson *r*, Spearman $\rho$, Bland–Altman analysis, and Moran's *I* spatial autocorrelation diagnostics.
