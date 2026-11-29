# Authentic Data Sources and Provenance

This project uses exclusively authentic, publicly verifiable Earth observation datasets and glacier inventory polygons. No synthetic imagery, fabricated masks, or artificial samples are used anywhere in the pipeline.

## 1. Sentinel-2 Level-2A Surface Reflectance (MSI)
- **Provider:** European Space Agency (ESA) Copernicus Programme via AWS Earth Search v1 STAC
- **STAC Endpoint:** `https://earth-search.aws.element84.com/v1`
- **Collection:** `sentinel-2-l2a`
- **Official Documentation:** https://dataspace.copernicus.eu/
- **Bands Acquired (Windowed COG Read):**
  - `B02` (Blue, 490 nm, native 10 m)
  - `B03` (Green, 560 nm, native 10 m)
  - `B04` (Red, 665 nm, native 10 m)
  - `B08` (NIR, 842 nm, native 10 m)
  - `B11` (SWIR1, 1610 nm, native 20 m)
  - `B12` (SWIR2, 2190 nm, native 20 m)
  - `SCL` (Scene Classification Layer, native 20 m)
- **MGRS Tile:** `44RLV` (UTM Zone 44N, `EPSG:32644`)
- **Scenes Used (Temporal Split):**
  - **Training (2021–2022):** `S2B_44RLV_20211120_1_L2A` (preferred), `S2A_44RLV_20221028_0_L2A` (preferred), `S2B_44RLV_20211028_1_L2A`, `S2B_44RLV_20211107_1_L2A`, `S2A_44RLV_20211112_1_L2A`, `S2B_44RLV_20221026_0_L2A`, `S2B_44RLV_20221102_0_L2A`, `S2A_44RLV_20221117_0_L2A`
  - **Validation (2023):** `S2A_44RLV_20231112_0_L2A` (preferred), `S2A_44RLV_20231105_0_L2A`
  - **Independent Test (2024):** `S2B_44RLV_20241015_0_L2A` (preferred), `S2A_44RLV_20241027_0_L2A` (low-cloud full-tile Oct 2024 acquisition matching Landsat-9 2024-10-26)
- **License:** Copernicus Open Access / CC BY-SA 3.0 IGO

## 2. Landsat 8/9 Collection 2 Level-2 Surface Reflectance (OLI / OLI-2)
- **Provider:** U.S. Geological Survey (USGS) via Microsoft Planetary Computer STAC
- **STAC Endpoint:** `https://planetarycomputer.microsoft.com/api/stac/v1`
- **Collection:** `landsat-c2-l2`
- **Official Documentation:** https://www.usgs.gov/landsat-missions and https://earthexplorer.usgs.gov/
- **Bands Acquired (Windowed COG Read):**
  - `blue` (`SR_B2`, 482 nm, 30 m)
  - `green` (`SR_B3`, 561 nm, 30 m)
  - `red` (`SR_B4`, 655 nm, 30 m)
  - `nir08` (`SR_B5`, 865 nm, 30 m)
  - `swir16` (`SR_B6`, 1609 nm, 30 m)
  - `swir22` (`SR_B7`, 2201 nm, 30 m)
  - `qa_pixel` (`QA_PIXEL`, 30 m CFMask quality bits)
- **Official Scaling:** $\text{Surface Reflectance} = \text{DN} \times 2.75 \times 10^{-5} - 0.2$
- **2024 Paired Scene Candidates:** Evaluated in `02_Real_Data_Acquisition.ipynb` (`LC09_L2SP_146038_20241026_02_T1`, `LC09_L2SP_146039_20241026_02_T1`, `LC08_L2SP_145038_20241027_02_T1`, `LC09_L2SP_145038_20241019_02_T1`) for maximum valid coverage and temporal proximity to `2024-10-15`.
- **License:** USGS Public Domain

## 3. Randolph Glacier Inventory (RGI) Version 6.0
- **Provider:** GLIMS / NSIDC (`NSIDC-0770`)
- **OGC WFS Endpoint:** `https://www.glims.org/geoserver/ows` (`GLIMS:RGI_SouthAsiaEast`)
- **Official Websites:** https://www.glims.org/ and https://nsidc.org/
- **Region:** Region 15 (South Asia East — Garhwal Himalaya)
- **Primary Glacier:** `RGI60-15.06881` (Gangotri Glacier, reported area `121.89 km²`, inventory source date `2001-08-01`)
- **Temporal Caveat:** RGI 6.0 represents an inventory snapshot centered around ~2001 for Gangotri Glacier and is treated strictly as an inventory-derived reference label rather than contemporary 2021–2024 ground truth.
- **License:** CC BY 4.0

## 4. Spatial Harmonization Reference
- **Reference:** NASA Harmonized Landsat Sentinel-2 (HLS) User Guide (https://hls.gsfc.nasa.gov/)
- **Common Grid:** WGS 84 / UTM Zone 44N (`EPSG:32644`), `30.0 m` spatial sampling, identical affine origin and `256 × 256` patch footprints.
