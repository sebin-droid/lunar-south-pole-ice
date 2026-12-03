# Lunar south-polar subsurface ice – radar parameter dataset

Chandrayaan-2 DFSAR L-band compact-pol data at 20 m resolution for four craters: Cabeus, Faustini, Haworth and Shackleton.
It was produced by `../ice_parameters.py`, which applies the methods of
https://github.com/Jaideep193/Subsurface-Ice-Lunar-South-Polar to the real data.

## Files
| File | Rows | Use |
|---|---|---|
| `crater_summary.csv` | 8 (crater × inside/outside rim) | Headline results and verdict per crater |
| `ice_candidates.csv` | 3,110 | Only the pixels flagged `ice_candidate = 1` |
| `pixels_parquet/<Crater>_pixels.parquet` | 7.74 M total | Full per-pixel feature table (recommended for Spark / pandas) |
| `pixels_csv/<Crater>_pixels.csv.gz` | same | Same table as gzipped CSV |
| `DATA_DICTIONARY.csv` | 51 columns | Unit, meaning and method of every column |

Spark: `spark.read.parquet("pixels_parquet/")`. pandas: `pd.read_parquet(...)`.

## Results (inside the crater rim)
| Crater | CPR>1 inside (%) | CPR>1 outside (%) | Enhancement (inside ÷ outside) | Candidate area (km²) | Verdict |
|---|---|---|---|---|---|
| Shackleton | 4.14 | 1.29 | **3.2×** | 0.95 | Strong radar evidence |
| Haworth | 0.10 | 0.13 | 0.76× | 0.12 | Weak / inconclusive |
| Faustini | 0.25 | 0.41 | 0.62× | 0.10 | Weak / inconclusive |
| Cabeus | 0.04 | 0.42 | 0.10× | 0.08 | Weak / inconclusive |

All four crater floors are cold enough for ice to be stable (T < 110 K).

## Caveats
* **No PSR map is used.** "Inside rim" stands in for the PSR because no DEM or illumination map was available.
* **Dielectric constant.** It is a first-order Hagfors/Fresnel inversion that assumes a 6° rms slope. Use it for comparing pixels, not as an absolute value.
* **Ice fraction, volume and mass are upper bounds.** They come from the repo's CPR→f_ice lookup, which gives about 45% ice for CPR≈1. Literature values are a few wt%.
* **The repo's `DOP < 0.13` rule is very strict on real data.** It is calibrated on synthetic data, and real L-band m is about 0.35–0.68.
* **Sublimation lifetime uses a corrected formula.** The repo's code uses the molecular *number* flux as if it were a mass flux.
* **Temperatures are approximate.** The Diviner temperatures are crater-level literature values; verify them against the Diviner PDS polar products.
* **No temporal-coherence test.** Only one scene is kept per pixel, so frost and buried ice cannot be separated.
