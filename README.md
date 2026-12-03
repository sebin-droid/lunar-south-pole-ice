# Subsurface Ice at the Lunar South Pole (Chandrayaan-2 DFSAR)

Mini project, MSc Data Science with Geoinformatics, Digital University Kerala (2026).

Looks for radar signs of subsurface water ice in four south-polar craters (Cabeus, Faustini, Haworth and
Shackleton) using real Chandrayaan-2 DFSAR L-band compact-polarimetric data at 20 m resolution.

![South pole overview](mosaics/south_pole_overview.png)

## Main result

Shackleton is the only crater with strong radar evidence for ice. Inside its rim, 4.14% of pixels have a
circular polarisation ratio (CPR) above 1, against 1.29% outside: a **3.2× enhancement**, with 0.95 km² of
ice-candidate area in 229 clusters. The other three craters show candidates but no enhancement inside the rim
(inconclusive). All four crater floors are cold enough for ice to stay stable (below 110 K).

| Crater | CPR > 1 inside (%) | CPR > 1 outside (%) | Enhancement | Candidate area (km²) | Verdict |
|---|---|---|---|---|---|
| Shackleton | 4.14 | 1.29 | **3.2×** | 0.95 | Strong radar evidence |
| Haworth | 0.10 | 0.13 | 0.76× | 0.12 | Inconclusive |
| Faustini | 0.25 | 0.41 | 0.62× | 0.10 | Inconclusive |
| Cabeus | 0.04 | 0.42 | 0.10× | 0.08 | Inconclusive |

The limits of the method (no permanently-shadowed-region map, first-order dielectric inversion, upper-bound
ice volumes) are listed in [`results/README.md`](results/README.md).

## Method

1. Download DFSAR scenes over the four craters and build 20 m Stokes / CPR mosaics (`notebooks/mosaic_dataset.ipynb`, `notebooks/crater_mosaic.ipynb`).
2. Compute the compact-pol parameters per pixel: CPR, degree of polarisation (m), m-χ decomposition, backscatter (`notebooks/cpr_dataset.ipynb`).
3. Run `ice_parameters.py`: dielectric constant and density inversion, penetration depth, an ice-evidence score,
   candidate clustering, inside-vs-outside-rim comparison and sublimation lifetime. Output: 7.74 million pixels
   × 51 columns (see [`results/DATA_DICTIONARY.csv`](results/DATA_DICTIONARY.csv)).

The radar methods follow [Jaideep193/Subsurface-Ice-Lunar-South-Polar](https://github.com/Jaideep193/Subsurface-Ice-Lunar-South-Polar),
which was built and tested on synthetic data. This project applies them to the real mission data, corrects the
sublimation-lifetime formula, and adds the backscatter-based dielectric inversion.

## Repository layout

| Path | Contents |
|---|---|
| `ice_parameters.py` | Main parameter-extraction pipeline |
| `explore_data.py` | Quick look at the downloaded scenes |
| `notebooks/` | Mosaicking and CPR dataset notebooks |
| `mosaics/` | Coverage maps per crater |
| `results/` | Crater summary, data dictionary and caveats |

## Run

```bash
pip install -r requirements.txt
python ice_parameters.py
```

The raw DFSAR data (about 60 GB) and the full per-pixel outputs are not in this repository. The scenes come
from ISRO's PRADAN portal (https://pradan.issdc.gov.in) and need a free account. The scripts expect them in
`dataset/` and write to `ice_results/`.
