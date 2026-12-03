"""
Subsurface-ice parameter extraction for Cabeus, Faustini, Haworth, Shackleton
=============================================================================
Input : dataset/<Crater>_stokes_cpr_20m.tif  (S1..S4, CPR, m, chi, m-chi powers, n_looks)
        dataset/<Crater>_stokes_aux_20m.tif  (scene index, n_scenes, inside_rim)
        dataset/<Crater>_sigma0_4m.tif       (band 3 = incidence angle, averaged to 20 m)
Output: ice_results/  (per-pixel Parquet + CSV.gz, ice candidates, crater summary, data dictionary)

Methods follow https://github.com/Jaideep193/Subsurface-Ice-Lunar-South-Polar (src/dfsar_analysis.py,
src/ice_volume.py, generate_sublimation_map.py) applied to the real Chandrayaan-2 DFSAR L-band data,
plus a backscatter-based dielectric constant inversion. See DATA_DICTIONARY.csv for every column.

Run:  .venv-1\\Scripts\\python ice_parameters.py
"""
import os
os.environ.pop("PROJ_LIB", None)            # PostGIS clash on this PC (same as notebooks)

import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from scipy.ndimage import uniform_filter, label

ROOT = Path(__file__).resolve().parent
DS = ROOT / "dataset"
OUT = ROOT / "ice_results"
(OUT / "pixels_parquet").mkdir(parents=True, exist_ok=True)
(OUT / "pixels_csv").mkdir(parents=True, exist_ok=True)

CRATERS = ["Cabeus", "Faustini", "Haworth", "Shackleton"]
INFO = json.load(open(DS / "stokes_dataset_info.json"))["craters"]
R_MOON = 1737400.0
RES = 20.0
PIX_AREA = RES * RES

# --- radar / physics constants -------------------------------------------------------------
FREQ_GHZ = 1.25                     # DFSAR L-band
LAMBDA_M = 0.299792458 / FREQ_GHZ   # 0.24 m
RMS_SLOPE_DEG = 6.0                 # assumed L-band decimetre-scale rms slope (Hagfors C = 1/tan^2)
HAGFORS_C = 1.0 / np.tan(np.radians(RMS_SLOPE_DEG)) ** 2
FEO_TIO2_WT = 6.0                   # south-polar highland FeO+TiO2 (wt%), Lunar Prospector-like value
MAX_SAMPLED_DEPTH_M = 5.0           # repo ice_volume.py max_depth_m
RHO_ICE = 917.0

# Repo thresholds (dfsar_analysis.py, L-band)
REPO_CPR_THR, REPO_DOP_THR = 0.8, 0.13
# Mini-RF / Spudis classic ice criterion
CPR_ICE_THR = 1.0

# Approximate Diviner annual-maximum temperatures of the PSR floors (Paige 2010, Hayne 2015,
# Williams 2019). Crater-level context only -- verify against the Diviner PDS polar products.
DIVINER_TMAX_K = {"Cabeus": (40, 60), "Faustini": (40, 70), "Haworth": (40, 70), "Shackleton": (50, 90)}


# --- repo model: Polder-van Santen mixing + CPR -> f_ice LUT (src/ice_volume.py) ----------------
EPS_REG_REPO, EPS_ICE = complex(2.7, 0.001), complex(3.15, 0.001)


def pvs(f, eps_host=EPS_REG_REPO, eps_incl=EPS_ICE, N=1 / 3):
    e = eps_host
    for _ in range(100):
        new = eps_host + f * (eps_incl - eps_host) * e / (e + N * (eps_incl - e))
        if abs(new - e) < 1e-6:
            return new
        e = new
    return e


F_LUT = np.linspace(0, 0.6, 601)
EPS_LUT = np.array([pvs(f).real for f in F_LUT])
CPR_LUT = np.clip(0.30 + 5.0 * (EPS_LUT - 2.7) ** 0.85 * np.sqrt(F_LUT + 1e-6), 0.1, 5.0)


# --- repo model: Hertz-Knudsen sublimation lifetime (generate_sublimation_map.py) ---------------
def sublimation_lifetime_yr(T, d_ice=0.10, alpha=0.10):
    # Mass flux J = alpha * P * sqrt(m / (2 pi k T))  [kg m^-2 s^-1]. The repo divides by
    # sqrt(2 pi m k T), which is the *number* flux, so its lifetimes are ~1e26 too short.
    P = 611.73 * np.exp(-51058.0 / 8.314 * (1 / T - 1 / 273.16))
    J = alpha * P * np.sqrt(3.0e-26 / (2 * np.pi * 1.381e-23 * T))
    return RHO_ICE * d_ice / J / 3.156e7


def local_mean(a, valid, size):
    """NaN-aware box mean (normalised convolution)."""
    w = uniform_filter(valid.astype(np.float32), size)
    s = uniform_filter(np.where(valid, a, 0).astype(np.float32), size)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(w > 0, s / w, np.nan)


def process(crater):
    print(f"--- {crater}")
    with rasterio.open(DS / f"{crater}_stokes_cpr_20m.tif") as ds:
        T = ds.transform
        H, W = ds.shape
        cpr2d = ds.read(5)
        valid = np.isfinite(cpr2d) & np.isfinite(ds.read(1))
        rr, cc = np.nonzero(valid)
        b = {k: ds.read(i + 1)[valid] for i, k in enumerate(
            ["S1", "S2", "S3", "S4", "CPR", "m", "chi", "dbl", "vol", "sgl", "npix"])}
    with rasterio.open(DS / f"{crater}_stokes_aux_20m.tif") as ds:
        aux = ds.read()
    with rasterio.open(DS / f"{crater}_sigma0_4m.tif") as ds:
        inc2d = ds.read(3, out_shape=(H, W), resampling=Resampling.average)
    inc = inc2d[valid].astype(np.float64)
    inc = np.where(np.isfinite(inc) & (inc > 0), inc, 26.0)   # fall back to nominal 26 deg

    # --- spatial context features (2-D) ---
    cpr_mean5 = local_mean(cpr2d, valid, 5)
    cpr_sq5 = local_mean(cpr2d ** 2, valid, 5)
    cpr_std5 = np.sqrt(np.clip(cpr_sq5 - cpr_mean5 ** 2, 0, None))[valid]
    # repo spatial-coherence gate: fraction of 3x3 neighbours with CPR > 0.75*thr
    neigh = local_mean((cpr2d > 0.75 * CPR_ICE_THR).astype(np.float32), valid, 3)[valid]
    inside = aux[2][valid].astype(bool)

    S1, S2, S3, S4 = (b[k].astype(np.float64) for k in ("S1", "S2", "S3", "S4"))
    CPR, m, chi = b["CPR"].astype(np.float64), np.clip(b["m"], 0, 1).astype(np.float64), b["chi"]
    Pd, Pv, Ps = (np.clip(b[k], 0, None).astype(np.float64) for k in ("dbl", "vol", "sgl"))
    Ptot = Pd + Pv + Ps + 1e-12
    fd, fv, fs = Pd / Ptot, Pv / Ptot, Ps / Ptot
    dominant = np.array(["double_bounce", "volume", "single_bounce"])[np.argmax(np.stack([fd, fv, fs]), 0)]

    OC = np.clip((S1 + S4) / 2, 1e-9, None)
    SC = np.clip((S1 - S4) / 2, 1e-9, None)
    delta = np.degrees(np.arctan2(S4, S3))               # Raney relative phase

    # --- dielectric constant: Hagfors inversion of the m-chi single-bounce (surface) power ---
    th = np.radians(inc)
    hag = (HAGFORS_C / 2) * (np.cos(th) ** 4 + HAGFORS_C * np.sin(th) ** 2) ** -1.5
    gamma0 = np.clip(Ps / hag, 1e-6, 0.36)                 # Fresnel normal reflectivity
    r = np.sqrt(gamma0)
    eps = ((1 + r) / (1 - r)) ** 2
    rho = np.log(eps) / np.log(1.919)                      # Olhoeft & Strangway 1975, g/cm^3
    tand = 10 ** (0.038 * FEO_TIO2_WT + 0.312 * rho - 3.260)
    pen = np.clip(LAMBDA_M / (2 * np.pi * np.sqrt(eps) * tand), 0.1, 50.0)

    # --- repo detection / probability models ---
    lr = (np.where(CPR > REPO_CPR_THR, 0.80 / 0.05, 0.20 / 0.95) *
          np.where(m < REPO_DOP_THR, 0.85 / 0.03, 0.15 / 0.97) *
          np.where(inside, 1.00 / 0.25, 0.01 / 0.75))
    odds = (0.05 / 0.95) * lr
    bayes = odds / (1 + odds)
    anomaly = (0.6 * np.clip((CPR - REPO_CPR_THR) / (2 - REPO_CPR_THR), 0, 1) +
               0.4 * np.clip((REPO_DOP_THR - m) / REPO_DOP_THR, 0, 1)) * inside

    flag_cpr_gt1 = CPR > CPR_ICE_THR
    flag_repo_dual = (CPR > REPO_CPR_THR) & (m < REPO_DOP_THR) & inside
    flag_rough_fp = flag_cpr_gt1 & ((dominant == "double_bounce") | (m > 0.25))
    candidate = flag_cpr_gt1 & inside & (dominant == "volume") & (neigh >= 3 / 9)

    # cluster size of candidate pixels (repo min_cluster_pixels = 5)
    cand2d = np.zeros((H, W), bool)
    cand2d[rr, cc] = candidate
    lbl, n = label(cand2d)
    sizes = np.bincount(lbl.ravel())
    sizes[0] = 0
    clus = sizes[lbl[rr, cc]]
    candidate &= clus >= 5
    cluster_id = np.where(candidate, lbl[rr, cc], 0)

    # transparent 0-1 evidence score (documented weights)
    score = (0.35 * np.clip((CPR - 0.5) / 1.0, 0, 1) + 0.25 * fv +
             0.20 * np.clip((0.6 - m) / 0.6, 0, 1) + 0.20 * inside) * np.where(dominant == "double_bounce", 0.7, 1.0)

    f_ice = np.where(candidate, np.interp(np.clip(CPR, CPR_LUT[0], CPR_LUT[-1]), CPR_LUT, F_LUT), 0.0)
    eps_mix = np.where(candidate, np.interp(f_ice, F_LUT, EPS_LUT), np.nan)
    vol = f_ice * PIX_AREA * np.minimum(pen, MAX_SAMPLED_DEPTH_M)

    x = T.c + (cc + 0.5) * RES
    y = T.f - (rr + 0.5) * RES
    rad = np.hypot(x, y)
    lat = -(90 - np.degrees(2 * np.arctan(rad / (2 * R_MOON))))
    lon = np.degrees(np.arctan2(x, y))
    c = INFO[crater]
    r_norm = np.hypot(x - c["x"], y - c["y"]) / (c["diam_km"] * 500)

    df = pd.DataFrame({
        "crater": crater, "row": rr.astype(np.int32), "col": cc.astype(np.int32),
        "x_m": x, "y_m": y, "lat_deg": lat, "lon_deg": lon, "r_norm": r_norm,
        "inside_rim": inside.astype(np.int8), "scene_index": aux[0][valid], "n_scenes": aux[1][valid],
        "n_looks": b["npix"].astype(np.int32), "incidence_deg": inc,
        "S1": S1, "S2": S2, "S3": S3, "S4": S4,
        "sigma0_total_dB": 10 * np.log10(np.clip(S1, 1e-9, None)),
        "sigma0_OC_dB": 10 * np.log10(OC), "sigma0_SC_dB": 10 * np.log10(SC),
        "CPR": CPR, "DOP_m": m, "chi_deg": chi, "delta_deg": delta,
        "P_double": Pd, "P_volume": Pv, "P_single": Ps,
        "f_double": fd, "f_volume": fv, "f_single": fs, "dominant_scattering": dominant,
        "CPR_local_mean_5x5": cpr_mean5[valid], "CPR_local_std_5x5": cpr_std5, "CPR_neighbour_frac_3x3": neigh,
        "dielectric_const_eps_r": eps, "fresnel_reflectivity": gamma0, "bulk_density_gcc": rho,
        "loss_tangent": tand, "penetration_depth_m": pen,
        "repo_bayes_prob_ice": bayes, "repo_anomaly_score": anomaly, "ice_evidence_score": score,
        "flag_CPR_gt_1": flag_cpr_gt1.astype(np.int8), "flag_repo_CPR_DOP": flag_repo_dual.astype(np.int8),
        "flag_roughness_false_pos": flag_rough_fp.astype(np.int8), "ice_candidate": candidate.astype(np.int8),
        "cluster_id": cluster_id.astype(np.int32), "cluster_size_px": np.where(candidate, clus, 0).astype(np.int32),
        "f_ice_vol_frac": f_ice, "eps_eff_ice_mixture": eps_mix, "ice_volume_m3": vol,
    })
    for col in df.columns:
        if df[col].dtype == np.float64 and col not in ("x_m", "y_m", "lat_deg", "lon_deg"):
            df[col] = df[col].astype(np.float32)
    return df


def summarise(df, crater):
    rows = []
    out_frac = None
    for zone, sub in (("inside rim", df[df.inside_rim == 1]), ("outside rim", df[df.inside_rim == 0])):
        cand = sub[sub.ice_candidate == 1]
        pct = 100 * sub.flag_CPR_gt_1.mean()
        rows.append(dict(
            crater=crater, zone=zone, valid_area_km2=len(sub) * PIX_AREA / 1e6,
            mean_CPR=sub.CPR.mean(), median_CPR=sub.CPR.median(), p95_CPR=sub.CPR.quantile(.95),
            pct_CPR_gt_1=pct, mean_DOP_m=sub.DOP_m.mean(), mean_chi_deg=sub.chi_deg.mean(),
            mean_f_volume=sub.f_volume.mean(), pct_volume_dominant=100 * (sub.dominant_scattering == "volume").mean(),
            pct_double_dominant=100 * (sub.dominant_scattering == "double_bounce").mean(),
            mean_sigma0_dB=10 * np.log10(sub.S1.mean()),
            median_dielectric_eps_r=sub.dielectric_const_eps_r.median(),
            median_bulk_density_gcc=sub.bulk_density_gcc.median(),
            median_penetration_depth_m=sub.penetration_depth_m.median(),
            pct_repo_CPR_DOP_flag=100 * sub.flag_repo_CPR_DOP.mean(),
            mean_ice_evidence_score=sub.ice_evidence_score.mean(),
            n_ice_candidate_px=len(cand), ice_candidate_area_km2=len(cand) * PIX_AREA / 1e6,
            n_candidate_clusters=cand.cluster_id.nunique(),
            mean_f_ice_candidates=cand.f_ice_vol_frac.mean() if len(cand) else 0.0,
            ice_volume_m3=cand.ice_volume_m3.sum(), ice_mass_tonnes=cand.ice_volume_m3.sum() * RHO_ICE / 1e3,
        ))
        if zone == "outside rim":
            out_frac = pct
    ins = rows[0]
    ratio = ins["pct_CPR_gt_1"] / out_frac if out_frac else np.nan
    tlo, thi = DIVINER_TMAX_K[crater]
    for r in rows:
        r["CPR_gt1_enhancement_in_vs_out"] = ratio
        r["diviner_Tmax_K_approx"] = f"{tlo}-{thi}"
        r["sublimation_lifetime_10cm_yr_at_Tmax"] = sublimation_lifetime_yr(float(thi))
    # verdict (inside-rim row): combine CPR enhancement, candidate area, and thermal stability
    if ratio > 2 and ins["ice_candidate_area_km2"] > 0.5:
        v = "STRONG radar evidence (CPR>1 enhanced inside PSR, volume-scatter clusters)"
    elif ratio > 1.2 and ins["n_ice_candidate_px"] > 0:
        v = "MODERATE radar evidence"
    elif ins["n_ice_candidate_px"] > 0:
        v = "WEAK / inconclusive (candidates present but no PSR enhancement)"
    else:
        v = "NO radar ice signature detected"
    rows[0]["verdict"] = v + "; thermally stable (T<110 K)" if thi < 110 else v
    rows[1]["verdict"] = "control region"
    return rows


def main():
    summary, cands = [], []
    for crater in CRATERS:
        df = process(crater)
        df.to_parquet(OUT / "pixels_parquet" / f"{crater}_pixels.parquet", index=False)
        df.to_csv(OUT / "pixels_csv" / f"{crater}_pixels.csv.gz", index=False, float_format="%.6g",
                  compression="gzip")
        summary += summarise(df, crater)
        cands.append(df[df.ice_candidate == 1])
        print(f"    {len(df):,} pixels, {int(df.ice_candidate.sum()):,} candidates")
        del df
    pd.DataFrame(summary).to_csv(OUT / "crater_summary.csv", index=False, float_format="%.6g")
    pd.concat(cands).to_csv(OUT / "ice_candidates.csv", index=False, float_format="%.6g")
    print(pd.DataFrame(summary).to_string())


if __name__ == "__main__":
    main()
