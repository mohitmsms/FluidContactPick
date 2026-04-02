from __future__ import annotations

import numpy as np
import pandas as pd


def _rolling_mean(a: np.ndarray, w: int) -> np.ndarray:
    s = pd.Series(a)
    return s.rolling(window=w, center=True, min_periods=max(1, w // 3)).mean().to_numpy()


def _rolling_std(a: np.ndarray, w: int) -> np.ndarray:
    s = pd.Series(a)
    return s.rolling(window=w, center=True, min_periods=max(1, w // 3)).std().to_numpy()


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    df indexed by TVD_FT; columns: GR, RT, NPHI, RHOB.
    Returns feature dataframe aligned to df index.
    """
    out = pd.DataFrame(index=df.index)

    gr = df["GR"].to_numpy(dtype=float)
    rt = df["RT"].to_numpy(dtype=float)
    nphi = df["NPHI"].to_numpy(dtype=float)
    rhob = df["RHOB"].to_numpy(dtype=float)

    out["gr"] = gr
    out["rt_log10"] = np.log10(np.clip(rt, 1e-6, None))
    out["nphi"] = nphi
    out["rhob"] = rhob

    out["phi_avg"] = (nphi + (2.65 - rhob) / (2.65 - 1.0)) / 2.0
    out["nphi_rhob_diff"] = nphi - rhob

    # Local trends (window sizes in samples; assumes reasonably uniform depth sampling)
    for w in (5, 11, 21):
        out[f"gr_mean_{w}"] = _rolling_mean(gr, w)
        out[f"rtlog_mean_{w}"] = _rolling_mean(out["rt_log10"].to_numpy(), w)
        out[f"nphi_mean_{w}"] = _rolling_mean(nphi, w)
        out[f"rhob_mean_{w}"] = _rolling_mean(rhob, w)
        out[f"rtlog_std_{w}"] = _rolling_std(out["rt_log10"].to_numpy(), w)

    # Simple gradients
    d = df.index.to_numpy(dtype=float)
    dd = np.gradient(d) if len(d) > 2 else np.ones_like(d)
    out["rtlog_grad"] = np.gradient(out["rt_log10"].to_numpy()) / np.clip(dd, 1e-6, None)
    out["gr_grad"] = np.gradient(gr) / np.clip(dd, 1e-6, None)

    return out.replace([np.inf, -np.inf], np.nan)

