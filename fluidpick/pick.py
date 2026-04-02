from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PickResult:
    well_id: str
    owc_tvd_ft: Optional[float]
    goc_tvd_ft: Optional[float]
    owc_confidence: Optional[float]
    goc_confidence: Optional[float]


def _pick_boundary_from_prob(
    depth: np.ndarray,
    p_top: np.ndarray,
    p_bottom: np.ndarray,
    *,
    min_persist_ft: float = 6.0,
) -> Tuple[Optional[float], Optional[float]]:
    """
    Generic picker: finds depth where p_bottom rises vs p_top (largest increase in p_bottom - p_top).
    Returns (pick_depth, confidence).
    """
    if len(depth) < 5:
        return None, None

    score = (p_bottom - p_top).astype(float)
    # Smooth score lightly
    s = pd.Series(score).rolling(window=9, center=True, min_periods=3).mean().to_numpy()
    idx = int(np.nanargmax(s)) if np.isfinite(s).any() else None
    if idx is None:
        return None, None

    d_pick = float(depth[idx])

    # Persistence check: require that "below pick" tends to be more bottom than top for a while
    below = depth >= d_pick
    above = depth <= d_pick
    if not below.any() or not above.any():
        return None, None

    # Enforce min persistence window
    below_depth = depth[below]
    persist_mask = below & (depth <= (d_pick + min_persist_ft))
    if persist_mask.sum() >= 3:
        persist_ok = float(np.nanmean((p_bottom - p_top)[persist_mask])) > 0.05
        if not persist_ok:
            return None, None

    # Confidence from separation across boundary
    conf = float(
        np.clip(
            (np.nanmean(p_bottom[below]) - np.nanmean(p_bottom[above])),
            0.0,
            1.0,
        )
    )
    return d_pick, conf


def pick_contacts_from_proba(well_id: str, proba: pd.DataFrame) -> PickResult:
    """
    proba index: TVD_FT
    columns depend on label_mode:
      - multiclass: gas/oil/water
      - binary: hc/water
    """
    depth = proba.index.to_numpy(dtype=float)

    goc = None
    goc_conf = None
    owc = None
    owc_conf = None

    cols = set([c.lower() for c in proba.columns])
    if "water" in cols:
        p_water = proba[[c for c in proba.columns if c.lower() == "water"][0]].to_numpy(dtype=float)
    else:
        p_water = None

    if "gas" in cols and "oil" in cols:
        p_gas = proba[[c for c in proba.columns if c.lower() == "gas"][0]].to_numpy(dtype=float)
        p_oil = proba[[c for c in proba.columns if c.lower() == "oil"][0]].to_numpy(dtype=float)
        goc, goc_conf = _pick_boundary_from_prob(depth, p_gas, p_oil)

    # OWC: oil->water boundary if present; else hc->water
    if p_water is not None:
        if "oil" in cols:
            p_oil = proba[[c for c in proba.columns if c.lower() == "oil"][0]].to_numpy(dtype=float)
            owc, owc_conf = _pick_boundary_from_prob(depth, p_oil, p_water)
        elif "hc" in cols:
            p_hc = proba[[c for c in proba.columns if c.lower() == "hc"][0]].to_numpy(dtype=float)
            owc, owc_conf = _pick_boundary_from_prob(depth, p_hc, p_water)

    return PickResult(
        well_id=well_id,
        owc_tvd_ft=owc,
        goc_tvd_ft=goc,
        owc_confidence=owc_conf,
        goc_confidence=goc_conf,
    )

