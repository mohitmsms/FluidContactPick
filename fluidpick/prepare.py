from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CsvSchema:
    contacts_well_col: str = "well_id"
    contacts_type_col: str = "contact_type"
    contacts_depth_col: str = "contact_tvd_ft"

    zones_well_col: str = "well_id"
    zones_top_col: str = "zone_top_tvd_ft"
    zones_base_col: str = "zone_base_tvd_ft"


def _coerce_contact_type(x: object) -> str:
    s = str(x).strip().upper()
    if s in {"GOC", "G/O", "GAS_OIL", "GAS-OIL"}:
        return "GOC"
    if s in {"OWC", "O/W", "OIL_WATER", "OIL-WATER"}:
        return "OWC"
    return s


def load_contacts_csv(path: str, schema: CsvSchema) -> pd.DataFrame:
    df = pd.read_csv(path)
    for c in [schema.contacts_well_col, schema.contacts_type_col, schema.contacts_depth_col]:
        if c not in df.columns:
            raise KeyError(f"contacts_csv missing column '{c}'")
    out = df[[schema.contacts_well_col, schema.contacts_type_col, schema.contacts_depth_col]].copy()
    out.columns = ["well_id", "contact_type", "contact_tvd_ft"]
    out["well_id"] = out["well_id"].astype(str).str.strip()
    out["contact_type"] = out["contact_type"].map(_coerce_contact_type)
    out["contact_tvd_ft"] = pd.to_numeric(out["contact_tvd_ft"], errors="coerce")
    out = out.dropna(subset=["contact_tvd_ft"])
    return out


def load_zones_csv(path: str, schema: CsvSchema) -> pd.DataFrame:
    df = pd.read_csv(path)
    for c in [schema.zones_well_col, schema.zones_top_col, schema.zones_base_col]:
        if c not in df.columns:
            raise KeyError(f"zones_csv missing column '{c}'")
    out = df[[schema.zones_well_col, schema.zones_top_col, schema.zones_base_col]].copy()
    out.columns = ["well_id", "zone_top_tvd_ft", "zone_base_tvd_ft"]
    out["well_id"] = out["well_id"].astype(str).str.strip()
    out["zone_top_tvd_ft"] = pd.to_numeric(out["zone_top_tvd_ft"], errors="coerce")
    out["zone_base_tvd_ft"] = pd.to_numeric(out["zone_base_tvd_ft"], errors="coerce")
    out = out.dropna(subset=["zone_top_tvd_ft", "zone_base_tvd_ft"])

    top = np.minimum(out["zone_top_tvd_ft"].to_numpy(), out["zone_base_tvd_ft"].to_numpy())
    base = np.maximum(out["zone_top_tvd_ft"].to_numpy(), out["zone_base_tvd_ft"].to_numpy())
    out["zone_top_tvd_ft"] = top
    out["zone_base_tvd_ft"] = base
    return out.sort_values(["well_id", "zone_top_tvd_ft"])


def clip_to_zones(df: pd.DataFrame, zones: pd.DataFrame) -> pd.DataFrame:
    """
    df: indexed by TVD_FT, columns include GR/RT/NPHI/RHOB
    zones: rows for this well only, with zone_top_tvd_ft/base
    """
    if zones.empty:
        return df.iloc[0:0].copy()

    mask = np.zeros(len(df), dtype=bool)
    depths = df.index.to_numpy(dtype=float)
    for _, r in zones.iterrows():
        mask |= (depths >= float(r["zone_top_tvd_ft"])) & (depths <= float(r["zone_base_tvd_ft"]))
    return df.loc[mask].copy()


def label_depths_for_well(
    depths: np.ndarray,
    contacts_for_well: pd.DataFrame,
) -> pd.Series:
    """
    Produces a per-depth label.

    If both GOC and OWC exist:
      gas above GOC, oil between GOC-OWC, water below OWC.
    If only OWC:
      hc above OWC, water below OWC (binary-like, but encoded as oil=hc).
    If only GOC:
      gas above GOC, liquid below GOC (encoded as oil=liquid).
    """
    contacts = contacts_for_well.copy()
    contacts["contact_type"] = contacts["contact_type"].astype(str).str.upper()
    gocs = contacts.loc[contacts["contact_type"] == "GOC", "contact_tvd_ft"].dropna().to_numpy()
    owcs = contacts.loc[contacts["contact_type"] == "OWC", "contact_tvd_ft"].dropna().to_numpy()

    goc = float(np.nanmedian(gocs)) if len(gocs) else None  # type: Optional[float]
    owc = float(np.nanmedian(owcs)) if len(owcs) else None  # type: Optional[float]

    y = np.full_like(depths, fill_value="unknown", dtype=object)
    if goc is not None and owc is not None:
        top = min(goc, owc)
        base = max(goc, owc)
        # If swapped (rare), treat shallower as GOC boundary for gas and deeper as OWC boundary for water
        goc_use = top
        owc_use = base
        y[depths < goc_use] = "gas"
        y[(depths >= goc_use) & (depths <= owc_use)] = "oil"
        y[depths > owc_use] = "water"
    elif owc is not None:
        y[depths <= owc] = "oil"
        y[depths > owc] = "water"
    elif goc is not None:
        y[depths < goc] = "gas"
        y[depths >= goc] = "oil"
    else:
        return pd.Series(y, index=depths, name="label")

    return pd.Series(y, index=depths, name="label")

