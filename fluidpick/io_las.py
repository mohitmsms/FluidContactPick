from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Tuple, Union

import lasio
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CurveMap:
    gr: str = "GR"
    rt: str = "RT"
    nphi: str = "NPHI"
    rhob: str = "RHOB"


def _pick_curve_name(las: lasio.LASFile, preferred: str):
    preferred_u = preferred.strip().upper()
    for c in las.curves:
        if c.mnemonic and c.mnemonic.strip().upper() == preferred_u:
            return c.mnemonic
    return None


def read_las_to_df(
    las_path: Union[str, Path],
    curve_map: CurveMap = CurveMap(),
    *,
    well_id_from: str = "file_stem",
) -> Tuple[str, pd.DataFrame]:
    """
    Returns (well_id, df) where df index is depth (TVD ft) and columns are GR, RT, NPHI, RHOB.
    """
    las_path = Path(las_path)
    las = lasio.read(str(las_path), ignore_header_errors=True, ignore_data_errors=True)

    if well_id_from == "file_stem":
        well_id = las_path.stem
    elif well_id_from == "WELL":
        well_id = str(las.well.WELL.value).strip()
        if not well_id:
            well_id = las_path.stem
    else:
        raise ValueError("well_id_from must be 'file_stem' or 'WELL'")

    cols = {}
    for std, mnemonic in [
        ("GR", curve_map.gr),
        ("RT", curve_map.rt),
        ("NPHI", curve_map.nphi),
        ("RHOB", curve_map.rhob),
    ]:
        found = _pick_curve_name(las, mnemonic)
        if found is None:
            raise KeyError(f"Missing curve '{mnemonic}' in {las_path.name}")
        cols[std] = las[found]

    df = pd.DataFrame(cols)

    # LAS index is the depth curve by default in lasio df()
    # but lasio's direct curve access returns arrays; we use the LAS index from las.index.
    depth = np.asarray(las.index, dtype=float)
    df.insert(0, "TVD_FT", depth)
    df = df.set_index("TVD_FT").sort_index()

    # Normalize obvious invalids
    df = df.replace([np.inf, -np.inf], np.nan)

    return well_id, df


def iter_las_files(las_dir: Union[str, Path]) -> Iterable[Path]:
    las_dir = Path(las_dir)
    for p in sorted(las_dir.glob("*.las")) + sorted(las_dir.glob("*.LAS")):
        yield p

