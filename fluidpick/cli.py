from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from fluidpick.features import build_features
from fluidpick.io_las import CurveMap, iter_las_files, read_las_to_df
from fluidpick.model import predict_proba, save_model, train_model
from fluidpick.pick import pick_contacts_from_proba
from fluidpick.prepare import CsvSchema, clip_to_zones, label_depths_for_well, load_contacts_csv, load_zones_csv


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def cmd_train(args: argparse.Namespace) -> None:
    las_dir = Path(args.las_dir)
    out_dir = Path(args.out_dir)
    _ensure_dir(out_dir)
    _ensure_dir(out_dir / "predictions")

    schema = CsvSchema(
        contacts_well_col=args.contacts_well_col,
        contacts_type_col=args.contacts_type_col,
        contacts_depth_col=args.contacts_depth_col,
        zones_well_col=args.zones_well_col,
        zones_top_col=args.zones_top_col,
        zones_base_col=args.zones_base_col,
    )
    contacts = load_contacts_csv(args.contacts_csv, schema=schema)
    zones = load_zones_csv(args.zones_csv, schema=schema)

    curve_map = CurveMap(gr=args.gr, rt=args.rt, nphi=args.nphi, rhob=args.rhob)

    X_all = []
    y_all = []
    well_rows = []

    for las_path in iter_las_files(las_dir):
        well_id, df = read_las_to_df(las_path, curve_map=curve_map, well_id_from=args.well_id_from)
        z = zones[zones["well_id"] == well_id]
        dfz = clip_to_zones(df, z)
        if dfz.empty:
            continue

        c = contacts[contacts["well_id"] == well_id]
        y = label_depths_for_well(dfz.index.to_numpy(dtype=float), c)

        X = build_features(dfz)
        X["well_id"] = well_id
        X_all.append(X)
        y_all.append(y)

        well_rows.append({"well_id": well_id, "n_samples_in_zones": int(len(dfz))})

    if not X_all:
        raise SystemExit("No LAS samples loaded. Check LAS folder and zone overlaps with LAS depth.")

    X_all = pd.concat(X_all, axis=0)
    y_all = pd.concat(y_all, axis=0)

    # Drop non-feature columns
    well_id_series = X_all["well_id"].copy()
    X_feat = X_all.drop(columns=["well_id"])

    model, info = train_model(X_feat, y_all)
    save_model(model, str(out_dir / "model.joblib"))

    # Predict and pick per well
    picks = []
    for well_id in sorted(well_id_series.unique()):
        m = well_id_series == well_id
        Xw = X_feat.loc[m]
        pw = predict_proba(model, Xw)
        pw.to_csv(out_dir / "predictions" / f"{well_id}.csv", index_label="TVD_FT")

        pick = pick_contacts_from_proba(well_id, pw)
        picks.append(
            {
                "well_id": pick.well_id,
                "owc_tvd_ft": pick.owc_tvd_ft,
                "owc_confidence": pick.owc_confidence,
                "goc_tvd_ft": pick.goc_tvd_ft,
                "goc_confidence": pick.goc_confidence,
            }
        )

    pd.DataFrame(picks).to_csv(out_dir / "picks.csv", index=False)

    report = {
        **info,
        "n_wells_used": int(len(well_rows)),
        "wells": well_rows,
        "inputs": {
            "las_dir": str(las_dir),
            "contacts_csv": str(args.contacts_csv),
            "zones_csv": str(args.zones_csv),
            "curve_map": {"GR": args.gr, "RT": args.rt, "NPHI": args.nphi, "RHOB": args.rhob},
            "well_id_from": args.well_id_from,
        },
    }
    (out_dir / "train_report.json").write_text(json.dumps(report, indent=2))

    print(f"Saved model to: {out_dir/'model.joblib'}")
    print(f"Saved picks to:  {out_dir/'picks.csv'}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="fluidpick")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="Train model and pick contacts")
    t.add_argument("--las_dir", required=True)
    t.add_argument("--contacts_csv", required=True)
    t.add_argument("--zones_csv", required=True)
    t.add_argument("--out_dir", required=True)

    t.add_argument("--well_id_from", default="file_stem", choices=["file_stem", "WELL"])

    # LAS curve mnemonics
    t.add_argument("--gr", default="GR")
    t.add_argument("--rt", default="RT")
    t.add_argument("--nphi", default="NPHI")
    t.add_argument("--rhob", default="RHOB")

    # CSV schema overrides
    t.add_argument("--contacts_well_col", default="well_id")
    t.add_argument("--contacts_type_col", default="contact_type")
    t.add_argument("--contacts_depth_col", default="contact_tvd_ft")

    t.add_argument("--zones_well_col", default="well_id")
    t.add_argument("--zones_top_col", default="zone_top_tvd_ft")
    t.add_argument("--zones_base_col", default="zone_base_tvd_ft")

    t.set_defaults(func=cmd_train)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

