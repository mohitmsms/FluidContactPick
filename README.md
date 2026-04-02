# FluidContactPick (v1)

Train a model to pick fluid contacts (GOC/OWC) from LAS logs using only:

- Gamma Ray (`GR`)
- Resistivity (`RT`)
- Neutron Porosity (`NPHI`)
- Bulk Density (`RHOB`)

Inputs:
- A folder of LAS files (30 wells)
- A contacts CSV (one well can have multiple contacts)
- A reservoir zones CSV (top/base per well, can have multiple zones per well)

Depth domain: **TVD (ft)** (as you stated). The code assumes your LAS depth index and both CSV depth columns are all TVD-ft.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Expected data layout

Put your files here:

```
data/
  las/
    WELL_001.las
    WELL_002.las
  contacts.csv
  zones.csv
```

## Run (train + predict + pick contacts)

```bash
python -m fluidpick.cli train \
  --las_dir data/las \
  --contacts_csv data/contacts.csv \
  --zones_csv data/zones.csv \
  --out_dir outputs
```

Outputs:
- `outputs/model.joblib`
- `outputs/train_report.json`
- `outputs/predictions/<well_id>.csv` (depth + probabilities)
- `outputs/picks.csv` (picked contacts per well + confidence)

## CSV schema (defaults)

### contacts.csv (one row per contact)

Required columns:
- `well_id`
- `contact_type` (case-insensitive: `GOC` or `OWC`)
- `contact_tvd_ft` (float)

### zones.csv (one row per zone interval)

Required columns:
- `well_id`
- `zone_top_tvd_ft` (float)
- `zone_base_tvd_ft` (float)

## Curve mnemonics

By default the code searches LAS curves by these names (case-insensitive):
- GR: `GR`
- RT: `RT`
- NPHI: `NPHI`
- RHOB: `RHOB`

If your LAS uses different mnemonics, you can pass overrides to the CLI.

## Notes / limitations (v1)

- This is a field-specific model. For a new field, retrain or fine-tune.
- GOC is harder than OWC with only these four curves; confidence may be lower.
- Contact picking is done only **inside your reservoir zone intervals**.

