# Raw Telemetry Dataset Instructions (`DT-CARGO v2`)

This directory is reserved for the raw high-frequency (`10 Hz`) German commercial heavy-duty truck telemetry dataset **DT-CARGO v2** (~35 GB raw volume; 6 fleets, 163 trucks, 151,598 trips), which is publicly archived on Zenodo:

- **Zenodo DOI**: https://doi.org/10.5281/zenodo.16411298
- **Original Dataset Paper**: Balke G., Adenaw L. *Heavy commercial vehicles' mobility: Dataset of trucks' anonymized recorded driving and operation (DT-CARGO)*. Data in Brief, 2023, 48: 109246. https://doi.org/10.1016/j.dib.2023.109246
- **Expected SHA-256 table prefixes** (audited in `s01_audit_and_physics.py`):
  - Fleet metadata table: `0519e43b...`
  - Trip log table: `2e999824...`

## Quick Reproduction Without Downloading 35 GB Raw CSVs

Pre-audited, conservation-verified physical tensors (`data_processed/`, 19.25 MB total) are already included in this repository so you can immediately run counterfactual identification, periodic UC/OC/SC optimization, CWEPT bottleneck attribution, figure/table generation, and all `pytest` verification checks without re-integrating the 35 GB raw speed logs.

## Re-Running Stage 1 (`s01`) from Raw Telemetry

1. Download DT-CARGO v2 from Zenodo (`10.5281/zenodo.16411298`) into `data_raw/dt_cargo_v2/` (or set the `DT_CARGO_RAW_DIR` environment variable to point to your extracted dataset folder).
2. Run:

```bash
python run_all.py --force-s01
```
