# Fairfax County summer land surface temperature

Analysis code for *Modeling and Forecasting Urban Land Surface Temperature Using Machine Learning and Deep Learning: Spatial Influences, Prediction Uncertainty and Heat Mitigation Scenarios in Fairfax County, Virginia, USA*.

The study compares eight model families and 20 configurations. It evaluates summer land surface temperature (LST) at sampled sites, tests hypothetical 2025 landscape changes, evaluates 2021–2025 forecasts and produces exploratory 2026–2030 projections.

[Paper-to-code index](docs/paper.md) · [Workflow](docs/workflow.md) · [Provenance and checks](docs/provenance.md)

## Start with the archived results

From the repository root, use Python 3.12 in a clean environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tools/check_results.py
python tools/figures.py
```

These commands use the aggregate CSV files in `reference/`. They check reported statistics and draw Figures 4, 6, 7, 8 and S2 in `figures/`. They do not train models. Double underscores in the CSV filenames separate original directory names.

## Rebuild from original inputs

The training scripts use Linux, Bash, CPU PyTorch and fork-based multiprocessing. Use a Linux workstation or WSL with adequate memory and several GB of free storage. Place both original ZIP files, still compressed, directly under `raw/`. The SHA-256 digests in `raw.sha256` identify the exact study inputs.

- `Fairfax_CNN_2013_2025-20261211T160520Z-1-001.zip` contains 13 annual GeoTIFFs.
- `Fairfax_UrbanHeat_Research-20261211T160056Z-1-001.zip` contains 26 annual CSVs. The supervised analysis starts in 2013. The archived benchmark code also calculates a longer series.

The input archives are separate from this repository. No public data deposit is specified here. The Earth Engine recipes in `earth_engine/` document how to generate comparable exports. Set the 2025 fractional impervious cover asset in both scripts to an accessible asset before submitting export tasks. Re-exported imagery can change and archives can differ even if their contents match. For a new export, inspect the inputs and adapt the filenames, checks and sample assertions in a separate experiment. Never substitute a new checksum as evidence of the original inputs.

### Estimation and spatial experiments

```bash
python3.12 -m venv .venv-study
source .venv-study/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r src/core/environment.txt
bash run.sh check
python tools/design_maps.py
WORKERS=2 bash run.sh core
WORKERS=2 bash run.sh spatial
python tools/site_maps.py
bash run.sh extensions
```

The check stage compares the seven predictor bands at sample centers against the tabular exports. The core stage runs the original training sequence, seed analysis, diagnostics and annual benchmarks. Spatial validation and the extensions both consume core results. The extensions run the additional sensitivity, fixed-change and matched-greening experiments. The original scenario and forecast programs set some worker counts internally.

### Direct forecasts and projections

The archived direct forecasts specify a different XGBoost version. Use a separate environment. This stage can run independently of core.

```bash
python3.12 -m venv .venv-forecast
source .venv-forecast/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r src/forecast/environment.txt
bash run.sh forecast
```

All stages write to `work/`. To use a separate directory of raw exports set `RAW` to its absolute path. Use a new working directory for changed inputs or settings. Some original scripts resume from cached folds. Keep the working directories separate because the experiments use different implementations with identical filenames. For an interrupted run, inspect the relevant commands in `run.sh` and the archived scripts before resuming.

## Interpretation

Model selection overlapped the evaluation period. Hottest sites were classified by observed LST. Scenario changes measure sensitivity and do not establish causal effects. Future projections exclude future weather and land-use scenarios. The code and data provenance notes describe the checks completed for this release.
