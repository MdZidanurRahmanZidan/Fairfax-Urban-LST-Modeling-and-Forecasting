# Source inventory and verification

The directory names keep the separate experiments isolated. In particular, the prediction target and split logic vary across the files named neural.py and split.py.

| Folder | Original archive | Role |
|---|---|---|
| src/core | Fairfax_LST_Research_Package.zip | Initial 20 configurations, ablations, repeated runs, interpretation, annual benchmarks and exploratory checks |
| src/spatial | Fairfax_Spatial_Results_and_Code.zip | Geographic transfer, land-cover benchmark and interval coverage |
| src/sens | Fairfax_Sensitivity_Checks.zip | Hot-site errors and observation and location sensitivity |
| src/scenario | Fairfax_Scenario_Checks.zip | Fixed landscape modifications and range checks |
| src/matching | Fairfax_Matching_Analysis.zip | Historical within-class matching and final comparison |
| src/forecast | Fairfax_Forecast_Analysis.zip | Direct forecasts, evaluation and projections |

All 51 Python files and three shell scripts under src were copied from these six archives. The original Python fragment scenario_nn_body.txt is required by scenario_nn.py. The Earth Engine files were renamed from .txt to .js and the account-specific asset path was replaced with a configurable project placeholder. The CPU forecast environment file was transcribed from the original forecast README. The other environment files were copied from their archives.

The original core program produces an earlier research report, intermediate plots and exploratory analyses. Those documents use older numbering, broader benchmarks and earlier scenarios. Consult the paper index for the final selections. The two older patch-comparison archives are superseded by the core analysis. Raw observations, site identifiers, saved model predictions and original map files are excluded from this public package.

## Added for this release

The root runner, tools, summary checks, documentation and workflow diagram were prepared for this release. The reference CSV files were copied from archived results. The runner builds the seed-590 spatial input from the core predictions and builds a temporary scenario ZIP from regenerated summaries for the matching code. The chart and map helpers give new visualizations. The original final layout scripts were unavailable. The sample plot shows site categories and omits the land-cover raster and locator inset. The validation diagram illustrates one fold and one east–west direction on the 2025 sample. Point maps omit boundary artwork. Use the study figures for the final layouts.

## Checks performed

- Confirmed the SHA-256 digests of both raw input archives. Ran the raster alignment checks and validated the site counts. The common window yielded 57,085 records at 6,591 locations and 36,213 evaluation records at 6,056 locations.
- Ran the original core validation on archived predictions, including 432 annual model and input comparisons. Checked the five distinct seeds in both training code and results.
- Regenerated the spatial base table and compared its values with the archive. Recalculated the geographic comparison and annual coverage tables from saved fold outputs. Reran the annual sensitivity script and compared its checks table with the archive.
- Verified the retrospective forecast scores from saved site predictions. Ran the aggregate checks, rendered the new figures and syntax-checked the source files.
- Full retraining, Earth Engine exports and fresh installations of both complete training environments remain unverified. Reproduction can depend on package versions and numerical libraries.
