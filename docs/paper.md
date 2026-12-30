# Where to find each analysis

Paths below are relative to `src/`. Original research reports and source comments predate the final paper. Use the numbering in this index.

| Paper item | Code and output |
|---|---|
| Table 1, Sections 2.1–2.2 | Both Earth Engine scripts, core/check.py, core/split.py and tools/samples.py. The complete 15 × 15 window defines the common analysis set. |
| Table 2, Section 2.5 | core/repeat.py, rerun.py and synth.py. Seed 590 is the original run. The other four seeds are 42, 100, 2025 and 123. |
| Table 3 | core/synth.py → seed_stability.csv. Average eight annual scores within a run, then average five runs. The ensemble row is separate. |
| Table 4 | core/repeat.py, rerun.py and synth.py → experiments_summary.csv. Use spatiotemporal rows point, coords, neighbors and 590. |
| Table 5 | spatial/benchmark.py, assess.py, far/assess_far.py and compare.py → comparison.csv. Use base, wide and far for 4 km, 8 km and east–west tests. Exclude the calibration row. |
| Table 6 | sens/yearly.py → checks.csv. Use the original subset and average mae, hot10 and hot5 across summers for each model. |
| Table 7 | forecast/evaluate.py, future.py and outlook_summary.py → summary.csv and future_means.csv. Annual benchmarks come from core/outlook.py, series recent in forecast_model.csv and outlook.csv. |
| Table 8 | forecast/forecast.py and evaluate.py → summary.csv. Use the 20 model configurations. The three additional rows are benchmarks. |
| Table S1 | core/synth.py → experiments_annual.csv. Average the five numeric variants by model and summer for spatiotemporal tests. Use core/check.py with complete windows for counts and observed means. |
| Table S2 | core/trees.py, neural.py, networks.py and summarize.py → results/summary.csv and annual_scores.csv. Use the all subset, seed 590. |
| Table S3 | core/synth.py → seed_stability.csv and sens/yearly.py → checks.csv for the observation-count and block-interior subsets. |
| Table S4 | core/comparisons.py → paired_MAE.csv. The paired difference uses seed 590 and 2,000 block resamples. This explains the 0.235 °C estimate versus the five-run 0.25 °C result. |
| Figures 1–3 | Earth Engine exports, core/check.py, core/split.py, spatial/split.py and spatial/far/split.py. New sample and split diagrams in tools/design_maps.py and the workflow in docs/workflow.md. |
| Figure 4 | core/effects.py and synth.py → SHAP_ranking.csv. |
| Figures 5 and S1 | spatial/assess.py and far/assess_far.py → predictions.csv.gz in each directory. tools/site_maps.py uses signed errors in °C. |
| Figure 6 | spatial/trees.py and assess.py → coverage_annual.csv. Use the separate 8 km calibration experiment. |
| Figure 7 | scenario/sensitivity.py and summarize8.py, then matching/match.py and score.py → figure_means.csv. Matched greening replaces the three earlier vegetation-only comparisons. The fixed scenarios supply D5, D10, D15, IG and ID. |
| Figure 8 | core/outlook.py → annual_sample.csv and the recent linear trend. forecast/outlook_summary.py → future_means.csv for the three direct models. |
| Figure S2 and spatial autocorrelation | core/diagnose.py → cover_errors.csv and moran.csv. Use pooled spatiotemporal records for the cover comparison. |

## Three forecast errors

The 2020 origin has 4,767 sites with complete input windows. Observed target-year temperatures can be used even if a target-year predictor window is incomplete. Matched counts for 2021–2025 are 4,253, 4,665, 4,342, 3,917 and 3,671. Annual benchmarks use observations before the complete-window restriction.

- all_mean_AE compares the full forecast mean with the full available observed mean.
- paired_mean_AE calculates both means on the same matched sites.
- site_MAE averages the absolute site errors over matched sites.

The paper weights the five summers equally. The direct projections use the 4,288 eligible sites in 2025. The 2030 historical linear trend of 38.02 °C uses the 2013–2025 series.
