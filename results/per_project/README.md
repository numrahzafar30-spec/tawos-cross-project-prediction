#Project-Level Performance Analysis

This folder contains the project-level evaluation and
follow-up diagnostics for cross-project issue resolution
prediction using the TAWOS dataset.

## Scope
- 39 held-out projects and 352,632 issues
- Ridge, Random Forest, XGBoost and median baselines
- Project-level MAE and RMSE comparisons
- Paired model differences and bootstrap confidence intervals
- Resolution-duration analysis of seven high-error projects
- Issue-level error concentration and long-duration effects

## Key Findings
- Seven projects consistently exhibit MAE above 500 days.
- Nonlinear models provide modest RMSE improvements.
- MAE improvements over Ridge are not consistent.
- Issues lasting over 730 days represent 17.92% of the
  test cohort but account for approximately 95.5% of
  the squared prediction errors.

## Reproducibility
All results and figures were generated in
notebooks/01_TAWOS_Data_Exploration.ipynb.

## Limitations
Findings are based on retrospectively resolved issues.
Project-isolated LOPO evaluation does not impose a
global chronological training cutoff. Duration-group
analyses are retrospective diagnostics, not predictors
available when an issue is created.

