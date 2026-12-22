Robustness and Target Sensitivity

This folder contains retrospective robustness checks for cross-project issue-resolution prediction using the TAWOS dataset.

Scope

The analyses reuse existing Ridge, Random Forest and XGBoost predictions across 352,632 eligible issues and 39 held-out projects. No models were retrained.

Analyses

resolution_duration_sensitivity_summary.csv — Overall model performance for the complete cohort and the retrospective subset of issues resolved within 730 days.

resolution_duration_sensitivity_by_project.csv — Project-level results for both cohorts.

target_definition_sensitivity.csv — Model evaluation using timestamp-derived versus stored resolution duration.

target_duration_discrepancies_by_project.csv — Project-level differences between the two duration definitions.

Main Findings

The model with the lowest pooled MAE changes from XGBoost on the full cohort to Ridge when issues with observed resolution durations above 730 days are excluded.

A total of 75,060 eligible issues have stored durations differing from timestamp-derived durations by more than one minute. Despite these discrepancies, rescoring against the stored target does not change model rankings.

Limitations

Duration-based subgroups are defined retrospectively using known outcomes and cannot be used for model selection at issue creation.

The analysis excludes issues without valid observed resolution dates. The results do not establish prospective performance or causal explanations.

Reproducibility

All analyses were performed in the existing Jupyter research notebook. The CSV files preserve the numerical results.
