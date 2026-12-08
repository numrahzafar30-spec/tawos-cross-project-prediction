# TAWOS-53 — Safe Feature Extraction Plan

## Dataset
352,632 eligible issues across 39 projects.

## Confirmed starting predictors
Creation_Year, Creation_Month,
Creation_Weekday and Creation_Hour.

## Proposed safe candidate exploration
- Day of month derived from Creation_Date.
- Cyclical representations of existing
  calendar predictors.

These candidates are creation-time-safe,
but predictive usefulness is untested.
Cyclical encodings add no new raw information.

## Deferred candidates
Creator_ID:
No exact creator IDs shared across projects.
Identifier provenance remains unresolved.

Initial Issue Type:
Historical reconstruction is promising,
but coverage and consistency are incomplete.

## Excluded snapshots
Stored Type, Priority, Assignee_ID,
Title, Description and future outcome fields.

## Experimental safeguards
- Retain the 39-project LOPO protocol.
- Keep Project_ID grouping-only.
- Keep Issue_ID tracking-only.
- Fit preprocessing using training projects.
- Use training-only validation for feature
  or hyperparameter selection.
- Never use outer held-out test outcomes
  to select additional features.
- Do not claim improvements without
  a valid matched experiment.
