"""TAWOS-52: within-project chronological evaluation vs saved LOPO baselines.

Run from the user's existing Jupyter environment or Python venv.
Works only with local MSc_Thesis_TAWOS data and previously saved LOPO predictions.
"""
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path.home() / "Documents" / "MSc_Thesis_TAWOS"
MODEL_CSV = ROOT / "data/processed/tawos_initial_modelling_table.csv"
DATE_CSV = ROOT / "data/processed/tawos_chronological_timestamps.csv"
BASE = ROOT / "results/baselines"
OUT = ROOT / "results/chronological"
FEATURES = ["Creation_Year", "Creation_Month", "Creation_Weekday", "Creation_Hour"]
MIN_TRAIN, MIN_TEST = 30, 20
SPLIT_FRAC = 0.80

for path in [MODEL_CSV, DATE_CSV, BASE / "median_baseline_predictions.csv", BASE / "ridge_lopo_predictions.csv"]:
    if not path.exists():
        raise FileNotFoundError(f"Required input not found: {path}")

start = time.perf_counter()
model_df = pd.read_csv(MODEL_CSV)
date_df = pd.read_csv(DATE_CSV, parse_dates=["Creation_Date", "Resolution_Date"])
assert len(model_df) == len(date_df) == 352_632
assert model_df.Issue_ID.is_unique and date_df.Issue_ID.is_unique
assert model_df.Project_ID.nunique() == date_df.Project_ID.nunique() == 39
assert date_df[["Creation_Date", "Resolution_Date"]].notna().all().all()
assert (date_df.Resolution_Date >= date_df.Creation_Date).all()

# Exact one-to-one join; no new information is introduced into the predictor matrix.
data = model_df.merge(date_df, on=["Issue_ID", "Project_ID"], how="inner", validate="one_to_one")
assert len(data) == 352_632
assert data[FEATURES + ["Resolution_Days"]].notna().all().all()
assert np.isfinite(data[FEATURES + ["Resolution_Days"]].to_numpy(dtype=float)).all()
assert (data.Resolution_Days >= 0).all()

folds, predictions = [], []
for project_id, project in data.groupby("Project_ID", sort=True):
    project = project.sort_values(["Creation_Date", "Issue_ID"], kind="mergesort")
    n = len(project)
    # Timestamp-based 80/20 cutoff; ALL rows tied at cutoff go into test.
    cutoff = project.iloc[int(np.floor(SPLIT_FRAC * n))].Creation_Date
    older = project.loc[project.Creation_Date < cutoff]
    # A training label is known at cutoff only when its resolution date <= cutoff.
    train = older.loc[older.Resolution_Date <= cutoff]
    test = project.loc[project.Creation_Date >= cutoff]
    eligible = len(train) >= MIN_TRAIN and len(test) >= MIN_TEST
    folds.append({
        "Test_Project_ID": int(project_id),
        "Project_Eligible_Issues": n,
        "Cutoff": cutoff.isoformat(),
        "Created_Before_Cutoff": len(older),
        "Training_Labels_Known_At_Cutoff": len(train),
        "Precutoff_Issues_Without_Known_Labels": len(older) - len(train),
        "Chronological_Test_Issues": len(test),
        "Status": "Evaluated" if eligible else "Skipped_Minimum_Sample_Threshold",
    })
    if not eligible:
        print(f"Project {project_id}: skipped (train={len(train)}, test={len(test)})")
        continue

    assert train.Issue_ID.is_unique and test.Issue_ID.is_unique
    assert set(train.Issue_ID).isdisjoint(set(test.Issue_ID))
    assert train.Creation_Date.max() < cutoff
    assert train.Resolution_Date.max() <= cutoff
    assert test.Creation_Date.min() >= cutoff

    x_train, x_test = train[FEATURES], test[FEATURES]
    y_train, y_test = train.Resolution_Days.to_numpy(), test.Resolution_Days.to_numpy()
    median_pred = np.full(len(test), float(np.median(y_train)))
    ridge = TransformedTargetRegressor(
        regressor=Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=1.0)),
        ]),
        func=np.log1p,
        inverse_func=np.expm1,
    )
    ridge.fit(x_train, y_train)
    np.testing.assert_allclose(
        ridge.regressor_.named_steps["scaler"].mean_,
        x_train.mean().to_numpy(dtype=float),
        rtol=1e-9, atol=1e-7,
    )
    ridge_pred = np.maximum(ridge.predict(x_test), 0.0)
    assert np.isfinite(ridge_pred).all()
    predictions.append(pd.DataFrame({
        "Issue_ID": test.Issue_ID.to_numpy(),
        "Test_Project_ID": int(project_id),
        "Actual_Days": y_test,
        "Temporal_Median_Predicted_Days": median_pred,
        "Temporal_Ridge_Predicted_Days": ridge_pred,
    }))
    print(f"Project {project_id}: train={len(train)}, test={len(test)}, "
          f"median MAE={np.mean(np.abs(y_test - median_pred)):.2f}, "
          f"Ridge MAE={np.mean(np.abs(y_test - ridge_pred)):.2f}")

fold_df = pd.DataFrame(folds)
if not predictions:
    raise RuntimeError("No projects met the minimum sample thresholds; review the fold summary.")
pred_df = pd.concat(predictions, ignore_index=True)
assert pred_df.Issue_ID.is_unique

# Compare on the EXACT same chronological test issues as existing LOPO predictions.
for prefix, file_name in [
    ("LOPO_Median", "median_baseline_predictions.csv"),
    ("LOPO_Ridge", "ridge_lopo_predictions.csv"),
]:
    loo = pd.read_csv(BASE / file_name)
    required = {"Issue_ID", "Test_Project_ID", "Actual_Days", "Predicted_Days"}
    assert required.issubset(loo.columns), f"Missing LOPO columns in {file_name}"
    assert loo.Issue_ID.is_unique
    loo = loo[["Issue_ID", "Test_Project_ID", "Actual_Days", "Predicted_Days"]].rename(
        columns={"Actual_Days": f"{prefix}_Actual_Days", "Predicted_Days": f"{prefix}_Predicted_Days"}
    )
    pred_df = pred_df.merge(
        loo, on=["Issue_ID", "Test_Project_ID"], how="left", validate="one_to_one", indicator=True
    )
    assert pred_df["_merge"].eq("both").all(), f"Missing matched LOPO predictions: {file_name}"
    np.testing.assert_allclose(
        pred_df.Actual_Days, pred_df[f"{prefix}_Actual_Days"], rtol=1e-7, atol=1e-5
    )
    pred_df = pred_df.drop(columns=["_merge", f"{prefix}_Actual_Days"])

model_columns = {
    "Temporal_Median": "Temporal_Median_Predicted_Days",
    "Temporal_Ridge": "Temporal_Ridge_Predicted_Days",
    "LOPO_Median_Matched": "LOPO_Median_Predicted_Days",
    "LOPO_Ridge_Matched": "LOPO_Ridge_Predicted_Days",
}

def scores(truth, pred):
    error = np.asarray(truth, dtype=float) - np.asarray(pred, dtype=float)
    return float(np.mean(np.abs(error))), float(np.sqrt(np.mean(error ** 2)))

per_project = []
for project_id, group in pred_df.groupby("Test_Project_ID", sort=True):
    for model_name, col in model_columns.items():
        mae, rmse = scores(group.Actual_Days, group[col])
        per_project.append({
            "Test_Project_ID": int(project_id), "Model": model_name,
            "Test_Issues": len(group), "MAE_Days": mae, "RMSE_Days": rmse,
        })
project_df = pd.DataFrame(per_project)
summary = []
for model_name, col in model_columns.items():
    subset = project_df.loc[project_df.Model == model_name]
    pooled_mae, pooled_rmse = scores(pred_df.Actual_Days, pred_df[col])
    summary.append({
        "Model": model_name, "Projects": len(subset), "Test_Issues": len(pred_df),
        "Macro_MAE_Days": float(subset.MAE_Days.mean()),
        "Macro_RMSE_Days": float(subset.RMSE_Days.mean()),
        "Pooled_MAE_Days": pooled_mae, "Pooled_RMSE_Days": pooled_rmse,
    })
summary_df = pd.DataFrame(summary)

wide = project_df.pivot(index=["Test_Project_ID", "Test_Issues"], columns="Model", values=["MAE_Days", "RMSE_Days"])
wide.columns = [f"{metric}_{model}" for metric, model in wide.columns]
wide = wide.reset_index()
for metric in ["MAE_Days", "RMSE_Days"]:
    wide[f"Temporal_minus_LOPO_Ridge_{metric}"] = (
        wide[f"{metric}_Temporal_Ridge"] - wide[f"{metric}_LOPO_Ridge_Matched"]
    )

OUT.mkdir(parents=True, exist_ok=True)
fold_df.to_csv(OUT / "chronological_fold_summary.csv", index=False)
pred_df.to_csv(OUT / "chronological_matched_predictions.csv", index=False)
project_df.to_csv(OUT / "chronological_project_metrics.csv", index=False)
summary_df.to_csv(OUT / "chronological_overall_summary.csv", index=False)
wide.to_csv(OUT / "chronological_vs_lopo_by_project.csv", index=False)
report = {
    "task": "TAWOS-52", "status": "computed",
    "protocol": "80-percent project-specific creation-time cutoff, tied timestamps assigned to test",
    "training_outcomes": "Only issues created before and resolved by cutoff",
    "training_projects": "Same project only",
    "test_issues": "Newly created on/after cutoff, within eligible observed-resolved cohort",
    "min_training_labels": MIN_TRAIN, "min_test_issues": MIN_TEST,
    "total_source_issues": int(len(data)),
    "total_projects": int(data.Project_ID.nunique()),
    "evaluated_projects": int(len(predictions)),
    "skipped_projects": int((fold_df.Status != "Evaluated").sum()),
    "matched_chronological_test_issues": int(len(pred_df)),
    "no_train_test_issue_overlap": True,
    "cutoff_and_label_availability_checks": True,
    "same_test_issues_for_lopo_and_temporal": True,
    "important_limitations": [
        "Observed-resolved-issue eligibility can introduce selection bias.",
        "LOPO training data from other projects are not restricted to the same time cutoff.",
        "LOPO vs chronological errors compare different training populations and do not isolate a causal effect.",
        "Project-wise results exclude projects without sufficient known training labels.",
    ],
    "runtime_seconds": round(time.perf_counter() - start, 3),
}
(OUT / "chronological_validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

print("\n=== TAWOS-52: MATCHED-CONTROL RESULTS (DAYS) ===")
print(summary_df.round(3).to_string(index=False))
print("\nEvaluated projects:", report["evaluated_projects"], "/", report["total_projects"])
print("Matched test issues:", report["matched_chronological_test_issues"])
print("Excluded projects:", report["skipped_projects"])
print("Evidence saved to:", OUT)
