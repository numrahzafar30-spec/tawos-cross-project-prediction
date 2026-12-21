"""TAWOS-32: fixed-configuration Random Forest and XGBoost under 39-project LOPO.

Save in MSc_Thesis_TAWOS/notebooks/ and run from the Jupyter notebook:
    %run tawos32_nonlinear_lopo_comparison.py

Uses the ORIGINAL four creation-time calendar predictors, the same corrected
352,632-issue cohort and the same project-isolated LOPO folds as the verified
median/Ridge baselines. No database or online connection is required.

Model choices are PRE-SPECIFIED: no tuning or feature/model selection using
outer held-out test scores. Both nonlinear models fit log1p(Resolution_Days)
on training data and predict nonnegative days via expm1.

For an 8 GB laptop: 2 CPU threads; bounded depth/size; Random Forest samples
at most 60,000 training observations per tree (it does NOT train every tree
on the full training fold). XGBoost uses all training rows, with per-tree
subsampling. This resource limit is a methodological consideration.
"""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import LeaveOneGroupOut
from threadpoolctl import threadpool_limits

try:
    import xgboost as xgb
except ImportError as exc:
    raise ImportError(
        "XGBoost is required for TAWOS-32. Install in this Jupyter kernel "
        "using '%pip install xgboost', restart the kernel if prompted, "
        "then run the script again."
    ) from exc

FEATURES = ["Creation_Year", "Creation_Month", "Creation_Weekday", "Creation_Hour"]
RF_CONFIG = dict(
    n_estimators=60,
    max_depth=12,
    min_samples_leaf=20,
    max_features=1.0,
    max_samples=60_000,
    bootstrap=True,
    random_state=42,
    n_jobs=2,
)
XGB_CONFIG = dict(
    n_estimators=120,
    max_depth=4,
    learning_rate=0.07,
    min_child_weight=20,
    subsample=0.85,
    colsample_bytree=1.0,
    objective="reg:squarederror",
    tree_method="hist",
    max_bin=64,
    reg_lambda=1.0,
    random_state=42,
    n_jobs=2,
    verbosity=0,
)


def locate_root() -> Path:
    paths = [
        Path(__file__).resolve().parent.parent,
        Path(__file__).resolve().parent,
        Path.cwd().parent,
        Path.cwd(),
        Path.home() / "Documents/MSc_Thesis_TAWOS",
    ]
    for root in paths:
        if (root / "data/processed/tawos_initial_modelling_table.csv").is_file():
            return root
    raise FileNotFoundError("Could not locate data/processed/tawos_initial_modelling_table.csv")


def metrics(y_true, y_pred):
    error = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.abs(error).mean()), float(np.sqrt(np.square(error).mean()))


def run_experiment(root=None, expected_rows=352_632, expected_projects=39,
                   require_baselines=True, save_results=True):
    root = Path(root) if root is not None else locate_root()
    data_file = root / "data/processed/tawos_initial_modelling_table.csv"
    data = pd.read_csv(data_file)
    required = ["Issue_ID", "Project_ID", "Resolution_Days", *FEATURES]
    if not set(required).issubset(data.columns):
        raise ValueError(f"Missing columns: {set(required) - set(data.columns)}")
    if len(data) != expected_rows or data.Project_ID.nunique() != expected_projects:
        raise AssertionError("Unexpected cohort size or number of projects")
    if not data.Issue_ID.is_unique or data[required].isna().any().any():
        raise AssertionError("Duplicate issue IDs or missing values")
    X = data[FEATURES].to_numpy(dtype=np.float32)
    y = data.Resolution_Days.to_numpy(dtype=np.float64)
    groups = data.Project_ID.to_numpy()
    issues = data.Issue_ID.to_numpy()
    if not np.isfinite(X).all() or not np.isfinite(y).all() or (y < 0).any():
        raise AssertionError("Bad numerical values or negative target")

    # Read-only, previously verified benchmarks. The model table, held-out
    # projects and test counts must match exactly before we can compare scores.
    baseline_dir = root / "results/baselines"
    existing = None
    if require_baselines:
        ridge_path = baseline_dir / "ridge_lopo_project_metrics.csv"
        median_path = baseline_dir / "median_baseline_project_metrics.csv"
        if not ridge_path.is_file() or not median_path.is_file():
            raise FileNotFoundError(
                "Both prior median and Ridge LOPO project metrics are required "
                "under results/baselines/."
            )
        ridge = pd.read_csv(ridge_path)[
            ["Test_Project_ID", "Test_Issues", "Ridge_MAE_Days", "Ridge_RMSE_Days"]
        ]
        median = pd.read_csv(median_path)[
            ["Test_Project_ID", "Test_Issues", "MAE_Days", "RMSE_Days"]
        ].rename(columns={"Test_Issues": "Median_Test_Issues",
                          "MAE_Days": "Median_MAE_Days", "RMSE_Days": "Median_RMSE_Days"})
        existing = ridge.merge(median, on="Test_Project_ID", validate="one_to_one")
        if len(existing) != expected_projects or not (
            existing.Test_Issues == existing.Median_Test_Issues
        ).all():
            raise AssertionError("Baseline project counts do not match")

    start = time.perf_counter()
    project_rows, issue_rows = [], []
    logo = LeaveOneGroupOut()
    with threadpool_limits(limits=2):
        for fold, (train_idx, test_idx) in enumerate(
            logo.split(X, y, groups), start=1
        ):
            fold_start = time.perf_counter()
            train_proj = set(groups[train_idx])
            test_proj = set(groups[test_idx])
            assert len(test_proj) == 1 and train_proj.isdisjoint(test_proj)
            assert len(train_proj) == expected_projects - 1
            project_id = int(groups[test_idx[0]])
            x_train, x_test = X[train_idx], X[test_idx]
            target_train, target_test = y[train_idx], y[test_idx]
            log_train = np.log1p(target_train)

            # Fixed reproducible configuration; RF uses train-only bootstrap.
            rf = RandomForestRegressor(**{
                **RF_CONFIG, "max_samples": min(RF_CONFIG["max_samples"], len(train_idx))
            })
            rf.fit(x_train, log_train)
            pred_rf = np.maximum(np.expm1(rf.predict(x_test)), 0.0)

            gb = xgb.XGBRegressor(**XGB_CONFIG)
            gb.fit(x_train, log_train, verbose=False)
            pred_xgb = np.maximum(np.expm1(gb.predict(x_test)), 0.0)

            if not np.isfinite(pred_rf).all() or not np.isfinite(pred_xgb).all():
                raise AssertionError(f"Non-finite predictions in Project {project_id}")
            rf_mae, rf_rmse = metrics(target_test, pred_rf)
            xgb_mae, xgb_rmse = metrics(target_test, pred_xgb)
            project_rows.append({
                "Fold": fold,
                "Test_Project_ID": project_id,
                "Test_Issues": int(len(test_idx)),
                "RF_MAE_Days": rf_mae,
                "RF_RMSE_Days": rf_rmse,
                "XGBoost_MAE_Days": xgb_mae,
                "XGBoost_RMSE_Days": xgb_rmse,
                "Fold_Runtime_Seconds": round(time.perf_counter() - fold_start, 3),
            })
            issue_rows.append(pd.DataFrame({
                "Issue_ID": issues[test_idx],
                "Test_Project_ID": groups[test_idx],
                "Actual_Days": target_test,
                "RF_Predicted_Days": pred_rf,
                "XGBoost_Predicted_Days": pred_xgb,
            }))
            if fold % 5 == 0 or fold == expected_projects:
                print(f"Completed {fold}/{expected_projects} LOPO folds "
                      f"({time.perf_counter() - start:.1f}s elapsed)", flush=True)

    per_project = pd.DataFrame(project_rows).sort_values(
        "Test_Project_ID"
    ).reset_index(drop=True)
    predictions = pd.concat(issue_rows, ignore_index=True)
    assert len(per_project) == expected_projects
    assert per_project.Test_Project_ID.is_unique
    assert len(predictions) == len(data)
    assert predictions.Issue_ID.is_unique
    assert per_project.Test_Issues.sum() == len(data)
    assert set(predictions.Issue_ID) == set(data.Issue_ID)

    if existing is not None:
        comparison = per_project.merge(existing, on="Test_Project_ID", validate="one_to_one", suffixes=("", "_Saved"))
        assert len(comparison) == expected_projects
        assert (comparison.Test_Issues == comparison.Test_Issues_Saved).all()
        comparison = comparison.drop(columns="Median_Test_Issues")
        baseline_check = (f"PASS: all {expected_projects} held-out test project IDs and issue counts "
                          "match saved median/Ridge baseline")
    else:
        comparison = per_project.copy()
        baseline_check = "Not checked: synthetic/test mode only"

    summary_rows = []
    methods = [
        ("Random_Forest", "RF_MAE_Days", "RF_RMSE_Days", "RF_Predicted_Days"),
        ("XGBoost", "XGBoost_MAE_Days", "XGBoost_RMSE_Days", "XGBoost_Predicted_Days"),
    ]
    for name, mae_col, rmse_col, pred_col in methods:
        pooled_mae, pooled_rmse = metrics(predictions.Actual_Days, predictions[pred_col])
        summary_rows.append({
            "Model": name, "Projects": expected_projects, "Test_Issues": int(len(data)),
            "Macro_MAE_Days": float(comparison[mae_col].mean()),
            "Macro_RMSE_Days": float(comparison[rmse_col].mean()),
            "Pooled_MAE_Days": pooled_mae,
            "Pooled_RMSE_Days": pooled_rmse,
        })
    if existing is not None:
        for name, mae_col, rmse_col in [
            ("Training_Median", "Median_MAE_Days", "Median_RMSE_Days"),
            ("Ridge_4_Features", "Ridge_MAE_Days", "Ridge_RMSE_Days"),
        ]:
            n = comparison.Test_Issues.to_numpy(dtype=float)
            maes = comparison[mae_col].to_numpy(dtype=float)
            rmses = comparison[rmse_col].to_numpy(dtype=float)
            summary_rows.append({
                "Model": name, "Projects": expected_projects, "Test_Issues": int(n.sum()),
                "Macro_MAE_Days": float(maes.mean()),
                "Macro_RMSE_Days": float(rmses.mean()),
                "Pooled_MAE_Days": float(np.average(maes, weights=n)),
                "Pooled_RMSE_Days": float(np.sqrt(np.average(rmses**2, weights=n))),
            })
    summary = pd.DataFrame(summary_rows)

    elapsed = time.perf_counter() - start
    report = {
        "task": "TAWOS-32", "evaluation": "LeaveOneGroupOut",
        "projects": int(expected_projects), "eligible_issues": int(len(data)),
        "features": FEATURES,
        "target": "Resolution_Days; log1p fit, expm1 inverse and nonnegative clamp",
        "models": {"Random_Forest": RF_CONFIG, "XGBoost": XGB_CONFIG},
        "training_notes": "All training rows from 38 projects are available to each fold; "
            "RF uses a 60,000-observation bootstrap sample per tree, while XGBoost "
            "trains on the full training population with subsample=0.85 each round. "
            "Parameters fixed before inspecting held-out results; no tuning.",
        "checks": {"one_test_project_per_fold": True,
                   "training_and_test_project_sets_disjoint": True,
                   "each_issue_tested_exactly_once": True,
                   "baseline_test_membership_and_sizes": baseline_check,
                   "nonnegative_finite_predictions": True},
        "seconds": round(elapsed, 3),
        "packages": {"python": sys.version.split()[0],
                     "numpy": np.__version__, "pandas": pd.__version__,
                     "xgboost": xgb.__version__,
                     "platform": platform.platform()},
        "caveats": [
            "No within-training nested tuning was performed; configurations are fixed.",
            "Cross-project LOPO does not impose global chronological train/test ordering.",
            "Target availability is restricted to eligible issues with valid resolution dates.",
            "RF uses per-tree bootstrap subsampling; model complexity is deliberately bounded."
        ]
    }
    if save_results:
        out = root / "results/nonlinear"
        out.mkdir(parents=True, exist_ok=True)
        per_project.to_csv(out / "nonlinear_lopo_project_metrics.csv", index=False)
        summary.to_csv(out / "nonlinear_lopo_overall_summary.csv", index=False)
        comparison.to_csv(out / "nonlinear_lopo_vs_baselines_by_project.csv", index=False)
        # Compressed to make issue-level reproducibility evidence manageable.
        predictions.to_csv(out / "nonlinear_lopo_predictions.csv.gz", index=False, compression="gzip")
        (out / "nonlinear_validation_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        print("\nSaved experiment evidence to:", out)

    print("\n=== TAWOS-32: NONLINEAR LOPO RESULTS (DAYS) ===")
    print(summary.round(3).to_string(index=False))
    print("\nLargest XGBoost project-level MAE errors:")
    print(per_project.nlargest(5, "XGBoost_MAE_Days")[[
        "Test_Project_ID", "Test_Issues", "RF_MAE_Days", "XGBoost_MAE_Days"
    ]].round(3).to_string(index=False))
    print("\nBaseline membership verification:", baseline_check)
    print(f"Runtime: {elapsed:.1f} seconds")
    return summary, per_project, report


if __name__ == "__main__":
    run_experiment()
