"""TAWOS-54 — locked calendar-feature experiment under 39-fold LOPO.

Run in the user's Jupyter notebook after saving this file under notebooks/:
    %run tawos54_calendar_feature_comparison.py

No database call. Reads the existing corrected modelling cohort and the
verified issue-creation timestamps, then evaluates the original four-feature
Ridge model against ONE prespecified extended calendar feature set.
"""
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ORIGINAL = ["Creation_Year", "Creation_Month", "Creation_Weekday", "Creation_Hour"]
ADDED = [
    "Creation_DayOfMonth", "Month_sin", "Month_cos", "Weekday_sin",
    "Weekday_cos", "Hour_sin", "Hour_cos",
]
EXTENDED = ORIGINAL + ADDED


def locate_root():
    candidates = [
        Path(__file__).resolve().parent,
        Path(__file__).resolve().parent.parent,
        Path.cwd(),
        Path.cwd().parent,
        Path.home() / "Documents/MSc_Thesis_TAWOS",
    ]
    for candidate in candidates:
        if (candidate / "data/processed/tawos_initial_modelling_table.csv").exists():
            return candidate
    raise FileNotFoundError("Cannot find data/processed/tawos_initial_modelling_table.csv")


def ridge_model():
    return TransformedTargetRegressor(
        regressor=Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=1.0)),
        ]),
        func=np.log1p,
        inverse_func=np.expm1,
    )


def load_and_prepare(root, expected_rows=352_632, expected_projects=39):
    base = root / "data/processed"
    model_path = base / "tawos_initial_modelling_table.csv"
    dates_path = base / "tawos_chronological_timestamps.csv"
    for path in (model_path, dates_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing input: {path}")

    model = pd.read_csv(model_path)
    dates = pd.read_csv(dates_path, parse_dates=["Creation_Date"])
    assert len(model) == len(dates) == expected_rows
    assert model.Issue_ID.is_unique and dates.Issue_ID.is_unique
    assert model.Project_ID.nunique() == dates.Project_ID.nunique() == expected_projects
    assert dates.Creation_Date.notna().all()
    assert not model[ORIGINAL + ["Resolution_Days"]].isna().any().any()
    assert np.isfinite(model[ORIGINAL + ["Resolution_Days"]].to_numpy(dtype=float)).all()
    assert (model.Resolution_Days >= 0).all()

    d = model.merge(
        dates[["Issue_ID", "Project_ID", "Creation_Date"]],
        on=["Issue_ID", "Project_ID"], how="left", validate="one_to_one", sort=False,
        indicator=True,
    )
    assert len(d) == expected_rows and d["_merge"].eq("both").all()
    d.drop(columns="_merge", inplace=True)

    # This confirms that the timestamp extract belongs to exactly the same cohort
    # and uses the same calendar semantics as the original four features.
    date_checks = {
        "Creation_Year": d.Creation_Date.dt.year,
        "Creation_Month": d.Creation_Date.dt.month,
        "Creation_Weekday": d.Creation_Date.dt.weekday,  # MySQL WEEKDAY: Monday=0
        "Creation_Hour": d.Creation_Date.dt.hour,
    }
    for col, recovered in date_checks.items():
        if not (d[col].to_numpy() == recovered.to_numpy()).all():
            raise AssertionError(f"Date reconstruction mismatch: {col}")

    d["Creation_DayOfMonth"] = d.Creation_Date.dt.day.astype("int16")
    for name, values, period in [
        ("Month", d.Creation_Month.to_numpy(dtype=float) - 1, 12),
        ("Weekday", d.Creation_Weekday.to_numpy(dtype=float), 7),
        ("Hour", d.Creation_Hour.to_numpy(dtype=float), 24),
    ]:
        angle = 2.0 * np.pi * values / period
        d[f"{name}_sin"] = np.sin(angle)
        d[f"{name}_cos"] = np.cos(angle)
    assert len(EXTENDED) == 11
    assert np.isfinite(d[EXTENDED].to_numpy(dtype=float)).all()
    return d


def compute_metrics(actual, predicted):
    diff = actual - predicted
    return float(np.mean(np.abs(diff))), float(np.sqrt(np.mean(diff**2)))


def run_experiment(root=None, expected_rows=352_632, expected_projects=39,
                   require_saved_baseline=True, save_results=True):
    root = Path(root) if root is not None else locate_root()
    started = time.perf_counter()
    df = load_and_prepare(root, expected_rows, expected_projects)
    project_ids = df.Project_ID.to_numpy()
    values = df.Resolution_Days.to_numpy(dtype=np.float64)
    X_initial = df[ORIGINAL].to_numpy(dtype=np.float64)
    X_extended = df[EXTENDED].to_numpy(dtype=np.float64)

    logo = LeaveOneGroupOut()
    results, predictions = [], []
    for fold_no, (train_ix, test_ix) in enumerate(
        logo.split(X_initial, values, project_ids), start=1
    ):
        assert len(np.unique(project_ids[test_ix])) == 1
        project_id = int(project_ids[test_ix[0]])
        assert project_id not in set(project_ids[train_ix])
        project_results = {"Fold": fold_no, "Test_Project_ID": project_id,
                           "Test_Issues": len(test_ix)}
        preds = {"Issue_ID": df.Issue_ID.to_numpy()[test_ix],
                 "Test_Project_ID": project_ids[test_ix],
                 "Actual_Days": values[test_ix]}

        for label, X in (("Original", X_initial), ("Expanded", X_extended)):
            model = ridge_model()
            model.fit(X[train_ix], values[train_ix])
            np.testing.assert_allclose(
                model.regressor_.named_steps["scaler"].mean_,
                X[train_ix].mean(axis=0), rtol=1e-9, atol=1e-7,
            )
            pred = np.maximum(model.predict(X[test_ix]), 0.0)
            assert np.isfinite(pred).all()
            mae, rmse = compute_metrics(values[test_ix], pred)
            project_results[f"{label}_MAE_Days"] = mae
            project_results[f"{label}_RMSE_Days"] = rmse
            preds[f"{label}_Prediction_Days"] = pred

        project_results["MAE_Improvement_Days"] = (
            project_results["Original_MAE_Days"] - project_results["Expanded_MAE_Days"]
        )
        project_results["RMSE_Improvement_Days"] = (
            project_results["Original_RMSE_Days"] - project_results["Expanded_RMSE_Days"]
        )
        results.append(project_results)
        predictions.append(pd.DataFrame(preds))
        if fold_no % 5 == 0 or fold_no == expected_projects:
            print(f"Completed {fold_no}/{expected_projects} LOPO folds", flush=True)

    per_project = pd.DataFrame(results).sort_values("Test_Project_ID").reset_index(drop=True)
    per_issue = pd.concat(predictions, ignore_index=True)
    assert len(per_project) == expected_projects
    assert per_project.Test_Project_ID.nunique() == expected_projects
    assert len(per_issue) == len(df)
    assert per_issue.Issue_ID.is_unique
    assert per_project.Test_Issues.sum() == len(df)

    original_check = "not checked (no baseline file required)"
    baseline_path = root / "results/baselines/ridge_lopo_project_metrics.csv"
    if require_saved_baseline:
        if not baseline_path.exists():
            raise FileNotFoundError(f"Saved baseline required for verification: {baseline_path}")
        previous = pd.read_csv(baseline_path)
        required = ["Test_Project_ID", "Test_Issues", "Ridge_MAE_Days", "Ridge_RMSE_Days"]
        assert all(x in previous for x in required)
        joined = per_project.merge(previous[required], on="Test_Project_ID",
                                   validate="one_to_one", suffixes=("", "_Previous"))
        assert len(joined) == expected_projects
        assert (joined.Test_Issues == joined.Test_Issues_Previous).all()
        for a, b in [("Original_MAE_Days", "Ridge_MAE_Days"),
                     ("Original_RMSE_Days", "Ridge_RMSE_Days")]:
            np.testing.assert_allclose(joined[a].to_numpy(), joined[b].to_numpy(),
                                       rtol=1e-6, atol=1e-4)
        original_check = "PASS: full per-project original Ridge results reproduce saved LOPO baseline"

    overall = []
    for label in ("Original", "Expanded"):
        pooled_mae, pooled_rmse = compute_metrics(
            per_issue.Actual_Days.to_numpy(dtype=float),
            per_issue[f"{label}_Prediction_Days"].to_numpy(dtype=float),
        )
        overall.append({
            "Model": label, "Projects": expected_projects, "Test_Issues": len(df),
            "Macro_MAE_Days": per_project[f"{label}_MAE_Days"].mean(),
            "Macro_RMSE_Days": per_project[f"{label}_RMSE_Days"].mean(),
            "Pooled_MAE_Days": pooled_mae, "Pooled_RMSE_Days": pooled_rmse,
        })
    summary = pd.DataFrame(overall)
    improved_mae = int((per_project.MAE_Improvement_Days > 0).sum())
    improved_rmse = int((per_project.RMSE_Improvement_Days > 0).sum())

    report = {
        "task": "TAWOS-54",
        "protocol": "39-project LeaveOneGroupOut, one held-out project per fold",
        "model": "StandardScaler + Ridge(alpha=1.0) + TransformedTargetRegressor(log1p/expm1); predictions clipped >= 0",
        "baseline_features": ORIGINAL,
        "expanded_features": EXTENDED,
        "feature_encoding": "month sin/cos 2pi*(month-1)/12; weekday sin/cos 2pi*weekday/7; hour sin/cos 2pi*hour/24",
        "validation": {"project_isolation": True, "fitted_preprocessing_train_only": True,
                       "same_test_membership": True, "no_fitted_feature_selection_or_tuning": True,
                       "original_baseline_check": original_check},
        "rows": int(len(df)), "projects": int(expected_projects),
        "projects_improved_mae": improved_mae, "projects_improved_rmse": improved_rmse,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "note": "Expanded feature set was fixed in advance; outer held-out test scores must not be used to select among alternative feature sets. Cyclical features encode the same raw calendar information differently. Project/time generalization remains limited by the eligible resolved-issue cohort.",
    }

    if save_results:
        output = root / "results/calendar_features"
        output.mkdir(parents=True, exist_ok=True)
        per_project.to_csv(output / "calendar_features_project_metrics.csv", index=False)
        summary.to_csv(output / "calendar_features_overall_summary.csv", index=False)
        per_issue.to_csv(output / "calendar_features_lopo_predictions.csv", index=False)
        (output / "calendar_features_validation_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        print("\nEvidence saved to:", output)

    print("\n=== TAWOS-54: LOPO CALENDAR-FEATURE COMPARISON (DAYS) ===")
    print(summary.round(3).to_string(index=False))
    print(f"\nImproved MAE in {improved_mae}/{expected_projects} projects;")
    print(f"improved RMSE in {improved_rmse}/{expected_projects} projects.")
    print("Original baseline verification:", original_check)
    print("\nLargest project-level MAE errors under expanded features:")
    print(per_project.nlargest(5, "Expanded_MAE_Days")[
        ["Test_Project_ID", "Test_Issues", "Original_MAE_Days", "Expanded_MAE_Days", "MAE_Improvement_Days"]
    ].round(3).to_string(index=False))
    return summary, per_project, report


if __name__ == "__main__":
    run_experiment()
