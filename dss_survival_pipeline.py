"""Disease-specific survival analysis pipeline.

Produces descriptive statistics, correlation and Kaplan-Meier plots, a
regularized Cox model, and an apparent C-index with a bootstrap confidence
interval.
"""

import argparse
import warnings
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tableone as to
from lifelines import KaplanMeierFitter
from lifelines.plotting import add_at_risk_counts
from lifelines.statistics import logrank_test
from sklearn.exceptions import FitFailedWarning
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.metrics import concordance_index_censored
from sksurv.preprocessing import OneHotEncoder

warnings.simplefilter("ignore", UserWarning)
warnings.simplefilter("ignore", FitFailedWarning)

EVENT_COL = "CGDisease_specific_survival_following_last_follow_up"
TIME_COL = "EFDSSTime"

CATEGORICAL_PREDICTORS = [
    "PtGender",
    "Sexcd",
    "RaceABC",
    "AlcGenCode",
    "TobGenCode",
    "TobCode",
    "WUHNCI",
    "Wuhnci_Code",
    "cT",
    "cN",
    "SiteCode",
    "NeckDissection",
    "DOI05mmorless1gt5102gt10",
    "PVICode",
    "PNICode",
    "BonInv",
    "MarginCodeDKZ",
    "GradeCode",
    "X8theditionpTwithClinicalMaxDim",
    "X8thedpNGenCode",
    "X8theditionStagecdwithClinicalMaxDim",
    "ENE_cd",
    "Age60",
]

CONTINUOUS_PREDICTORS = [
    "Age",
    "Thicknessmm",
    "CombinedMaxDim",
    "AbsNeutCVM",
    "AbsMonoCVM",
    "AbsLymphCVM",
    "NLRCVM",
    "SIRI",
    "Platelets",
    "HGB",
    "AbsEos",
    "AbsBaso",
    "Albumin",
    "pmh_bmi",
    "pmh_wt_kg",
    "pmh_ht_cm",
    "WBC_K_per_mcL",
    "RBC_M_per_mcL",
    "HCT_percent",
    "MCV_fL",
    "MCH_pg",
    "MCHC_g_per_dL",
    "RDW_percent",
]

ALL_PREDICTORS = CATEGORICAL_PREDICTORS + CONTINUOUS_PREDICTORS
KM_MIN_GROUPS = 2
KM_MAX_GROUPS = 8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Input .xlsx or .csv data file")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Output directory (default: outputs)",
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=500,
        help="C-index bootstrap resamples (default: 500)",
    )
    return parser.parse_args()


def load_data(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Data file does not exist: {path}")
    if path.suffix.lower() == ".xlsx":
        return pd.read_excel(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise ValueError("Input data must be an .xlsx or .csv file")


def coerce_event(series: pd.Series) -> pd.Series:
    """Convert common binary event encodings without treating '0' as true."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)

    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().all() and set(numeric.unique()).issubset({0, 1}):
        return numeric.astype(bool)

    normalized = series.astype("string").str.strip().str.lower()
    mapping = {
        "0": False,
        "false": False,
        "no": False,
        "n": False,
        "1": True,
        "true": True,
        "yes": True,
        "y": True,
    }
    converted = normalized.map(mapping)
    if converted.isna().any():
        invalid = sorted(series[converted.isna()].astype(str).unique())
        raise ValueError(
            f"{EVENT_COL} must contain binary values; invalid values: {invalid}"
        )
    return converted.astype(bool)


def plot_km_by_group(
    df: pd.DataFrame,
    group_col: str,
    time_col: str,
    event_col: str,
    outdir: Path,
) -> pd.DataFrame | None:
    """Plot grouped KM curves and calculate Bonferroni-adjusted log-rank tests."""
    groups = sorted(df[group_col].dropna().unique(), key=str)
    if not (KM_MIN_GROUPS <= len(groups) <= KM_MAX_GROUPS):
        return None

    fig, ax = plt.subplots(figsize=(9, 6))
    kmf_list = []
    for group in groups:
        mask = df[group_col] == group
        n_group = int(mask.sum())
        kmf = KaplanMeierFitter()
        kmf.fit(
            df.loc[mask, time_col],
            event_observed=df.loc[mask, event_col],
            label=f"{group} (n={n_group})",
        )
        kmf.plot_survival_function(ax=ax)
        kmf_list.append(kmf)

    ax.set_title(f"Disease-specific survival by {group_col}")
    ax.set_xlabel("Time")
    ax.set_ylabel("DSS probability")
    try:
        add_at_risk_counts(*kmf_list, ax=ax)
    except Exception as exc:
        warnings.warn(f"Could not add at-risk counts for {group_col}: {exc}")
    plt.tight_layout()
    plt.savefig(outdir / f"km_{group_col}.png", dpi=200)
    plt.close()

    results = []
    for group_1, group_2 in combinations(groups, 2):
        mask_1 = df[group_col] == group_1
        mask_2 = df[group_col] == group_2
        result = logrank_test(
            df.loc[mask_1, time_col],
            df.loc[mask_2, time_col],
            event_observed_A=df.loc[mask_1, event_col],
            event_observed_B=df.loc[mask_2, event_col],
        )
        results.append(
            {"comparison": f"{group_1} vs {group_2}", "p_value": result.p_value}
        )

    result_df = pd.DataFrame(results)
    if not result_df.empty:
        result_df["p_bonferroni"] = (
            result_df["p_value"] * len(result_df)
        ).clip(upper=1.0)
    return result_df


def run_pipeline(
    data_path: Path, output_dir: Path, n_bootstrap: int = 500
) -> None:
    if n_bootstrap < 1:
        raise ValueError("--bootstrap must be at least 1")

    km_dir = output_dir / "km_curves"
    output_dir.mkdir(parents=True, exist_ok=True)
    km_dir.mkdir(parents=True, exist_ok=True)

    df = load_data(data_path)
    print(f"Loaded {df.shape[0]} rows, {df.shape[1]} columns from {data_path}")

    required = ALL_PREDICTORS + [EVENT_COL, TIME_COL]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(
            f"These configured columns are absent from the data: {missing}\n"
            f"Available columns:\n{list(df.columns)}"
        )

    df_model = df[required].copy()
    for column in CONTINUOUS_PREDICTORS + [TIME_COL]:
        df_model[column] = pd.to_numeric(df_model[column], errors="coerce")

    n_before = len(df_model)
    df_model = df_model.dropna(subset=[EVENT_COL, TIME_COL])
    df_model[EVENT_COL] = coerce_event(df_model[EVENT_COL])
    if (df_model[TIME_COL] < 0).any():
        raise ValueError(f"{TIME_COL} contains negative survival times")
    if len(df_model) < 5:
        raise ValueError("At least five complete outcome rows are required")
    if df_model[EVENT_COL].sum() == 0:
        raise ValueError("The analysis cohort contains no observed events")

    print(f"Dropped {n_before - len(df_model)} rows missing event/time.")
    print(
        f"Analysis cohort: n={len(df_model)}, "
        f"events={df_model[EVENT_COL].sum()} "
        f"({df_model[EVENT_COL].mean() * 100:.1f}%)"
    )

    print("\n--- Building Table 1 ---")
    table = to.TableOne(
        df_model,
        columns=ALL_PREDICTORS + [EVENT_COL],
        categorical=CATEGORICAL_PREDICTORS + [EVENT_COL],
        pval=False,
    )
    table.to_excel(output_dir / "table1_descriptive.xlsx")

    print("\n--- Correlation heatmap ---")
    correlation = df_model[CONTINUOUS_PREDICTORS].corr()
    mask = np.triu(np.ones_like(correlation, dtype=bool), k=1)
    plt.figure(
        figsize=(
            max(10, len(CONTINUOUS_PREDICTORS) * 0.5),
            max(8, len(CONTINUOUS_PREDICTORS) * 0.4),
        )
    )
    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        mask=mask,
        linewidth=0.5,
    )
    plt.title("Correlation of continuous predictors")
    plt.tight_layout()
    plt.savefig(output_dir / "correlation_heatmap.png", dpi=200)
    plt.close()

    print("\n--- Kaplan-Meier curves ---")
    logrank_summary = []
    for column in CATEGORICAL_PREDICTORS:
        result = plot_km_by_group(
            df_model, column, TIME_COL, EVENT_COL, km_dir
        )
        if result is not None and not result.empty:
            result.insert(0, "variable", column)
            logrank_summary.append(result)
            print(
                f"  {column}: {len(result)} comparison(s) -> km_{column}.png"
            )
    if logrank_summary:
        pd.concat(logrank_summary, ignore_index=True).to_csv(
            output_dir / "km_pairwise_logrank.csv", index=False
        )

    print("\n--- Fitting penalized Cox model (Coxnet) ---")
    features = df_model[ALL_PREDICTORS].copy()
    for column in CATEGORICAL_PREDICTORS:
        features[column] = features[column].astype("category")

    encoded = OneHotEncoder().fit_transform(features)
    encoded = encoded.apply(pd.to_numeric, errors="coerce")
    encoded = encoded.fillna(encoded.mean(numeric_only=True))
    unusable = encoded.columns[encoded.isna().any()].tolist()
    if unusable:
        raise ValueError(
            "These predictors cannot be imputed because they contain no usable "
            f"values: {unusable}"
        )

    outcome = np.array(
        list(zip(df_model[EVENT_COL], df_model[TIME_COL])),
        dtype=[("event", "?"), ("time", "<f8")],
    )

    initial_model = make_pipeline(
        StandardScaler(),
        CoxnetSurvivalAnalysis(
            l1_ratio=0.9, alpha_min_ratio=0.01, max_iter=1000
        ),
    )
    initial_model.fit(encoded, outcome)
    estimated_alphas = initial_model.named_steps[
        "coxnetsurvivalanalysis"
    ].alphas_

    folds = min(5, len(outcome))
    grid_search = GridSearchCV(
        make_pipeline(
            StandardScaler(),
            CoxnetSurvivalAnalysis(l1_ratio=0.9, max_iter=1000),
        ),
        param_grid={
            "coxnetsurvivalanalysis__alphas": [
                [alpha] for alpha in estimated_alphas
            ]
        },
        cv=KFold(n_splits=folds, shuffle=True, random_state=0),
        error_score=0.5,
        n_jobs=1,
    ).fit(encoded, outcome)

    best_model = grid_search.best_estimator_.named_steps[
        "coxnetsurvivalanalysis"
    ]
    coefficients = pd.DataFrame(
        best_model.coef_, index=encoded.columns, columns=["coefficient"]
    )
    nonzero = coefficients.query("coefficient != 0")
    print(
        f"Selected {len(nonzero)} non-zero predictor(s) "
        f"out of {encoded.shape[1]}"
    )

    if not nonzero.empty:
        coefficient_order = (
            nonzero.abs().sort_values("coefficient").index
        )
        _, ax = plt.subplots(figsize=(7, max(4, len(nonzero) * 0.3)))
        nonzero.loc[coefficient_order].plot.barh(ax=ax, legend=False)
        ax.set_xlabel("Coefficient (log hazard ratio)")
        ax.grid(True)
        plt.tight_layout()
        plt.savefig(output_dir / "coxnet_coefficients.png", dpi=200)
        plt.close()
    nonzero.to_csv(output_dir / "coxnet_nonzero_coefficients.csv")

    print("\n--- Model performance ---")
    final_model = make_pipeline(
        StandardScaler(),
        CoxnetSurvivalAnalysis(
            l1_ratio=0.9, fit_baseline_model=True, max_iter=1000
        ),
    )
    final_model.set_params(**grid_search.best_params_)
    final_model.fit(encoded, outcome)

    risk_scores = final_model.predict(encoded)
    c_index = concordance_index_censored(
        outcome["event"], outcome["time"], risk_scores
    )[0]

    rng = np.random.RandomState(0)
    n_rows = len(outcome)
    bootstrap_c = np.full(n_bootstrap, np.nan)
    for index in range(n_bootstrap):
        sample = rng.choice(n_rows, size=n_rows, replace=True)
        try:
            bootstrap_c[index] = concordance_index_censored(
                outcome["event"][sample],
                outcome["time"][sample],
                risk_scores[sample],
            )[0]
        except ValueError:
            pass

    if np.isnan(bootstrap_c).all():
        raise ValueError("No bootstrap sample contained comparable outcome pairs")
    ci_low, ci_high = np.nanpercentile(bootstrap_c, [2.5, 97.5])
    summary = [
        f"Apparent (in-sample) C-index: {c_index:.3f}",
        f"Bootstrap 95% CI ({n_bootstrap} resamples): "
        f"({ci_low:.3f}, {ci_high:.3f})",
        f"n = {n_rows}, events = {int(outcome['event'].sum())}",
    ]
    print("\n".join(summary))
    (output_dir / "model_performance.txt").write_text(
        "\n".join(summary) + "\n", encoding="utf-8"
    )
    print(f"\nAll done. Outputs in: {output_dir.resolve()}")


def main() -> None:
    args = parse_args()
    run_pipeline(args.data, args.output_dir, args.bootstrap)


if __name__ == "__main__":
    main()
