"""Scoring the models against the known truth.

Three jobs:

1. **Bootstrap intervals for Fine-Gray.** The model-based standard errors from
   the weighted Cox fit are not valid, and the reason is in `bootstrap_fine_gray`.
2. **Replication**, because a single fit cannot show that an estimator is
   unbiased — only that one draw landed somewhere.
3. **Scoring the cumulative incidence estimators** against the integrated truth.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from . import models
from .simulate import CAUSE_CANCER, COVARIATES, GeneratorConfig, generate


def bootstrap_fine_gray(
    frame: pd.DataFrame, n_boot: int = 120, seed: int = 0, n_cuts: int = 40
) -> pd.DataFrame:
    """Percentile-bootstrap intervals for the subdistribution hazard ratios.

    **Why the model-based standard errors are not usable.** The Fine-Gray fit
    here is a Cox model on an expanded dataset in which one competing-cause
    failure contributes many weighted intervals. The partial likelihood then
    treats those intervals as independent observations, so the information
    matrix counts far more data than exists and the standard errors come out too
    small. The usual correction is a robust sandwich estimator, and
    `lifelines.CoxTimeVaryingFitter` raises `NotImplementedError` for
    `robust=True` in 0.30.3 — so there is no model-based route to a valid
    interval through this code path.

    Resampling **patients** (not expanded rows) and refitting rebuilds the
    expansion inside each replicate, which keeps the dependence between a
    patient's intervals intact. That is the property the model-based variance
    loses.

    **Measured outcome, which went against the expectation.** On this generator
    the two agree within about 10% (``se_ratio`` 0.95 to 1.08 across the three
    covariates), so the anticipated understatement does not appear at this
    sample size and censoring pattern, and no conclusion in the repository
    turns on which is used. The bootstrap is kept because its validity does not
    depend on that agreement continuing to hold — under heavier censoring the
    expansion is larger and the model-based variance has more room to go
    wrong — but the ``se_ratio`` column is reported precisely so a reader can
    see that it did not matter here.
    """
    rng = np.random.default_rng(seed)
    patients = frame.reset_index(drop=True)
    n = len(patients)

    draws: list[dict[str, float]] = []
    failures = 0
    for _ in range(n_boot):
        sample = patients.iloc[rng.integers(0, n, n)].reset_index(drop=True)
        try:
            fit = models.fit_fine_gray(sample, CAUSE_CANCER, n_cuts=n_cuts)
        except Exception:  # noqa: BLE001 - a degenerate resample is skipped and counted
            failures += 1
            continue
        draws.append({name: float(fit.coefficients.loc[name, "coef"]) for name in COVARIATES})

    if not draws:
        raise RuntimeError("every bootstrap replicate failed")

    table = pd.DataFrame(draws)
    point = models.fit_fine_gray(frame, CAUSE_CANCER, n_cuts=n_cuts)

    rows = []
    for name in COVARIATES:
        values = table[name].to_numpy()
        estimate = float(point.coefficients.loc[name, "coef"])
        naive_se = float(point.coefficients.loc[name, "se(coef)"])
        lo, hi = np.percentile(values, [2.5, 97.5])
        rows.append(
            {
                "covariate": name,
                "subdist_log_hr": estimate,
                "subdist_hr": float(np.exp(estimate)),
                "bootstrap_se": float(values.std(ddof=1)),
                "model_based_se": naive_se,
                "se_ratio": float(values.std(ddof=1) / naive_se) if naive_se else np.nan,
                "ci_low_log_hr": float(lo),
                "ci_high_log_hr": float(hi),
                "hr_ci_low": float(np.exp(lo)),
                "hr_ci_high": float(np.exp(hi)),
                "excludes_null": bool(lo > 0 or hi < 0),
            }
        )
    out = pd.DataFrame(rows)
    out.attrs["n_boot_successful"] = len(draws)
    out.attrs["n_boot_failed"] = failures
    return out


def replicate_cause_specific_recovery(
    n_reps: int = 40,
    config: GeneratorConfig | None = None,
    base_seed: int = 70_000,
) -> pd.DataFrame:
    """Does the cause-specific Cox model recover the generating coefficients?

    This is the validation that licenses everything else. If the cause-specific
    model did not recover the betas the generator used, the divergence from
    Fine-Gray could be an implementation error rather than a property of the
    two estimands.
    """
    config = config or GeneratorConfig()
    records: dict[tuple[str, str], list[float]] = {}

    for rep in range(n_reps):
        data = generate(replace(config, seed=base_seed + rep))
        cancer = models.fit_cause_specific_cox(data.frame, cause=1)
        other = models.fit_cause_specific_cox(data.frame, cause=2)
        for name in COVARIATES:
            records.setdefault(("cancer", name), []).append(
                float(cancer.coefficients.loc[name, "coef"])
            )
            records.setdefault(("other", name), []).append(
                float(other.coefficients.loc[name, "coef"])
            )

    rows = []
    for (cause, name), values in records.items():
        arr = np.asarray(values)
        truth = config.beta_cancer[name] if cause == "cancer" else config.beta_other[name]
        mc_se = float(arr.std(ddof=1) / np.sqrt(len(arr)))
        bias = float(arr.mean() - truth)
        rows.append(
            {
                "cause": cause,
                "covariate": name,
                "true_log_hr": truth,
                "mean_log_hr": float(arr.mean()),
                "bias": bias,
                "mc_se": mc_se,
                "bias_in_mc_se": float(bias / mc_se) if mc_se else np.nan,
                "sd_across_reps": float(arr.std(ddof=1)),
                "n_reps": len(arr),
            }
        )
    return pd.DataFrame(rows).sort_values(["cause", "covariate"]).reset_index(drop=True)


def replicate_cif_accuracy(
    n_reps: int = 40,
    config: GeneratorConfig | None = None,
    base_seed: int = 80_000,
    grid: np.ndarray | None = None,
) -> pd.DataFrame:
    """Aalen-Johansen and naive KM against the true CIF, over replicates."""
    config = config or GeneratorConfig()
    grid = grid if grid is not None else np.array([2.0, 5.0, 10.0])

    aj_errors: dict[float, list[float]] = {t: [] for t in grid}
    km_errors: dict[float, list[float]] = {t: [] for t in grid}
    truths: dict[float, list[float]] = {t: [] for t in grid}

    for rep in range(n_reps):
        data = generate(replace(config, seed=base_seed + rep))
        table = models.cif_comparison(data, grid)
        for _, row in table.iterrows():
            t = row["time_years"]
            aj_errors[t].append(row["aj_error"])
            km_errors[t].append(row["km_error"])
            truths[t].append(row["true_cif"])

    rows = []
    for t in grid:
        aj = np.asarray(aj_errors[t])
        km = np.asarray(km_errors[t])
        truth = float(np.mean(truths[t]))
        rows.append(
            {
                "time_years": t,
                "true_cif": truth,
                "aj_mean_error": float(aj.mean()),
                "aj_rmse": float(np.sqrt((aj**2).mean())),
                "km_mean_error": float(km.mean()),
                "km_rmse": float(np.sqrt((km**2).mean())),
                "km_mean_relative_overestimate_pct": float(100.0 * km.mean() / truth),
                "km_bias_in_aj_rmse_units": float(km.mean() / np.sqrt((aj**2).mean())),
                "n_reps": n_reps,
            }
        )
    return pd.DataFrame(rows)


def km_bias_vs_competing_risk_burden(
    rates: tuple[float, ...] = (0.010, 0.020, 0.030, 0.045, 0.065),
    config: GeneratorConfig | None = None,
    horizon: float = 10.0,
) -> pd.DataFrame:
    """How the naive KM error grows with the competing hazard.

    The bias is not a fixed penalty. It scales with how much competing risk
    there is, which is why the same analysis can be nearly harmless in a young
    trial population and badly wrong in an elderly cohort.
    """
    config = config or GeneratorConfig()
    rows = []
    for rate in rates:
        data = generate(replace(config, scale_other=rate, seed=config.seed))
        table = models.cif_comparison(data, np.array([horizon]))
        row = table.iloc[0]
        observed = data.frame["cause"].value_counts()
        rows.append(
            {
                "scale_other": rate,
                "pct_failures_from_competing_cause": round(
                    100.0 * observed.get(2, 0) / max(observed.get(1, 0) + observed.get(2, 0), 1), 1
                ),
                "true_cif": row["true_cif"],
                "aalen_johansen": row["aalen_johansen"],
                "naive_km": row["naive_km"],
                "km_absolute_error": row["km_error"],
                "km_relative_overestimate_pct": row["km_relative_overestimate_pct"],
            }
        )
    return pd.DataFrame(rows)
