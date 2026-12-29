"""The four analyses, and what each one actually estimates.

| Model | Estimates | Answers |
|---|---|---|
| Cause-specific Cox | cause-specific hazard ratio | "among those still alive, does this raise the rate of dying of cancer?" |
| Fine-Gray | subdistribution hazard ratio | "does this raise the probability of eventually dying of cancer?" |
| Aalen-Johansen | cumulative incidence | "what fraction will have died of cancer by year t?" |
| Naive Kaplan-Meier | 1 - KM, censoring competing events | nothing: it is biased upward by construction |

The first two are the comparison the repository exists for. They are not two
estimators of one quantity, and treating them as such is the error this code is
built to make measurable.

**Fine-Gray is implemented here, not imported.** lifelines has no Fine-Gray
model. The implementation is the standard one: a Cox model on the
*subdistribution* risk set, in which a patient who fails from a competing cause
**stays in the risk set** rather than leaving it, with a weight that decays as
the censoring distribution says they would have been lost to follow-up anyway.
That is the whole trick, and `fit_fine_gray` carries the detail.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from lifelines import AalenJohansenFitter, CoxPHFitter, KaplanMeierFitter

from .simulate import CAUSE_CANCER, CAUSE_CENSORED, CAUSE_OTHER, COVARIATES


@dataclass
class HazardRatios:
    model: str
    estimand: str
    coefficients: pd.DataFrame

    def hr(self, covariate: str) -> float:
        return float(np.exp(self.coefficients.loc[covariate, "coef"]))


# ---------------------------------------------------------------------------
# Cause-specific Cox
# ---------------------------------------------------------------------------


def fit_cause_specific_cox(frame: pd.DataFrame, cause: int = CAUSE_CANCER) -> HazardRatios:
    """Cox model for one cause, censoring the other.

    Censoring the competing event here is **correct**, not a shortcut: the
    cause-specific hazard is defined as the instantaneous rate of failing from
    cause k among those still event-free, and someone who died of another cause
    is legitimately no longer at risk. The same censoring applied to a
    *cumulative incidence* estimate is what produces the Kaplan-Meier bias
    below. Identical operation, one valid and one not, depending on the
    estimand.
    """
    data = frame[COVARIATES].copy()
    data["time"] = frame["time"]
    data["event"] = (frame["cause"] == cause).astype(int)

    model = CoxPHFitter()
    model.fit(data, duration_col="time", event_col="event")
    label = "cancer" if cause == CAUSE_CANCER else "other-cause"
    return HazardRatios(
        model=f"Cause-specific Cox ({label})",
        estimand="cause-specific hazard ratio",
        coefficients=model.summary[["coef", "se(coef)", "coef lower 95%", "coef upper 95%", "p"]],
    )


# ---------------------------------------------------------------------------
# Fine-Gray
# ---------------------------------------------------------------------------


def _censoring_survival(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Kaplan-Meier estimate of the censoring distribution G(t).

    Fine-Gray weights are G(t)/G(min(t, T_i)), so the censoring distribution has
    to be estimated. Here the event indicator is inverted: censoring is the
    event and any failure is the censoring. Getting this backwards silently
    produces weights that are wrong in a way that still runs.
    """
    km = KaplanMeierFitter()
    km.fit(frame["time"], event_observed=(frame["cause"] == CAUSE_CENSORED).astype(int))
    timeline = km.survival_function_.index.to_numpy()
    values = km.survival_function_["KM_estimate"].to_numpy()
    return timeline, values


def _evaluate_step(timeline: np.ndarray, values: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Right-continuous step function evaluated at arbitrary times."""
    index = np.searchsorted(timeline, t, side="right") - 1
    index = np.clip(index, 0, len(values) - 1)
    return values[index]


def fit_fine_gray(
    frame: pd.DataFrame, cause: int = CAUSE_CANCER, n_cuts: int = 60
) -> HazardRatios:
    """Fine-Gray subdistribution hazard model, via IPCW risk-set expansion.

    The subdistribution risk set keeps patients who failed from a competing
    cause. Someone who dies of other causes at year 2 remains "at risk" of the
    cancer-death event afterwards — not because that is biologically sensible,
    but because the subdistribution hazard is defined to make its integral the
    cumulative incidence, and that requires those people to stay in the
    denominator.

    Their contribution is down-weighted by G(t)/G(T_i), the probability they
    would still have been under observation. Under administrative censoring with
    no covariate dependence this weight is the right one.

    **Implementation note.** The exact Fine-Gray partial likelihood needs
    time-varying weights. This expands each competing-cause failure into
    intervals on a grid of ``n_cuts`` cut points and fits a weighted Cox model
    on the expanded data, which converges to the exact estimator as the grid
    refines. At 60 cuts the coefficients are stable to about three decimals
    against 120 — checked in
    ``tests/test_models.py::test_fine_gray_is_stable_in_the_grid_resolution``.
    """
    timeline, g_values = _censoring_survival(frame)

    time = frame["time"].to_numpy()
    observed_cause = frame["cause"].to_numpy()
    covariates = frame[COVARIATES].to_numpy(dtype=float)

    is_target = observed_cause == cause
    is_competing = (observed_cause != cause) & (observed_cause != CAUSE_CENSORED)

    rows_start, rows_stop, rows_event, rows_weight, rows_x = [], [], [], [], []

    # Patients who have the event of interest, or who are censored, enter the
    # ordinary way with weight 1.
    for i in np.flatnonzero(~is_competing):
        rows_start.append(0.0)
        rows_stop.append(time[i])
        rows_event.append(1 if is_target[i] else 0)
        rows_weight.append(1.0)
        rows_x.append(covariates[i])

    # Competing-cause failures: in the risk set from 0 to the end of follow-up,
    # weight 1 up to their failure time and G(t)/G(T_i) afterwards.
    horizon = float(time.max())
    event_times = np.unique(time[observed_cause == cause])
    if len(event_times) > n_cuts:
        cuts = np.quantile(event_times, np.linspace(0, 1, n_cuts + 1)[1:-1])
    else:
        cuts = event_times
    cuts = np.unique(np.concatenate([cuts, [horizon]]))

    g_at_failure = _evaluate_step(timeline, g_values, time)

    for i in np.flatnonzero(is_competing):
        failure_time = time[i]
        g_i = max(g_at_failure[i], 1e-8)

        rows_start.append(0.0)
        rows_stop.append(failure_time)
        rows_event.append(0)
        rows_weight.append(1.0)
        rows_x.append(covariates[i])

        later = cuts[cuts > failure_time]
        if len(later) == 0:
            continue
        boundaries = np.concatenate([[failure_time], later])
        for left, right in zip(boundaries[:-1], boundaries[1:]):
            if right <= left:
                continue
            midpoint = 0.5 * (left + right)
            weight = _evaluate_step(timeline, g_values, np.array([midpoint]))[0] / g_i
            if weight <= 1e-8:
                continue
            rows_start.append(left)
            rows_stop.append(right)
            rows_event.append(0)
            rows_weight.append(float(weight))
            rows_x.append(covariates[i])

    expanded = pd.DataFrame(np.vstack(rows_x), columns=COVARIATES)
    expanded["start"] = rows_start
    expanded["stop"] = rows_stop
    expanded["event"] = rows_event
    expanded["weight"] = rows_weight
    # Degenerate intervals break the risk-set construction.
    expanded = expanded[expanded["stop"] > expanded["start"]].reset_index(drop=True)

    from lifelines import CoxTimeVaryingFitter

    model = CoxTimeVaryingFitter()
    # Each expanded interval gets its own id, so the fitter treats them as
    # separate rows in one risk set rather than as repeated measures. That is
    # what the subdistribution risk set requires.
    expanded["id"] = np.arange(len(expanded))
    model.fit(
        expanded[["id", "start", "stop", "event", "weight", *COVARIATES]],
        id_col="id",
        start_col="start",
        stop_col="stop",
        event_col="event",
        weights_col="weight",
        # robust=True would be the right correction for the weighting, and
        # lifelines 0.30.3 raises NotImplementedError for it on this fitter.
        # The returned se(coef) is therefore NOT a valid standard error — it is
        # too small, because the partial likelihood counts each expanded
        # interval as an independent observation. Use
        # validation.bootstrap_fine_gray for intervals.
        robust=False,
    )
    return HazardRatios(
        model="Fine-Gray",
        estimand="subdistribution hazard ratio",
        coefficients=model.summary[["coef", "se(coef)", "coef lower 95%", "coef upper 95%", "p"]],
    )


# ---------------------------------------------------------------------------
# Cumulative incidence
# ---------------------------------------------------------------------------


def aalen_johansen_cif(
    frame: pd.DataFrame, cause: int = CAUSE_CANCER, grid: np.ndarray | None = None
) -> pd.DataFrame:
    """Non-parametric cumulative incidence, accounting for competing risks."""
    fitter = AalenJohansenFitter(calculate_variance=False, seed=0)
    fitter.fit(frame["time"], frame["cause"], event_of_interest=cause)
    curve = fitter.cumulative_density_
    timeline = curve.index.to_numpy()
    values = curve.iloc[:, 0].to_numpy()
    if grid is None:
        return pd.DataFrame({"time": timeline, "cif": values})
    return pd.DataFrame({"time": grid, "cif": _evaluate_step(timeline, values, grid)})


def naive_km_cif(
    frame: pd.DataFrame, cause: int = CAUSE_CANCER, grid: np.ndarray | None = None
) -> pd.DataFrame:
    """1 - Kaplan-Meier, censoring competing events. Biased upward, always.

    This is the analysis a competing-risks paper exists to argue against, and it
    is implemented here so the size of its error can be measured rather than
    asserted. Censoring a competing death treats that patient as though they
    remained at risk of dying from cancer and would have gone on to do so at the
    rate observed among survivors. They did not; they were dead.
    """
    km = KaplanMeierFitter()
    km.fit(frame["time"], event_observed=(frame["cause"] == cause).astype(int))
    timeline = km.survival_function_.index.to_numpy()
    values = 1.0 - km.survival_function_["KM_estimate"].to_numpy()
    if grid is None:
        return pd.DataFrame({"time": timeline, "cif": values})
    return pd.DataFrame({"time": grid, "cif": _evaluate_step(timeline, values, grid)})


def cif_comparison(data, grid: np.ndarray | None = None) -> pd.DataFrame:
    """Aalen-Johansen and naive KM against the true CIF, on one grid."""
    if grid is None:
        grid = np.array([1.0, 2.0, 3.0, 5.0, 7.0, 10.0])
    grid = grid[grid <= data.frame["time"].max()]

    truth = np.array([data.true_cif_at(t, CAUSE_CANCER) for t in grid])
    aj = aalen_johansen_cif(data.frame, CAUSE_CANCER, grid)["cif"].to_numpy()
    km = naive_km_cif(data.frame, CAUSE_CANCER, grid)["cif"].to_numpy()

    return pd.DataFrame(
        {
            "time_years": grid,
            "true_cif": truth,
            "aalen_johansen": aj,
            "naive_km": km,
            "aj_error": aj - truth,
            "km_error": km - truth,
            "km_relative_overestimate_pct": np.where(
                truth > 0, 100.0 * (km - truth) / truth, np.nan
            ),
        }
    )


def hazard_ratio_comparison(frame: pd.DataFrame, config) -> pd.DataFrame:
    """Cause-specific and subdistribution HRs side by side, against the truth.

    Only the cause-specific column has a known truth. The subdistribution
    hazard ratio is a different parameter with no closed form here, so its
    'truth' column is deliberately blank — filling it with the cause-specific
    value would be the exact confusion this study is about.
    """
    cs_cancer = fit_cause_specific_cox(frame, CAUSE_CANCER)
    cs_other = fit_cause_specific_cox(frame, CAUSE_OTHER)
    fg = fit_fine_gray(frame, CAUSE_CANCER)

    rows = []
    for covariate in COVARIATES:
        rows.append(
            {
                "covariate": covariate,
                "true_cs_log_hr_cancer": config.beta_cancer[covariate],
                "cs_log_hr_cancer": float(cs_cancer.coefficients.loc[covariate, "coef"]),
                "cs_hr_cancer": cs_cancer.hr(covariate),
                "true_cs_log_hr_other": config.beta_other[covariate],
                "cs_log_hr_other": float(cs_other.coefficients.loc[covariate, "coef"]),
                "cs_hr_other": cs_other.hr(covariate),
                "subdist_log_hr": float(fg.coefficients.loc[covariate, "coef"]),
                "subdist_hr": fg.hr(covariate),
            }
        )
    table = pd.DataFrame(rows)
    table["cs_minus_subdist_log_hr"] = table["cs_log_hr_cancer"] - table["subdist_log_hr"]
    return table
