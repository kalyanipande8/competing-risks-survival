"""Invariants for the competing-risks comparison."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crsurv import models, validation  # noqa: E402
from crsurv.simulate import (  # noqa: E402
    CAUSE_CANCER,
    CAUSE_CENSORED,
    CAUSE_OTHER,
    COVARIATES,
    GeneratorConfig,
    generate,
    true_cif_curves,
)


@pytest.fixture(scope="module")
def data():
    return generate(GeneratorConfig(n_patients=3000, seed=991))


# --- the generator and its truth ---------------------------------------------


def test_both_causes_occur_in_meaningful_numbers(data):
    """Without real competing risk there is nothing to study."""
    counts = data.frame["cause"].value_counts()
    assert counts.get(CAUSE_CANCER, 0) > 300
    assert counts.get(CAUSE_OTHER, 0) > 300
    assert counts.get(CAUSE_CENSORED, 0) > 100


def test_cifs_sum_to_one_minus_overall_survival(data):
    """The defining identity of competing risks. If it fails, the numerical
    integration is wrong and every 'true' value in the repo is wrong."""
    curves = data.true_cif
    total = curves["cif_cause1"] + curves["cif_cause2"] + curves["survival_overall"]
    np.testing.assert_allclose(total.to_numpy(), 1.0, atol=2e-3)


def test_true_cif_is_monotone_and_bounded(data):
    for column in ("cif_cause1", "cif_cause2"):
        values = data.true_cif[column].to_numpy()
        assert np.all(np.diff(values) >= -1e-12), f"{column} must be non-decreasing"
        assert values[0] == pytest.approx(0.0, abs=1e-9)
        assert values[-1] <= 1.0


def test_cif_integration_is_grid_independent():
    """A result that moves when the grid refines is a numerical artefact."""
    config = GeneratorConfig()
    coarse = true_cif_curves(config, n_grid=801)
    fine = true_cif_curves(config, n_grid=8001)
    assert coarse["cif_cause1"].iloc[-1] == pytest.approx(
        fine["cif_cause1"].iloc[-1], abs=1e-4
    )


def test_a_heavier_competing_hazard_lowers_the_true_cif_of_the_other_cause():
    """The substantive fact the naive estimator cannot represent."""
    light = generate(GeneratorConfig(n_patients=1500, seed=3, scale_other=0.010))
    heavy = generate(GeneratorConfig(n_patients=1500, seed=3, scale_other=0.065))
    assert heavy.true_cif_at(10.0, CAUSE_CANCER) < light.true_cif_at(10.0, CAUSE_CANCER)


def test_comorbidity_has_exactly_zero_cause_specific_effect_on_cancer():
    """The design choice the headline finding depends on."""
    config = GeneratorConfig()
    assert config.beta_cancer["comorbidity"] == 0.0
    assert config.beta_other["high_grade"] == 0.0


# --- the models do not cheat -------------------------------------------------


def test_models_never_touch_the_latent_failure_times(data):
    """Latent times are not identifiable and have no individual meaning. They
    exist in the frame only so this test can prove nothing uses them."""
    blinded = data.frame.drop(columns=["latent_time_cancer", "latent_time_other"])
    cox = models.fit_cause_specific_cox(blinded, CAUSE_CANCER)
    assert set(COVARIATES) <= set(cox.coefficients.index)
    assert not models.aalen_johansen_cif(blinded, CAUSE_CANCER).empty
    assert not models.fit_fine_gray(blinded, CAUSE_CANCER, n_cuts=20).coefficients.empty


# --- cumulative incidence ----------------------------------------------------


def test_aalen_johansen_recovers_the_true_cif(data):
    table = models.cif_comparison(data)
    assert table["aj_error"].abs().max() < 0.02


def test_naive_km_overestimates_at_every_horizon_beyond_the_first(data):
    """Upward bias is structural, not a matter of sample size."""
    table = models.cif_comparison(data)
    later = table[table["time_years"] >= 2.0]
    assert (later["km_error"] > 0).all()
    assert (later["km_error"] >= later["aj_error"].abs()).all()


def test_naive_km_bias_grows_with_follow_up(data):
    table = models.cif_comparison(data).sort_values("time_years")
    errors = table["km_error"].to_numpy()
    assert errors[-1] > errors[0]
    assert errors[-1] > 0.1, "at ten years the bias should be large, not subtle"


def test_naive_km_bias_grows_with_competing_risk_burden():
    """The bias is not a fixed penalty; it scales with the competing hazard."""
    table = validation.km_bias_vs_competing_risk_burden(
        config=GeneratorConfig(n_patients=1500, seed=17)
    )
    assert table["km_relative_overestimate_pct"].is_monotonic_increasing
    assert table["km_relative_overestimate_pct"].iloc[-1] > 2 * (
        table["km_relative_overestimate_pct"].iloc[0]
    )


def test_naive_km_barely_responds_to_the_competing_hazard():
    """The sharpest way to see what is wrong with it.

    As the competing hazard rises, the true probability of dying of cancer
    falls substantially. The naive estimate hardly moves, because censoring the
    competing deaths is precisely a refusal to count them.
    """
    table = validation.km_bias_vs_competing_risk_burden(
        config=GeneratorConfig(n_patients=1500, seed=17)
    )
    true_range = table["true_cif"].max() - table["true_cif"].min()
    km_range = table["naive_km"].max() - table["naive_km"].min()
    assert true_range > 0.15, "the truth should move a lot across these scenarios"
    assert km_range < true_range / 3, "the naive estimate should barely move"


def test_aalen_johansen_tracks_the_truth_as_the_burden_changes():
    table = validation.km_bias_vs_competing_risk_burden(
        config=GeneratorConfig(n_patients=1500, seed=17)
    )
    assert (table["aalen_johansen"] - table["true_cif"]).abs().max() < 0.03


# --- hazard ratios -----------------------------------------------------------


def test_cause_specific_cox_recovers_the_generating_coefficients():
    """The validation that licenses the rest: if this failed, the divergence
    from Fine-Gray could be an implementation error rather than a property of
    the two estimands."""
    table = validation.replicate_cause_specific_recovery(
        12, GeneratorConfig(n_patients=3000)
    )
    assert table["bias"].abs().max() < 0.06
    # No coefficient should be off by more than a few Monte Carlo SEs.
    assert table["bias_in_mc_se"].abs().max() < 4.0


def test_the_two_hazard_ratios_disagree_on_the_competing_cause_covariate(data):
    """The headline.

    ``comorbidity`` has a cause-specific effect on cancer death of exactly
    zero, so a cause-specific Cox should return a hazard ratio near 1. Its
    subdistribution hazard ratio is well below 1, because comorbid patients die
    of something else first and so are less likely to ever die of cancer. Both
    are correct answers to different questions.
    """
    table = models.hazard_ratio_comparison(data.frame, data.config).set_index("covariate")

    assert abs(table.loc["comorbidity", "cs_log_hr_cancer"]) < 0.25
    assert table.loc["comorbidity", "subdist_log_hr"] < -0.3
    assert table.loc["comorbidity", "subdist_hr"] < 0.75


def test_a_covariate_with_no_competing_effect_shows_similar_hazard_ratios(data):
    """``high_grade`` has zero effect on other-cause mortality, so the two
    hazard ratios should broadly agree — the contrast that makes the
    comorbidity result meaningful rather than an artefact of the fitter."""
    table = models.hazard_ratio_comparison(data.frame, data.config).set_index("covariate")
    gap_high_grade = abs(table.loc["high_grade", "cs_minus_subdist_log_hr"])
    gap_comorbidity = abs(table.loc["comorbidity", "cs_minus_subdist_log_hr"])
    assert gap_high_grade < gap_comorbidity
    assert table.loc["high_grade", "subdist_hr"] > 1.5


def test_fine_gray_is_stable_in_the_grid_resolution(data):
    """The expansion converges to the exact estimator as the grid refines."""
    coarse = models.fit_fine_gray(data.frame, CAUSE_CANCER, n_cuts=40)
    fine = models.fit_fine_gray(data.frame, CAUSE_CANCER, n_cuts=120)
    for name in COVARIATES:
        assert float(coarse.coefficients.loc[name, "coef"]) == pytest.approx(
            float(fine.coefficients.loc[name, "coef"]), abs=0.02
        )


def test_fine_gray_keeps_competing_failures_in_the_risk_set(data):
    """The defining feature. If competing failures left the risk set, this
    would just be a cause-specific model with extra steps, and the two
    estimates would coincide."""
    table = models.hazard_ratio_comparison(data.frame, data.config).set_index("covariate")
    assert table["cs_minus_subdist_log_hr"].abs().max() > 0.2


def test_bootstrap_and_model_based_standard_errors_are_comparable(data):
    """A measured result that went against the expectation behind the code.

    The bootstrap was written because the weighted-Cox partial likelihood
    treats one patient's many expanded intervals as independent observations
    and should therefore understate uncertainty, and because lifelines 0.30.3
    raises NotImplementedError for robust=True on CoxTimeVaryingFitter, leaving
    no model-based route to a valid interval.

    Measured, the two agree within about 10% in this setup — the inflation does
    not materialise at this sample size and censoring pattern. The bootstrap is
    kept because its validity does not depend on that agreement holding, but
    the honest statement is that it did not change the conclusions here, so
    this test pins agreement rather than a direction that is not robust.
    """
    boot = validation.bootstrap_fine_gray(data.frame, n_boot=40, seed=5, n_cuts=25)
    assert boot.attrs["n_boot_successful"] >= 30
    assert boot["bootstrap_se"].gt(0).all()
    assert boot["se_ratio"].between(0.7, 1.6).all(), (
        "a large discrepancy would mean the expansion or the weights are wrong"
    )


def test_bootstrap_interval_covers_the_point_estimate(data):
    boot = validation.bootstrap_fine_gray(data.frame, n_boot=40, seed=6, n_cuts=25)
    for _, row in boot.iterrows():
        assert row["ci_low_log_hr"] <= row["subdist_log_hr"] <= row["ci_high_log_hr"]


def test_censoring_distribution_is_estimated_with_the_indicator_inverted(data):
    """Fine-Gray weights need G(t), the survival function of the *censoring*
    time. Inverting the indicator by mistake produces weights that are wrong
    but still run, so the direction is worth pinning: with a modest censoring
    rate, G should stay high through follow-up while event-free survival falls.
    """
    timeline, g_values = models._censoring_survival(data.frame)
    assert g_values[0] == pytest.approx(1.0, abs=1e-9)
    assert np.all(np.diff(g_values) <= 1e-12), "G must be non-increasing"

    interior = models._evaluate_step(timeline, g_values, np.array([2.0, 5.0, 9.0]))
    assert (interior > 0.5).all(), "G should stay high through follow-up"

    overall = 1.0 - data.true_cif_at(9.0, CAUSE_CANCER) - data.true_cif_at(9.0, CAUSE_OTHER)
    assert interior[-1] > overall, "censoring should be lighter than failure here"


def test_censoring_survival_hits_zero_at_the_administrative_horizon(data):
    """A real property of G, not a bug, and one that matters for the weights.

    Everyone still under observation at ten years is administratively censored
    there, so the censoring distribution has an atom at the horizon and G drops
    to exactly zero. Fine-Gray weights are G(t)/G(T_i), so a naive
    implementation divides by zero or produces weights of zero at the boundary.
    ``fit_fine_gray`` floors the denominator and drops intervals whose weight
    underflows, which is why it is stable here.
    """
    timeline, g_values = models._censoring_survival(data.frame)
    horizon = float(data.frame["time"].max())
    assert horizon == pytest.approx(data.config.max_followup_years, abs=1e-6)
    assert g_values[-1] == pytest.approx(0.0, abs=1e-12)

    administratively_censored = (
        (data.frame["cause"] == CAUSE_CENSORED) & (data.frame["time"] > horizon - 1e-3)
    ).sum()
    assert administratively_censored > 50

    # The fit must survive it.
    fit = models.fit_fine_gray(data.frame, CAUSE_CANCER, n_cuts=25)
    assert np.isfinite(fit.coefficients["coef"].to_numpy()).all()
