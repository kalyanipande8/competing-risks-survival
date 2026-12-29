# Competing risks: Fine-Gray, cause-specific Cox, and the size of the naive error

Two questions that get conflated, measured against a **known cumulative
incidence**:

1. Does censoring competing events and running Kaplan-Meier actually matter, and
   by how much?
2. When do cause-specific and subdistribution hazard ratios disagree, and by
   how much?

The data are synthetic so that the true cumulative incidence is obtained by
**numerically integrating the generating hazards** — no estimator touches it.
That is what turns "Kaplan-Meier overestimates" from a statement of theory into
a measurement.

```bash
pip install -r requirements.txt
python scripts/run_analysis.py              # whole analysis, writes results/
python scripts/run_analysis.py --patients 5000 --reps 50 --boot 200
pytest -q
```

## The setting

Older patients with early-stage prostate cancer. Two competing causes: death
from cancer, and death from other causes — which is common in this age band and
is exactly what makes the machinery necessary. 3,000 patients over 10 years:
1,085 cancer deaths, 920 other-cause deaths, 995 censored.

One covariate is deliberately configured so the two hazard ratios must diverge.
**`comorbidity` has a cause-specific effect on cancer death of exactly zero**
and a strong effect on other-cause death. It cannot change the rate at which
cancer kills you; it can and does change your probability of ever dying of
cancer, because it kills you first.

## Result 1: the naive Kaplan-Meier error is large and grows

Cumulative incidence of cancer death, against the integrated truth:

| Years | True CIF | Aalen-Johansen | Naive 1−KM | AJ error | KM error | KM overestimate |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.0317 | 0.0309 | 0.0317 | −0.0008 | 0.0000 | 0.1% |
| 2 | 0.0879 | 0.0908 | 0.0973 | +0.0028 | +0.0094 | 10.6% |
| 5 | 0.2746 | 0.2734 | 0.3336 | −0.0012 | +0.0590 | **21.5%** |
| 7 | 0.3726 | 0.3699 | 0.4825 | −0.0027 | +0.1099 | **29.5%** |
| 10 | 0.4699 | 0.4580 | 0.6477 | −0.0119 | +0.1778 | **37.8%** |

Over 40 replicates, so the bias is separable from noise:

| Years | True CIF | AJ mean error | AJ RMSE | KM mean error | KM overestimate | KM bias ÷ AJ RMSE |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.0879 | −0.0004 | 0.0055 | +0.0063 | 7.2% | 1.1 |
| 5 | 0.2751 | −0.0002 | 0.0098 | +0.0598 | 21.7% | 6.1 |
| 10 | 0.4717 | +0.0001 | 0.0086 | +0.1990 | **42.2%** | **23.1** |

Aalen-Johansen is unbiased to three decimal places at every horizon. At ten
years the naive estimator's bias is **23 times the Aalen-Johansen estimator's
typical error** — this is not a close call, and it is not a small-sample issue,
because it does not shrink with n.

### The naive estimator barely responds to competing risk

Holding everything else fixed and varying only the other-cause hazard:

| Competing-cause share of failures | True CIF (10y) | Aalen-Johansen | Naive 1−KM | KM overestimate |
|---:|---:|---:|---:|---:|
| 24.1% | 0.5895 | 0.5734 | 0.6597 | 11.9% |
| 36.9% | 0.5221 | 0.5081 | 0.6504 | 24.6% |
| 45.9% | 0.4699 | 0.4580 | 0.6477 | 37.8% |
| 55.8% | 0.4095 | 0.3921 | 0.6328 | 54.5% |
| 64.2% | 0.3498 | 0.3331 | 0.6262 | **79.0%** |

**Read the last two columns together.** As competing risk rises, the true
probability of dying of cancer falls by 41% — from 0.59 to 0.35 — because more
patients die of something else first. The naive estimate moves by 5%, from 0.66
to 0.63. It is almost completely insensitive to the thing it should be most
sensitive to, which is the clearest statement of what censoring a competing
death actually does: it refuses to count it.

The practical consequence is that the error is not a fixed penalty you could
mentally adjust for. It scales with the competing-risk burden, so the same
analysis is nearly harmless in a young trial population and wrong by a factor of
nearly two in an elderly cohort.

## Result 2: the two hazard ratios answer different questions

| Covariate | True CS log HR (cancer) | CS HR (cancer) | True CS log HR (other) | CS HR (other) | **Subdistribution HR** |
|---|---:|---:|---:|---:|---:|
| high_grade | 0.95 | 2.474 | 0.00 | 0.977 | 2.194 |
| age_std | 0.15 | 1.228 | 0.55 | 1.730 | 0.992 |
| **comorbidity** | **0.00** | **0.910** | 1.10 | 3.402 | **0.523** |

With bootstrap intervals (150 resamples of patients):

| Covariate | Subdistribution HR | 95% CI | Excludes 1 |
|---|---:|---|:--:|
| high_grade | 2.194 | 1.956 – 2.466 | yes |
| age_std | 0.992 | 0.927 – 1.053 | no |
| comorbidity | **0.523** | **0.448 – 0.611** | **yes** |

**The comorbidity row is the whole point.** Its cause-specific effect on cancer
mortality is exactly zero by construction, and the cause-specific Cox model
correctly returns a hazard ratio of 0.91. Its subdistribution hazard ratio is
0.52, with an interval comfortably excluding 1.

Both numbers are right. They answer different questions:

- *Among men still alive, does comorbidity raise the rate of dying of prostate
  cancer?* **No** — HR 0.91, and the truth is exactly 1.0.
- *Does comorbidity change the probability of ever dying of prostate cancer?*
  **Yes, it roughly halves it** — HR 0.52, because comorbid men die of
  something else first.

A reader who takes the Fine-Gray output as evidence that comorbidity protects
against cancer death has drawn a biologically false conclusion from a correctly
fitted model. A reader who takes the cause-specific output as a statement about
a patient's actual prognosis has done the same in the other direction. This is
the most common error in applied competing-risks work and it is why both models
appear in the same table here.

**`age_std` shows the same divergence more quietly.** It raises the
cause-specific hazard of cancer death (HR 1.23, true log HR 0.15) and raises
other-cause mortality much more (HR 1.73). The two effects cancel on the
subdistribution scale, giving HR 0.99 with an interval containing 1. Age looks
like it has no effect on cancer death, when in fact it has a real one that is
masked by its larger effect on the competing cause.

**`high_grade` is the control.** It has zero effect on other-cause mortality, so
the two hazard ratios broadly agree (2.47 vs 2.19) — which is what shows the
comorbidity divergence is a property of the estimands rather than an artefact of
the fitter.

### The cause-specific model recovers the generating coefficients

Over 40 replicates. Without this, the divergence above could be an
implementation bug rather than a property of the two estimands.

| Cause | Covariate | True log HR | Mean estimate | Bias | Bias ÷ MC SE |
|---|---|---:|---:|---:|---:|
| cancer | high_grade | 0.95 | 0.9510 | +0.0010 | 0.1 |
| cancer | age_std | 0.15 | 0.1416 | −0.0084 | −1.8 |
| cancer | comorbidity | 0.00 | 0.0133 | +0.0133 | 1.0 |
| other | high_grade | 0.00 | −0.0095 | −0.0095 | −0.8 |
| other | age_std | 0.55 | 0.5540 | +0.0040 | 0.5 |
| other | comorbidity | 1.10 | 1.1132 | +0.0132 | 1.2 |

Every coefficient is within two Monte Carlo standard errors of the truth, and
the largest absolute bias is 0.013 on the log-hazard scale.

## An expectation that did not hold

The bootstrap was written because the Fine-Gray fit here is a weighted Cox model
on an expanded dataset, where one competing-cause failure contributes many
intervals. The partial likelihood treats those as independent observations, so
the model-based standard errors should be too small — and lifelines 0.30.3
raises `NotImplementedError` for `robust=True` on `CoxTimeVaryingFitter`,
leaving no model-based route to a valid interval.

**Measured, the two agree within about 10%** (bootstrap ÷ model-based SE: 0.99,
0.95, 1.08). The anticipated understatement does not appear at this sample size
and censoring pattern, and no conclusion here turns on which is used. The
bootstrap is kept because its validity does not depend on that agreement
continuing to hold, and the `se_ratio` column is reported so a reader can see
that it did not matter.

## What's real vs synthetic

**Real.** The cause-specific Cox models (lifelines). The Aalen-Johansen
estimator (lifelines). **The Fine-Gray model is implemented here, not
imported** — lifelines has none — as a weighted Cox fit on the subdistribution
risk set, where competing-cause failures stay in the risk set with an IPCW
weight. The bootstrap, the replication, and every number above come from
`scripts/run_analysis.py`.

**Synthetic.** The patients. Event times come from a cause-specific-hazards
construction with Weibull baselines; the true CIF for each cause is then
obtained by numerically integrating `CIF_k(t) = ∫ h_k(u) S(u) du` on a 2,001-point
grid, using only the generator's own parameters. `test_cif_integration_is_grid_independent`
confirms the result does not move when the grid is refined tenfold, and
`test_cifs_sum_to_one_minus_overall_survival` confirms the defining identity.

The marginal CIF is computed by **averaging individual CIFs over the realised
covariate distribution**, not by plugging mean covariates into the formula. The
second is wrong whenever the CIF is non-linear in the linear predictor, which it
always is, and Aalen-Johansen estimates the marginal quantity.

**Running on SEER.** `loaders.py` maps a SEER\*Stat case listing to the frame
contract and the analysis runs unchanged. SEER is public but requires a signed
research agreement, so no extract is committed and nothing here downloads one;
`load_seer_export` raises rather than falling back to synthetic data. Three
SEER-specific traps are documented there: cause-of-death misattribution (worst
in exactly the elderly population where competing risks matter most), tie
density from rounded survival months, and left truncation if you subset on
survival.

## Known limitations

- **The Fine-Gray expansion is an approximation.** The exact estimator needs
  time-varying weights; this discretises onto 60 cut points. Coefficients agree
  to within 0.02 between 40 and 120 cuts
  (`test_fine_gray_is_stable_in_the_grid_resolution`), but it is not the exact
  partial likelihood that `cmprsk` in R computes.
- **Censoring is independent of covariates.** The IPCW weights assume this. With
  covariate-dependent censoring the weights need a conditional censoring model,
  which is not implemented.
- **No subdistribution truth.** Only the cause-specific coefficients have a known
  value. The subdistribution hazard ratio is a different parameter with no closed
  form for this generator, so its column in `hazard_ratios.csv` is deliberately
  blank — filling it with the cause-specific value would be the exact confusion
  this repository is about.
- Two causes only, proportional hazards throughout, no time-varying covariates.
- One generator. The magnitude of every bias here is specific to its
  competing-risk burden, which is the point of the burden-scan table.

## Layout

```
src/crsurv/
  simulate.py    generator + true CIF by numerical integration
  models.py      cause-specific Cox, Fine-Gray (implemented), Aalen-Johansen, naive KM
  validation.py  bootstrap, replication, burden scan
  loaders.py     SEER*Stat mapping, no synthetic fallback
scripts/run_analysis.py
results/         every table above, regenerated on each run
tests/           22 tests
```

MIT licensed.
