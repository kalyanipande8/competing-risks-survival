"""Run the competing-risks comparison and write every table to results/.

    python scripts/run_analysis.py
    python scripts/run_analysis.py --patients 5000 --reps 50 --boot 200
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from crsurv import models, validation  # noqa: E402
from crsurv.simulate import GeneratorConfig, generate  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patients", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--reps", type=int, default=40)
    parser.add_argument("--boot", type=int, default=150)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    args.results.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)

    config = GeneratorConfig(n_patients=args.patients, seed=args.seed)
    data = generate(config)

    counts = data.frame["cause"].value_counts().sort_index()
    print(f"{args.patients:,} patients over {config.max_followup_years:.0f} years")
    print(
        f"  cancer deaths      {counts.get(1, 0):>6,}\n"
        f"  other-cause deaths {counts.get(2, 0):>6,}\n"
        f"  censored           {counts.get(0, 0):>6,}"
    )

    # --- cumulative incidence --------------------------------------------
    cif = models.cif_comparison(data)
    print("\nCumulative incidence of cancer death, against the integrated truth")
    print(cif.round(4).to_string(index=False))

    cif_replicated = validation.replicate_cif_accuracy(args.reps, config)
    print(f"\nOver {args.reps} replicates")
    print(cif_replicated.round(4).to_string(index=False))

    burden = validation.km_bias_vs_competing_risk_burden(config=config)
    print("\nNaive Kaplan-Meier error against competing-risk burden")
    print(burden.round(4).to_string(index=False))

    # --- hazard ratios ----------------------------------------------------
    hazards = models.hazard_ratio_comparison(data.frame, config)
    print("\nCause-specific vs subdistribution hazard ratios")
    print(
        hazards[
            [
                "covariate",
                "true_cs_log_hr_cancer",
                "cs_hr_cancer",
                "true_cs_log_hr_other",
                "cs_hr_other",
                "subdist_hr",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )

    recovery = validation.replicate_cause_specific_recovery(args.reps, config)
    print(f"\nCause-specific Cox recovers the generating coefficients ({args.reps} replicates)")
    print(recovery.round(4).to_string(index=False))

    boot = validation.bootstrap_fine_gray(data.frame, n_boot=args.boot)
    print(f"\nFine-Gray with bootstrap intervals ({boot.attrs['n_boot_successful']} replicates)")
    print(
        boot[
            ["covariate", "subdist_hr", "hr_ci_low", "hr_ci_high", "bootstrap_se", "model_based_se", "se_ratio"]
        ]
        .round(4)
        .to_string(index=False)
    )

    summary = {
        "n_patients": args.patients,
        "seed": args.seed,
        "n_cancer_deaths": int(counts.get(1, 0)),
        "n_other_deaths": int(counts.get(2, 0)),
        "n_censored": int(counts.get(0, 0)),
        "true_cif_cancer_10y": float(data.true_cif_at(10.0, 1)),
        "aalen_johansen_10y": float(cif.loc[cif["time_years"] == 10.0, "aalen_johansen"].iloc[0]),
        "naive_km_10y": float(cif.loc[cif["time_years"] == 10.0, "naive_km"].iloc[0]),
        "km_relative_overestimate_10y_pct": float(
            cif.loc[cif["time_years"] == 10.0, "km_relative_overestimate_pct"].iloc[0]
        ),
        "n_bootstrap_successful": int(boot.attrs["n_boot_successful"]),
        "n_bootstrap_failed": int(boot.attrs["n_boot_failed"]),
    }

    for name, table in [
        ("cif_comparison", cif),
        ("cif_replicated", cif_replicated),
        ("km_bias_vs_burden", burden),
        ("hazard_ratios", hazards),
        ("cause_specific_recovery", recovery),
        ("fine_gray_bootstrap", boot),
        ("true_cif_curves", data.true_cif),
    ]:
        table.to_csv(args.results / f"{name}.csv", index=False)
    (args.results / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\nWrote {len(list(args.results.glob('*')))} files to {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
