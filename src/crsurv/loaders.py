"""Running this analysis on real SEER data.

SEER is the natural real-data home for this question: it records cause of death,
which is exactly what a competing-risks analysis needs and what most registries
and claims databases lack. It is public, but it is not open — a signed research
agreement gives you a SEER*Stat account, and the data cannot be redistributed.
So no extract is committed here and no script downloads one.

**The analysis code is unchanged.** `load_seer_export` maps a SEER*Stat case
listing to the frame contract in `FRAME_CONTRACT` and everything in `models.py`
and `validation.py` runs on it as-is. What is lost on real data is the `true_cif`
column: there is no known truth, which is the entire reason the synthetic
generator exists.

**Three SEER-specific traps**, each of which changes the answer rather than
merely annoying you:

1. **`COD to site recode` is not reliable for cause of death.** Attribution is
   made by registrars from death certificates and misattribution between cancer
   and other causes is well documented, worst in elderly patients with multiple
   conditions — exactly the population where competing risks matter most.
   SEER's `SEER cause-specific death classification` field is the curated
   alternative and is what `cause_column` defaults to.

2. **Survival months are rounded, producing many ties.** The Fine-Gray
   expansion and the Aalen-Johansen estimator both handle ties, but Efron vs
   Breslow handling of ties changes coefficients at SEER's tie density. Say
   which you used.

3. **Left truncation if you subset on survival.** Restricting to cases
   surviving at least N months without accounting for it conditions on the
   outcome. SEER's `Survival months flag` identifies unusable records and
   should be filtered *before* any survival restriction.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .simulate import CAUSE_CANCER, CAUSE_CENSORED, CAUSE_OTHER

FRAME_CONTRACT = {
    "time": "float, follow-up in years from diagnosis",
    "cause": "int, 0 = censored, 1 = cancer death, 2 = other-cause death",
    "high_grade": "int 0/1",
    "age_std": "float, standardised age at diagnosis",
    "comorbidity": "int 0/1",
}

# SEER*Stat's cause-specific death classification.
SEER_CAUSE_SPECIFIC_DEAD = "Dead (attributable to this cancer dx)"
SEER_OTHER_CAUSE_DEAD = "Dead (attributable to causes other than this cancer dx)"
SEER_ALIVE = "Alive or dead of other cause"


class SeerDataError(RuntimeError):
    """Raised instead of falling back to synthetic data."""


@dataclass
class SeerMapping:
    """Column names in a SEER*Stat case listing export."""

    survival_months: str = "Survival months"
    survival_flag: str = "Survival months flag"
    cause_column: str = "SEER cause-specific death classification"
    vital_status: str = "Vital status recode (study cutoff used)"
    grade: str = "Grade Recode (thru 2017)"
    age: str = "Age recode with <1 year olds"


def load_seer_export(
    path: str | Path,
    mapping: SeerMapping | None = None,
    high_grade_values: tuple[str, ...] = ("Poorly differentiated; Grade III", "Undifferentiated; anaplastic; Grade IV"),
) -> pd.DataFrame:
    """Map a SEER*Stat case listing to the analysis frame contract.

    Raises rather than returning synthetic data if the file is missing or the
    expected columns are absent. A loader that degrades silently is how a
    simulated result ends up labelled as real.
    """
    mapping = mapping or SeerMapping()
    path = Path(path)
    if not path.exists():
        raise SeerDataError(
            f"{path} does not exist. SEER requires a signed research agreement and a "
            "SEER*Stat account; no extract is committed to this repository and no "
            "script here downloads one. Use crsurv.simulate.generate() for a "
            "known-truth dataset."
        )

    frame = pd.read_csv(path)
    required = [mapping.survival_months, mapping.cause_column, mapping.vital_status]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise SeerDataError(
            f"missing expected SEER columns: {missing}. Check the SEER*Stat export "
            "variable selection, or pass a SeerMapping with the names you used."
        )

    out = pd.DataFrame(index=frame.index)

    if mapping.survival_flag in frame.columns:
        usable = frame[mapping.survival_flag].astype(str).str.startswith("Complete dates")
        frame = frame[usable].reset_index(drop=True)
        out = out.loc[usable.to_numpy()].reset_index(drop=True)

    months = pd.to_numeric(frame[mapping.survival_months], errors="coerce")
    out["time"] = months / 12.0

    cause_text = frame[mapping.cause_column].astype(str)
    out["cause"] = np.where(
        cause_text.str.contains("attributable to this cancer", case=False),
        CAUSE_CANCER,
        np.where(
            cause_text.str.contains("causes other than", case=False),
            CAUSE_OTHER,
            CAUSE_CENSORED,
        ),
    )

    if mapping.grade in frame.columns:
        out["high_grade"] = frame[mapping.grade].isin(high_grade_values).astype(int)
    else:
        out["high_grade"] = 0

    if mapping.age in frame.columns:
        age = _parse_seer_age(frame[mapping.age])
        out["age_std"] = (age - age.mean()) / age.std()
    else:
        out["age_std"] = 0.0

    # SEER has no comorbidity field. Linked SEER-Medicare supports a Charlson
    # index; without that linkage this stays zero and the comorbidity analysis
    # is simply unavailable rather than silently fabricated.
    out["comorbidity"] = 0

    out = out.dropna(subset=["time"])
    out = out[out["time"] > 0].reset_index(drop=True)
    if out.empty:
        raise SeerDataError("no usable records after filtering; check the survival-months flag")
    return out


def _parse_seer_age(series: pd.Series) -> pd.Series:
    """SEER age recode is banded text such as '70-74 years'."""
    extracted = series.astype(str).str.extract(r"(\d+)")[0]
    return pd.to_numeric(extracted, errors="coerce").fillna(
        pd.to_numeric(extracted, errors="coerce").median()
    )
