## 4. Mathematical Scoring Engine

The math engine is **pure Python with NumPy** — no LLM involved. This is critical for:
- Reproducibility (same inputs → same scores always)
- Auditability (scores are mathematically traceable)
- Speed (sub-millisecond computation vs. 2-4s LLM call)

### `app/scoring/gps.py` — Gaussian Penalty Score

```python
# app/scoring/gps.py
import numpy as np
from dataclasses import dataclass
from typing import Literal


ClinicalUrgency = Literal["routine", "fertility_critical", "life_threatening"]

ALPHA_MAP: dict[ClinicalUrgency, float] = {
    "routine": 1.0,
    "fertility_critical": 1.5,
    "life_threatening": 2.0,
}


@dataclass(frozen=True)
class ReferenceSpec:
    lower: float
    upper: float
    optimum: float               # Physiological optimum — NOT midpoint
    urgency: ClinicalUrgency = "routine"
    adverse_side: Literal["high", "low", "both"] = "both"
    asymmetry_factor: float = 1.0  # >1.0 = steeper penalty on adverse side


def gaussian_penalty_score(
    value: float,
    spec: ReferenceSpec,
) -> float:
    """
    GPS(x) = 100 × exp(−α × ((x − μ_opt) / σ_ref)²)

    Asymmetric variant: steeper penalty on adverse side.
    Scores 0–100. Score 100 = at optimum; Score 0 = extreme deviation.
    """
    alpha = ALPHA_MAP[spec.urgency]
    sigma_ref = (spec.upper - spec.lower) / 6.0  # Six-sigma interpretation

    deviation = (value - spec.optimum) / sigma_ref

    # Apply asymmetry: amplify penalty on the clinically adverse side
    if spec.adverse_side == "high" and deviation > 0:
        deviation *= spec.asymmetry_factor
    elif spec.adverse_side == "low" and deviation < 0:
        deviation *= spec.asymmetry_factor
    elif spec.adverse_side == "both":
        deviation *= spec.asymmetry_factor

    score = 100.0 * float(np.exp(-alpha * deviation**2))
    return round(max(0.0, min(100.0, score)), 2)


def flag_parameter(value: float, spec: ReferenceSpec) -> str:
    """Returns a clinical flag string for a parameter value."""
    if abs(value - spec.optimum) < 0.01:
        return "OPTIMAL"
    deviation = (value - spec.optimum) / ((spec.upper - spec.lower) / 6.0)
    if deviation > 3.0:
        return "CRITICAL_HIGH"
    elif deviation < -3.0:
        return "CRITICAL_LOW"
    elif deviation > 0:
        return "ABOVE_OPTIMUM"
    else:
        return "BELOW_OPTIMUM"
```

### `app/scoring/reference_ranges.py` — Reference + Optimum Database

```python
# app/scoring/reference_ranges.py
# The optimum values are NOT midpoints — they are physiological targets
# sourced from WHO, ACOG, AHA, ESHRE guidelines.

from app.scoring.gps import ReferenceSpec
from app.schemas.pathology_input import Sex


def get_hemoglobin_spec(sex: Sex, age: int, pregnancy_planned: bool = True) -> ReferenceSpec:
    """Premenopausal female planning pregnancy: optimum = 14 g/dL, NOT 13.75."""
    if sex == Sex.FEMALE:
        return ReferenceSpec(
            lower=12.0, upper=15.5, optimum=14.0,
            urgency="fertility_critical" if pregnancy_planned else "routine",
            adverse_side="low", asymmetry_factor=1.5
        )
    return ReferenceSpec(lower=13.5, upper=17.5, optimum=15.5, adverse_side="low")


def get_tsh_spec(sex: Sex, age: int, pregnancy_planned: bool = True) -> ReferenceSpec:
    """
    For fertility-age females planning pregnancy, TSH optimum is 1.5-2.5 µIU/mL
    per ATA 2017 guidelines — NOT the 2.2 midpoint of 0.4-4.0 range.
    Critical: TSH > 4.0 in pregnancy-age female = URGENT.
    """
    if sex == Sex.FEMALE and pregnancy_planned:
        return ReferenceSpec(
            lower=0.4, upper=2.5,    # ATA recommended upper limit pre-conception
            optimum=1.5,
            urgency="fertility_critical",
            adverse_side="high", asymmetry_factor=2.0  # Hypothyroid worse for fertility
        )
    return ReferenceSpec(lower=0.4, upper=4.0, optimum=2.0)


def get_ldl_spec(sex: Sex, age: int) -> ReferenceSpec:
    """LDL: adverse side is HIGH only. Low LDL is not penalized."""
    return ReferenceSpec(
        lower=0, upper=100, optimum=70,
        adverse_side="high", asymmetry_factor=1.8,
        urgency="routine"
    )


REFERENCE_SPECS_MALE = {
    "sperm_concentration": ReferenceSpec(
        lower=15.0, upper=300.0, optimum=55.0,
        urgency="fertility_critical", adverse_side="low", asymmetry_factor=2.0
    ),
    "progressive_motility": ReferenceSpec(
        lower=30.0, upper=100.0, optimum=55.0,
        urgency="fertility_critical", adverse_side="low", asymmetry_factor=2.0
    ),
    "normal_morphology": ReferenceSpec(
        lower=4.0, upper=100.0, optimum=14.0,
        urgency="fertility_critical", adverse_side="low", asymmetry_factor=1.5
    ),
    "vitality": ReferenceSpec(
        lower=54.0, upper=100.0, optimum=75.0,
        urgency="fertility_critical", adverse_side="low"
    ),
    "semen_volume": ReferenceSpec(
        lower=1.5, upper=6.0, optimum=3.5,
        urgency="fertility_critical"
    ),
}

REFERENCE_SPECS_SHARED = {
    "hba1c": ReferenceSpec(
        lower=4.0, upper=5.6, optimum=5.0,
        urgency="routine", adverse_side="high", asymmetry_factor=1.5
    ),
    "egfr": ReferenceSpec(
        lower=90.0, upper=130.0, optimum=115.0,
        urgency="routine", adverse_side="low"
    ),
    "ferritin_female": ReferenceSpec(
        lower=10.0, upper=120.0, optimum=50.0,
        urgency="fertility_critical", adverse_side="low", asymmetry_factor=1.5
    ),
    "hba2_beta_thal_threshold": 3.5,   # Diagnostic threshold — not a GPS input
}
```

### `app/scoring/mfi.py` — Male Fertility Index (WHO 2021)

```python
# app/scoring/mfi.py
from app.schemas.pathology_input import SemenAnalysis
from app.scoring.gps import gaussian_penalty_score, ReferenceSpec, REFERENCE_SPECS_MALE


def compute_mfi(semen: SemenAnalysis, varicocele_grade: int | None = None) -> float:
    """
    MFI = 0.35×TMSC_score + 0.25×Morph_score + 0.15×Vol_score
          + 0.15×Vital_score + 0.10×pH_score

    varicocele_grade: None=unknown, 0=absent, 1=mild(×0.95), 2=mod(×0.85), 3=severe(×0.70)
    Returns: 0–100 (100 = optimal WHO+ fertility)
    """
    tmsc_spec = ReferenceSpec(
        lower=16.0, upper=200.0, optimum=40.0,
        urgency="fertility_critical", adverse_side="low", asymmetry_factor=2.0
    )
    tmsc_score = gaussian_penalty_score(semen.tmsc, tmsc_spec)

    morph_score = gaussian_penalty_score(
        semen.normal_morphology_pct, REFERENCE_SPECS_MALE["normal_morphology"]
    )

    vol_score = gaussian_penalty_score(
        semen.volume, REFERENCE_SPECS_MALE["semen_volume"]
    )

    vital_score = gaussian_penalty_score(
        semen.vitality_pct, REFERENCE_SPECS_MALE["vitality"]
    )

    # pH: 100 if 7.2–8.0, gaussian penalty outside
    ph_spec = ReferenceSpec(lower=7.2, upper=8.0, optimum=7.5)
    ph_score = gaussian_penalty_score(semen.ph, ph_spec)

    mfi = (
        0.35 * tmsc_score +
        0.25 * morph_score +
        0.15 * vol_score +
        0.15 * vital_score +
        0.10 * ph_score
    )

    # Varicocele multiplier (from Radiology — injected at domain level)
    grade_multipliers = {0: 1.0, 1: 0.95, 2: 0.85, 3: 0.70}
    if varicocele_grade is not None:
        mfi *= grade_multipliers.get(varicocele_grade, 1.0)

    return round(max(0.0, min(100.0, mfi)), 2)
```

---

