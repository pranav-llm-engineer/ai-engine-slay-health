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
