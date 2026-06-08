from app.schemas.pathology_input import SemenAnalysis
from app.scoring.gps import gaussian_penalty_score, ReferenceSpec
from app.scoring.reference_ranges import REFERENCE_SPECS_MALE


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
