from app.schemas.pathology_input import PathologyInput
from app.scoring.gps import gaussian_penalty_score, ReferenceSpec

def compute_hvrs(patient: PathologyInput) -> float:
    """
    Haemoglobin Variant Risk Score (HVRS).
    Evaluates genetic risk based on Hb-HPLC and Total Hb.
    """
    hb_hplc = patient.hb_hplc
    iron = patient.iron_studies

    # Base score
    score = 100.0

    # Total Hb Penalty
    if patient.sex.value == "F":
        hb_spec = ReferenceSpec(lower=12.0, upper=15.5, optimum=14.0, adverse_side="low", asymmetry_factor=1.5)
    else:
        hb_spec = ReferenceSpec(lower=13.5, upper=17.5, optimum=15.5, adverse_side="low")
    
    hb_score = gaussian_penalty_score(hb_hplc.total_hb, hb_spec)
    
    # 70% genetic variants, 30% total Hb score
    variant_penalty = 0.0

    if hb_hplc.hba2 >= 3.5:
        # High risk of beta-thalassemia trait
        variant_penalty += 80.0
    elif hb_hplc.hba2 >= 2.5 and iron.serum_ferritin < 30:
        # Potential iron-deficiency masking beta-thalassemia
        variant_penalty += 40.0

    if hb_hplc.hbs > 0:
        variant_penalty += 80.0
    if hb_hplc.hbc > 0:
        variant_penalty += 60.0
    if hb_hplc.hbe > 0:
        variant_penalty += 60.0
    if hb_hplc.hbd > 0:
        variant_penalty += 60.0

    genetic_score = max(0.0, 100.0 - variant_penalty)

    hvrs = (0.70 * genetic_score) + (0.30 * hb_score)
    return round(max(0.0, min(100.0, hvrs)), 2)
