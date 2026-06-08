from app.schemas.pathology_input import PathologyInput, ReactiveStatus, DetectedStatus

def compute_idri(patient: PathologyInput) -> float:
    """
    Infectious Disease Risk Index (IDRI).
    """
    infection = patient.infection
    score = 100.0

    if infection.hiv_antibody_result == ReactiveStatus.REACTIVE or infection.hiv_p24_result == DetectedStatus.DETECTED:
        score -= 100.0
    if infection.hbsag_result == ReactiveStatus.REACTIVE:
        score -= 80.0
    if infection.anti_hcv_result == ReactiveStatus.REACTIVE:
        score -= 80.0
    if infection.vdrl_result == ReactiveStatus.REACTIVE:
        score -= 60.0
    
    if patient.sex.value == "F":
        if infection.rubella_immune is False:
            score -= 30.0

    return round(max(0.0, min(100.0, score)), 2)
