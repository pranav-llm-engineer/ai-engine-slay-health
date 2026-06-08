from app.scoring.gps import gaussian_penalty_score, flag_parameter, ReferenceSpec

def test_gps_at_optimum():
    spec = ReferenceSpec(lower=10.0, upper=20.0, optimum=15.0)
    score = gaussian_penalty_score(15.0, spec)
    assert score == 100.0

def test_gps_asymmetric_penalty():
    spec = ReferenceSpec(
        lower=10.0, upper=20.0, optimum=15.0,
        adverse_side="high", asymmetry_factor=2.0
    )
    # Deviation on low side
    score_low = gaussian_penalty_score(10.0, spec)
    # Deviation on high side (same absolute distance from optimum)
    score_high = gaussian_penalty_score(20.0, spec)

    # Since asymmetry_factor is 2.0 on the 'high' side, score_high should be much lower (more heavily penalized) than score_low.
    assert score_high < score_low

def test_flag_parameter():
    spec = ReferenceSpec(lower=10.0, upper=20.0, optimum=15.0)
    assert flag_parameter(15.0, spec) == "OPTIMAL"
    assert flag_parameter(21.0, spec) == "CRITICAL_HIGH"
    assert flag_parameter(9.0, spec) == "CRITICAL_LOW"
    assert flag_parameter(18.0, spec) == "ABOVE_OPTIMUM"
    assert flag_parameter(12.0, spec) == "BELOW_OPTIMUM"
