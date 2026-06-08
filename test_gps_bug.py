from app.scoring.gps import gaussian_penalty_score, ReferenceSpec
from app.scoring.reference_ranges import get_ldl_spec
from app.schemas.pathology_input import Sex

# LDL
ldl_spec = get_ldl_spec(Sex.FEMALE, 28)
ldl_score = gaussian_penalty_score(115.0, ldl_spec)

# Triglycerides
tg_spec = ReferenceSpec(lower=40.0, upper=150.0, optimum=90.0, adverse_side="high", asymmetry_factor=1.5)
tg_score = gaussian_penalty_score(125.0, tg_spec)

# Fasting Glucose
fg_spec = ReferenceSpec(lower=70.0, upper=100.0, optimum=85.0, adverse_side="high", asymmetry_factor=1.5)
fg_score = gaussian_penalty_score(95.0, fg_spec)

print(f"LDL Score: {ldl_score}")
print(f"TG Score: {tg_score}")
print(f"FG Score: {fg_score}")
print(f"BLRI: {(0.40 * ldl_score) + (0.30 * tg_score) + (0.30 * fg_score)}")

# HVRS variables
# esr=25.0
esr_spec = ReferenceSpec(lower=0.0, upper=20.0, optimum=10.0, adverse_side="high", asymmetry_factor=1.5)
esr_score = gaussian_penalty_score(25.0, esr_spec)
print(f"ESR Score: {esr_score}")

