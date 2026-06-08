import numpy as np

def test_score(value, lower, upper, optimum, asymmetry=1.0):
    sigma_ref = (upper - lower) / 2.0
    deviation = (value - optimum) / sigma_ref
    if deviation > 0:
        deviation *= asymmetry
    
    score = 100.0 * float(np.exp(-0.1 * 1.0 * deviation**2))
    return score

print("FG=85 (optimum):", test_score(85, 70, 100, 85))
print("FG=95 (normal high):", test_score(95, 70, 100, 85, asymmetry=1.5))
print("FG=100 (borderline prediabetic):", test_score(100, 70, 100, 85, asymmetry=1.5))
print("FG=126 (diabetic):", test_score(126, 70, 100, 85, asymmetry=1.5))
print("FG=150 (high diabetic):", test_score(150, 70, 100, 85, asymmetry=1.5))
