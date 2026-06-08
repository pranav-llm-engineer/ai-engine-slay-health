import numpy as np

def test_score(value, lower, upper, optimum, asymmetry=1.0, alpha=1.0):
    sigma_ref = (upper - lower) / 2.0
    deviation = (value - optimum) / sigma_ref
    if deviation > 0:
        deviation *= asymmetry
    
    score = 100.0 * float(np.exp(-0.1 * alpha * deviation**2))
    return score

# TSH: 0.4 - 2.5, optimum 1.5, asymmetry 2.0, alpha 1.5
print("TSH=5.2 (Hypothyroid):", test_score(5.2, 0.4, 2.5, 1.5, asymmetry=2.0, alpha=1.5))
