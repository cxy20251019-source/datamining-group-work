"""Training-prior correction shared by the signal writer and the M3 consumer."""
import numpy as np


def prior_calibration(p_bal, train_base_rate):
    """Undo balanced class odds, equivalent to adding logit(q) to logit(p_bal).

    Compute directly in probability space to preserve endpoints without clipping.
    The odds correction is exact for balanced weights, not a guarantee of
    calibration under model error or a change in prevalence after training.
    """
    p, q = np.asarray(p_bal, float), np.asarray(train_base_rate, float)
    if not ((0 <= p) & (p <= 1)).all() or not ((0 < q) & (q < 1)).all():
        raise ValueError("Expected balanced probabilities in [0, 1] and training rates in (0, 1)")
    return p * q / (p * q + (1 - p) * (1 - q))
