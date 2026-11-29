"""Johansen method: find a stationary weighted sum of several log prices."""

import warnings
from dataclasses import dataclass

import numpy as np
from statsmodels.tsa.vector_ar.vecm import coint_johansen

from quantbox.domain.spreads import FloatArray

CRITICAL_VALUE_COLUMNS = {0.90: 0, 0.95: 1, 0.99: 2}
IMAGINARY_TOLERANCE = 1e-8


@dataclass(frozen=True, slots=True)
class JohansenFit:
    """Trace test of "no cointegration" and the leading candidate portfolio."""

    trace_statistic: float
    critical_value: float
    weights: tuple[float, ...]

    @property
    def cointegrated(self) -> bool:
        """Return whether rank 0 is rejected."""
        return self.trace_statistic > self.critical_value


def johansen_fit(
    log_prices: FloatArray, det_order: int, k_ar_diff: int, confidence: float
) -> JohansenFit:
    """Test a basket for cointegration and return the first eigenvector's weights.

    Args:
        log_prices: Shape (timestamps, instruments), without gaps.
        det_order: Deterministic term as defined by statsmodels; 0 is a constant.
        k_ar_diff: Number of lagged differences.
        confidence: 0.90, 0.95 or 0.99.

    Returns:
        The fit, with weights scaled so their absolute values sum to 1 and the
        largest one positive.

    Raises:
        ValueError: On an unsupported confidence level, gaps or a degenerate basket.
    """
    if confidence not in CRITICAL_VALUE_COLUMNS:
        raise ValueError(f"confidence must be one of {sorted(CRITICAL_VALUE_COLUMNS)}")
    if not np.isfinite(log_prices).all():
        raise ValueError("log prices must be finite")
    with warnings.catch_warnings():
        # NumPy returns eigen results as complex; the imaginary parts are checked below.
        warnings.simplefilter("ignore", np.exceptions.ComplexWarning)
        result = coint_johansen(log_prices, det_order, k_ar_diff)
    values, vector = np.asarray(result.eig), np.asarray(result.evec)[:, 0]
    imaginary = max(np.abs(values.imag).max(), np.abs(vector.imag).max())
    out_of_range = values.real.min() < -IMAGINARY_TOLERANCE or values.real.max() >= 1.0
    if imaginary > IMAGINARY_TOLERANCE or out_of_range:
        raise ValueError("Johansen eigenvalues are not real values in [0, 1); degenerate basket")
    real = vector.real
    weights = real / np.abs(real).sum()
    weights *= np.sign(weights[np.argmax(np.abs(weights))])
    return JohansenFit(
        trace_statistic=float(result.lr1[0]),
        critical_value=float(result.cvt[0, CRITICAL_VALUE_COLUMNS[confidence]]),
        weights=tuple(float(weight) for weight in weights),
    )
