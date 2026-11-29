"""Mean-reversion measurements shared by every spread construction method.

All time quantities are counted in bars. A spread is a one-dimensional array in
time order.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]

MIN_FIT_BARS = 3
AR_PARAMETERS = 2


@dataclass(frozen=True, slots=True)
class OUFit:
    """Ornstein-Uhlenbeck parameters recovered from an AR(1) regression."""

    kappa: float
    theta: float
    stationary_std: float

    @property
    def half_life(self) -> float:
        """Return the bars needed to close half of an expected deviation."""
        return float(np.log(2.0) / self.kappa)


@dataclass(frozen=True, slots=True)
class ScreenRules:
    """Filters and signal thresholds applied to every candidate spread.

    ``cost_hurdle`` is the return, as a fraction of gross exposure 1, that one
    trade from the entry to the exit threshold must exceed.
    """

    min_half_life: float
    max_half_life: float
    entry_z: float
    exit_z: float
    cost_hurdle: float


@dataclass(frozen=True, slots=True)
class Excursions:
    """Moves beyond the entry threshold and how many came back to the exit band."""

    count: int
    reverted: int


@dataclass(frozen=True, slots=True)
class SpreadScreen:
    """Formation filters and unseen-window behaviour of one spread.

    Half-lives are in bars. ``capturable_return`` is the entry-to-exit move as a
    return. ``mean_shift`` is the test mean minus ``theta`` in stationary standard
    deviations; ``std_ratio`` is test over formation standard deviation. Values
    that cannot be estimated are NaN.
    """

    half_life: float
    capturable_return: float
    passes_half_life: bool
    passes_cost: bool
    excursions: int
    reverted: int
    test_half_life: float
    mean_shift: float
    std_ratio: float


def fit_ou(spread: FloatArray) -> OUFit | None:
    """Fit ``S[t+1] = g + h * S[t] + noise`` and convert to OU parameters.

    Returns:
        The fit, or ``None`` when the slope is outside ``(0, 1)``, the series is
        constant or it is too short, so no mean reversion speed exists.
    """
    if len(spread) < MIN_FIT_BARS:
        return None
    previous, current = spread[:-1], spread[1:]
    centred = previous - previous.mean()
    spread_sum = float(centred @ centred)
    if spread_sum <= 0.0:
        return None
    slope = float(centred @ (current - current.mean())) / spread_sum
    if not 0.0 < slope < 1.0:
        return None
    intercept = float(current.mean() - slope * previous.mean())
    residuals = current - intercept - slope * previous
    degrees = max(len(residuals) - AR_PARAMETERS, 1)
    noise_variance = float(residuals @ residuals) / degrees
    if noise_variance <= 0.0:
        return None
    return OUFit(
        kappa=float(-np.log(slope)),
        theta=intercept / (1.0 - slope),
        stationary_std=float(np.sqrt(noise_variance / (1.0 - slope**2))),
    )


def z_scores(spread: FloatArray, fit: OUFit) -> FloatArray:
    """Return distance from the fitted mean in stationary standard deviations."""
    return (spread - fit.theta) / fit.stationary_std


def count_excursions(z: FloatArray, entry_z: float, exit_z: float) -> Excursions:
    """Count entries beyond ``entry_z`` and those that later reach ``exit_z``.

    An excursion stays open until ``z``, measured towards the entry side, falls to
    ``exit_z`` or below; a jump through zero therefore counts as a return. One
    still open on the last bar is counted but not reverted.
    """
    count, reverted, side = 0, 0, 0.0
    for value in z:
        if side and side * value <= exit_z:
            reverted += 1
            side = 0.0
        if not side and abs(value) >= entry_z:
            count += 1
            side = float(np.sign(value))
    return Excursions(count, reverted)


def screen_spread(
    formation: FloatArray, test: FloatArray, return_per_unit: float, rules: ScreenRules
) -> SpreadScreen:
    """Fit a spread on the formation window and measure it on the test window.

    Args:
        formation: Spread values used for all parameter estimates.
        test: Later values of the same spread; NaN entries are ignored.
        return_per_unit: Portfolio return at gross exposure 1 for a spread move of 1.
        rules: Filters and thresholds.
    """
    fit = fit_ou(formation)
    if fit is None:
        nan = float("nan")
        return SpreadScreen(nan, nan, False, False, 0, 0, nan, nan, nan)
    observed = test[~np.isnan(test)]
    excursions = count_excursions(z_scores(observed, fit), rules.entry_z, rules.exit_z)
    test_fit = fit_ou(observed)
    capturable = (rules.entry_z - rules.exit_z) * fit.stationary_std * return_per_unit
    mean_shift, std_ratio = float("nan"), float("nan")
    if len(observed) >= MIN_FIT_BARS:
        mean_shift = float((observed.mean() - fit.theta) / fit.stationary_std)
        std_ratio = float(observed.std(ddof=1) / formation.std(ddof=1))
    return SpreadScreen(
        half_life=fit.half_life,
        capturable_return=capturable,
        passes_half_life=rules.min_half_life <= fit.half_life <= rules.max_half_life,
        passes_cost=capturable > rules.cost_hurdle,
        excursions=excursions.count,
        reverted=excursions.reverted,
        test_half_life=float("nan") if test_fit is None else test_fit.half_life,
        mean_shift=mean_shift,
        std_ratio=std_ratio,
    )
