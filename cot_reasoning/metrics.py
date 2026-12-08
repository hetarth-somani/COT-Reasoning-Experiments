"""Stage-wise metrics and bootstrap confidence intervals.

Pure NumPy; no model / torch dependencies, so this module is unit-testable.

Formulas follow the report verbatim::

    FR(S)  = (1/N) sum_i  1[ yhat_i(S) != y_i^w ]                    (Eq 3)
    LD(x)  = z_{y_c}(x) - z_{y_w}(x)                                 (Eq 4)
    dLD(S) = (1/N) sum_i [ LD(patch_i(S)) - LD(x_i^w) ]               (Eq 4)
    S*     = min{ S : FR(S')<=eps_fr and dLD(S')<=eps_ld, all S'>=S } (Eq 5)
"""
from __future__ import annotations

from typing import Callable, Mapping, Sequence

import numpy as np

DEFAULT_STAGE_ORDER: tuple[str, ...] = (
    "setup",
    "computation",
    "transition",
    "conclusion",
)


# ---------------------------------------------------------------------------
# Per-pair quantity functions
# ---------------------------------------------------------------------------
def logit_difference(logits_row, correct_id: int, wrong_id: int) -> float:
    """``z_{y_c}(x) - z_{y_w}(x)`` for one prediction position."""
    row = np.asarray(logits_row)
    return float(row[correct_id] - row[wrong_id])


def predicted_token(logits_row) -> int:
    return int(np.argmax(np.asarray(logits_row)))


def is_flip(predicted_id: int, wrong_id: int) -> bool:
    return int(predicted_id) != int(wrong_id)


# ---------------------------------------------------------------------------
# Aggregate quantities
# ---------------------------------------------------------------------------
def flip_rate(predicted_ids: Sequence[int], wrong_ids: Sequence[int]) -> float:
    preds = np.asarray(predicted_ids)
    wrongs = np.asarray(wrong_ids)
    if preds.size == 0:
        return float("nan")
    return float(np.mean(preds != wrongs))


def delta_ld(patched_lds: Sequence[float], unpatched_lds: Sequence[float]) -> float:
    p = np.asarray(patched_lds, dtype=float)
    u = np.asarray(unpatched_lds, dtype=float)
    if p.size == 0:
        return float("nan")
    return float(np.mean(p - u))


def commitment_point(
    fr_by_stage: Mapping[str, float],
    dld_by_stage: Mapping[str, float],
    eps_fr: float,
    eps_ld: float,
    order: Sequence[str] = DEFAULT_STAGE_ORDER,
) -> str | None:
    """Earliest stage after which both metrics collapse below threshold (Eq 5)."""
    order = tuple(order)
    ok = [fr_by_stage[s] <= eps_fr and dld_by_stage[s] <= eps_ld for s in order]
    for i in range(len(order)):
        if all(ok[i:]):
            return order[i]
    return None


# ---------------------------------------------------------------------------
# Bootstrap CIs
# ---------------------------------------------------------------------------
def bootstrap_ci(
    values: Sequence[float],
    statistic: Callable[[np.ndarray], float] = np.mean,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Percentile bootstrap CI of ``statistic`` over i.i.d. resampled ``values``.

    For ``values`` = per-pair flip indicators this yields a CI on the flip rate;
    for per-pair ``dLD`` it yields a CI on the mean shift.  Resampling is at the
    *pair* level, exactly as required by the report's statistical protocol.
    """
    arr = np.asarray(values, dtype=float)
    n = arr.size
    if n == 0 or n_resamples <= 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    stats = np.empty(n_resamples, dtype=float)
    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        stats[b] = statistic(arr[idx])
    alpha = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(stats, [alpha, 1.0 - alpha])
    return float(lo), float(hi)


def bootstrap_flip_ci(
    predicted_ids: Sequence[int],
    wrong_ids: Sequence[int],
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """95% CI on the flip rate (Eq 3), resampled at the pair level."""
    preds = np.asarray(predicted_ids)
    wrongs = np.asarray(wrong_ids)
    flips = (preds != wrongs).astype(float)
    return bootstrap_ci(
        flips,
        statistic=np.mean,
        n_resamples=n_resamples,
        confidence=confidence,
        seed=seed,
    )


def bootstrap_mean_ci(
    values: Sequence[float],
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    return bootstrap_ci(
        values,
        statistic=np.mean,
        n_resamples=n_resamples,
        confidence=confidence,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# Threshold calibration from the null-control experiments
# ---------------------------------------------------------------------------
def calibrate_thresholds(
    null_fr: Sequence[float],
    null_ld: Sequence[float],
    floor_fr: float = 0.05,
    floor_ld: float = 1.0,
    n_sigma: float = 3.0,
) -> tuple[float, float]:
    """Set ``eps_fr`` / ``eps_ld`` from the empirical null noise floor.

    ``null_fr`` / ``null_ld`` are per-pair flip indicators and ``dLD`` values from
    the two null interventions (patch with a different problem's correct trace;
    patch with the run's own wrong trace).  Threshold = ``max(floor, mean + n_sigma*std)``.
    """
    fr = np.asarray(null_fr, dtype=float)
    ld = np.asarray(null_ld, dtype=float)
    eps_fr = float(floor_fr)
    eps_ld = float(floor_ld)
    if fr.size:
        eps_fr = max(float(floor_fr), float(fr.mean() + n_sigma * fr.std()))
    if ld.size:
        eps_ld = max(float(floor_ld), float(ld.mean() + n_sigma * ld.std()))
    return eps_fr, eps_ld
