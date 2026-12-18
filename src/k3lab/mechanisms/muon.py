"""Per-Head Muon and Newton-Schulz orthogonalization references in NumPy float64.

Implements the quintic Newton-Schulz polar-factor iteration used in Muon /
Moonlight / Kimi K2–K3 and isolates the mathematical difference between
full-matrix Muon and Per-Head Muon under cross-head gradient scale imbalance.

References:
- Keller Jordan et al., Muon optimizer (Newton-Schulz coefficients a=3.4445, b=-4.7750, c=2.0315)
- Moonshot AI, Moonlight (2025): RMS-matched Muon scaling
- Moonshot AI, Kimi K3 technical documentation: Per-Head Muon for attention projections
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]

DEFAULT_NS_COEFFS: tuple[float, float, float] = (3.4445, -4.7750, 2.0315)


def _as_finite_2d(x: ArrayLike, name: str) -> FloatArray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 2D matrix")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def svd_polar_factor(matrix: ArrayLike, *, eps: float = 1e-12) -> FloatArray:
    """Exact orthogonal polar factor U @ V^T via thin SVD (reference target)."""
    g = _as_finite_2d(matrix, "matrix")
    if eps <= 0 or not np.isfinite(eps):
        raise ValueError("eps must be positive and finite")
    if np.linalg.norm(g) <= eps:
        return np.zeros_like(g)
    u, s, vt = np.linalg.svd(g, full_matrices=False)
    mask = s > eps * max(1.0, float(s[0]))
    return (u[:, mask] @ vt[mask, :]).astype(np.float64)


def newton_schulz_orthogonalize(
    matrix: ArrayLike,
    *,
    steps: int = 5,
    coeffs: tuple[float, float, float] = DEFAULT_NS_COEFFS,
    eps: float = 1e-7,
) -> FloatArray:
    """Approximate the orthogonal polar factor via quintic Newton-Schulz steps.

    Transposes tall matrices so the Gram matrix A = X @ X^T stays as small as
    possible: min(m, n) x min(m, n). Returns zeros for a zero input matrix.
    """
    g = _as_finite_2d(matrix, "matrix")
    if isinstance(steps, bool) or not isinstance(steps, Integral) or steps < 1:
        raise ValueError("steps must be a positive integer")
    if len(coeffs) != 3 or not all(np.isfinite(c) for c in coeffs):
        raise ValueError("coeffs must be three finite floats (a, b, c)")
    if eps <= 0 or not np.isfinite(eps):
        raise ValueError("eps must be positive and finite")

    norm = float(np.linalg.norm(g))
    if norm == 0.0:
        return np.zeros_like(g)

    transposed = g.shape[0] > g.shape[1]
    x = g.T.copy() if transposed else g.copy()
    x /= norm + eps

    a, b, c = (float(v) for v in coeffs)
    for _ in range(steps):
        gram = x @ x.T
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x

    return x.T if transposed else x


def rms_scale_factor(shape: tuple[int, int]) -> float:
    """Moonlight-style RMS matching factor: 0.2 * sqrt(max(rows, cols))."""
    rows, cols = shape
    return 0.2 * float(np.sqrt(max(rows, cols)))


def muon_step(
    grad: ArrayLike,
    velocity: ArrayLike | None = None,
    *,
    momentum: float = 0.95,
    nesterov: bool = True,
    steps: int = 5,
    match_rms: bool = True,
    eps: float = 1e-7,
) -> tuple[FloatArray, FloatArray]:
    """Compute one full-matrix Muon update direction and updated momentum buffer."""
    g = _as_finite_2d(grad, "grad")
    if not (0.0 <= momentum < 1.0):
        raise ValueError("momentum must lie in [0, 1)")
    if velocity is None:
        buf = np.zeros_like(g)
    else:
        buf = _as_finite_2d(velocity, "velocity").copy()
        if buf.shape != g.shape:
            raise ValueError("velocity must match grad shape")

    buf = momentum * buf + g
    precond_in = g + momentum * buf if nesterov else buf
    orth = newton_schulz_orthogonalize(precond_in, steps=steps, eps=eps)
    if match_rms:
        orth = orth * rms_scale_factor(g.shape)
    return orth, buf


def per_head_muon_step(
    grad: ArrayLike,
    velocity: ArrayLike | None = None,
    *,
    num_heads: int,
    head_axis: int = 0,
    momentum: float = 0.95,
    nesterov: bool = True,
    steps: int = 5,
    match_rms: bool = True,
    eps: float = 1e-7,
) -> tuple[FloatArray, FloatArray]:
    """Apply Muon orthogonalization independently to each attention head slice.

    When combined projection weights pack H heads along `head_axis`
    (e.g., W_Q / W_K / W_V with shape [H * d_h, d_model] for head_axis=0 or
    W_O with shape [d_model, H * d_h] for head_axis=1), full-matrix Muon divides
    by one global Frobenius norm, starving low-norm heads. Per-Head Muon
    normalizes and orthogonalizes each [d_h, d_model] slice independently.
    """
    g = _as_finite_2d(grad, "grad")
    if isinstance(num_heads, bool) or not isinstance(num_heads, Integral) or num_heads < 1:
        raise ValueError("num_heads must be a positive integer")
    if head_axis not in (0, 1):
        raise ValueError("head_axis must be 0 or 1")
    if g.shape[head_axis] % num_heads != 0:
        raise ValueError(f"axis {head_axis} size {g.shape[head_axis]} is not divisible by num_heads={num_heads}")
    if velocity is None:
        buf = np.zeros_like(g)
    else:
        buf = _as_finite_2d(velocity, "velocity").copy()
        if buf.shape != g.shape:
            raise ValueError("velocity must match grad shape")

    g_slices = np.split(g, num_heads, axis=head_axis)
    v_slices = np.split(buf, num_heads, axis=head_axis)
    out_slices: list[FloatArray] = []
    new_v_slices: list[FloatArray] = []
    for gs, vs in zip(g_slices, v_slices):
        upd, new_v = muon_step(
            gs,
            vs,
            momentum=momentum,
            nesterov=nesterov,
            steps=steps,
            match_rms=match_rms,
            eps=eps,
        )
        out_slices.append(upd)
        new_v_slices.append(new_v)
    return np.concatenate(out_slices, axis=head_axis), np.concatenate(new_v_slices, axis=head_axis)


@dataclass(frozen=True)
class HeadBalanceDiagnostics:
    """Quantitative comparison of update scale across imbalanced attention heads."""

    raw_head_grad_norms: list[float]
    full_muon_head_update_norms: list[float]
    per_head_muon_update_norms: list[float]
    full_muon_max_over_min_ratio: float
    per_head_muon_max_over_min_ratio: float


def diagnose_cross_head_imbalance(
    *,
    num_heads: int = 4,
    head_dim: int = 8,
    model_dim: int = 16,
    head_scales: tuple[float, ...] = (100.0, 10.0, 1.0, 0.1),
    seed: int = 0,
    steps: int = 5,
) -> HeadBalanceDiagnostics:
    """Measure how full-matrix vs Per-Head Muon handles 1000:1 cross-head scale gaps."""
    if len(head_scales) != num_heads:
        raise ValueError("head_scales length must equal num_heads")
    rng = np.random.default_rng(seed)
    slices = [rng.normal(size=(head_dim, model_dim)) * s for s in head_scales]
    combined = np.concatenate(slices, axis=0)

    full_upd, _ = muon_step(combined, momentum=0.0, nesterov=False, steps=steps, match_rms=True)
    ph_upd, _ = per_head_muon_step(
        combined,
        num_heads=num_heads,
        head_axis=0,
        momentum=0.0,
        nesterov=False,
        steps=steps,
        match_rms=True,
    )

    raw_norms = [float(np.linalg.norm(s)) for s in slices]
    full_norms = [float(np.linalg.norm(s)) for s in np.split(full_upd, num_heads, axis=0)]
    ph_norms = [float(np.linalg.norm(s)) for s in np.split(ph_upd, num_heads, axis=0)]

    return HeadBalanceDiagnostics(
        raw_head_grad_norms=raw_norms,
        full_muon_head_update_norms=full_norms,
        per_head_muon_update_norms=ph_norms,
        full_muon_max_over_min_ratio=max(full_norms) / min(full_norms),
        per_head_muon_max_over_min_ratio=max(ph_norms) / min(ph_norms),
    )


def optimize_imbalanced_heads_benchmark(
    *,
    num_heads: int = 4,
    head_dim: int = 6,
    model_dim: int = 12,
    head_curvatures: tuple[float, ...] = (50.0, 10.0, 1.0, 0.2),
    num_steps: int = 40,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """Deterministic multi-head quadratic minimization comparing AdamW, Muon, and Per-Head Muon.

    Minimizes sum_h 0.5 * c_h * ||W_h - W_h*||_F^2 where different heads have
    widely different curvature scales c_h. Tracks total parameter MSE and worst-head MSE.
    This is a controlled synthetic diagnostic, not an LLM pretraining benchmark.
    """
    if len(head_curvatures) != num_heads:
        raise ValueError("head_curvatures length must equal num_heads")
    rng = np.random.default_rng(seed)
    target = rng.normal(size=(num_heads * head_dim, model_dim))
    init = np.zeros_like(target)
    curv = np.repeat(np.asarray(head_curvatures, dtype=np.float64), head_dim)[:, None]

    def metrics(w: FloatArray) -> dict[str, float]:
        diffs = np.split(w - target, num_heads, axis=0)
        head_mse = [float(np.mean(d**2)) for d in diffs]
        return {
            "mean_mse": float(np.mean(head_mse)),
            "worst_head_mse": max(head_mse),
            "best_head_mse": min(head_mse),
        }

    # 1. AdamW (lr tuned for stability on unit-scale target)
    w_adam = init.copy()
    m_adam = np.zeros_like(init)
    v_adam = np.zeros_like(init)
    lr_adam = 0.08
    for t in range(1, num_steps + 1):
        g = curv * (w_adam - target)
        m_adam = 0.9 * m_adam + 0.1 * g
        v_adam = 0.999 * v_adam + 0.001 * (g * g)
        m_hat = m_adam / (1.0 - 0.9**t)
        v_hat = v_adam / (1.0 - 0.999**t)
        w_adam -= lr_adam * m_hat / (np.sqrt(v_hat) + 1e-8)

    # 2. Full-matrix Muon
    w_muon = init.copy()
    buf_muon = np.zeros_like(init)
    lr_muon = 0.08
    for _ in range(num_steps):
        g = curv * (w_muon - target)
        upd, buf_muon = muon_step(g, buf_muon, momentum=0.85, nesterov=True, steps=5, match_rms=True)
        w_muon -= lr_muon * upd

    # 3. Per-Head Muon
    w_ph = init.copy()
    buf_ph = np.zeros_like(init)
    lr_ph = 0.08
    for _ in range(num_steps):
        g = curv * (w_ph - target)
        upd, buf_ph = per_head_muon_step(
            g, buf_ph, num_heads=num_heads, head_axis=0, momentum=0.85, nesterov=True, steps=5, match_rms=True
        )
        w_ph -= lr_ph * upd

    return {
        "initial": metrics(init),
        "adamw": metrics(w_adam),
        "full_muon": metrics(w_muon),
        "per_head_muon": metrics(w_ph),
    }
