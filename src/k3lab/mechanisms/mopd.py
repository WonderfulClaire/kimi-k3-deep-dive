"""On-Policy Distillation (MOPD) and long-trajectory policy staleness references.

Self-contained NumPy float64 experiments illustrating three core post-training
mechanisms discussed in docs/foundation-models/05-posttraining.md:
1. Forward KL (mode-covering / off-policy SFT) vs Reverse KL (mode-seeking / on-policy distillation).
2. Multi-Teacher On-Policy Distillation (MOPD) with per-token reverse-KL advantage
   A_t = log p_T(a_t) - log p_S(a_t) across heterogeneous domain teachers.
3. Long-trajectory policy staleness: how KL drift between behavior policy pi_old
   and current policy pi_theta inflates importance-ratio variance, collapses
   effective sample size (ESS), and interacts with symmetric vs asymmetric clipping.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def _log_softmax(logits: FloatArray) -> FloatArray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def _softmax(logits: FloatArray) -> FloatArray:
    return np.exp(_log_softmax(logits))


def _validate_probs(probs: ArrayLike, name: str) -> FloatArray:
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 1 or p.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D distribution")
    if not np.all(np.isfinite(p)) or np.any(p < 0):
        raise ValueError(f"{name} must be finite and nonnegative")
    total = float(np.sum(p))
    if not np.isclose(total, 1.0, atol=1e-6):
        raise ValueError(f"{name} must sum to 1 (got {total})")
    return p / total


def forward_kl_loss_and_grad(
    student_logits: ArrayLike, teacher_probs: ArrayLike, *, eps: float = 1e-12
) -> tuple[float, FloatArray]:
    """Forward KL D_KL(p_T || p_S) and its exact gradient w.r.t. student_logits.

    d/dz D_KL(p_T || p_S) = p_S - p_T  (identical to cross-entropy SFT gradient).
    """
    z = np.asarray(student_logits, dtype=np.float64)
    p_t = _validate_probs(teacher_probs, "teacher_probs")
    if z.shape != p_t.shape or not np.all(np.isfinite(z)):
        raise ValueError("student_logits must be finite and match teacher_probs shape")
    log_p_s = _log_softmax(z)
    p_s = np.exp(log_p_s)
    safe_t = np.where(p_t > 0, p_t, 1.0)
    loss = float(np.sum(np.where(p_t > 0, p_t * (np.log(np.maximum(safe_t, eps)) - log_p_s), 0.0)))
    grad = p_s - p_t
    return loss, grad


def reverse_kl_loss_and_grad(
    student_logits: ArrayLike, teacher_probs: ArrayLike, *, eps: float = 1e-12
) -> tuple[float, FloatArray]:
    """Reverse KL D_KL(p_S || p_T) and its exact gradient w.r.t. student_logits.

    Using r_i = log p_S(i) - log p_T(i), the exact gradient is:
        d/dz_i D_KL(p_S || p_T) = p_S(i) * (r_i - E_{p_S}[r])
    Notice that -r_i = log p_T(i) - log p_S(i) is the exact on-policy distillation
    advantage used in REINFORCE / MOPD updates.
    """
    z = np.asarray(student_logits, dtype=np.float64)
    p_t = _validate_probs(teacher_probs, "teacher_probs")
    if z.shape != p_t.shape or not np.all(np.isfinite(z)):
        raise ValueError("student_logits must be finite and match teacher_probs shape")
    log_p_s = _log_softmax(z)
    p_s = np.exp(log_p_s)
    log_p_t = np.log(np.maximum(p_t, eps))
    diff = log_p_s - log_p_t
    kl = float(np.sum(p_s * diff))
    grad = p_s * (diff - kl)
    return kl, grad


def compare_forward_vs_reverse_kl_unimodal(
    *,
    num_steps: int = 400,
    lr: float = 0.03,
) -> dict[str, dict[str, float]]:
    """Fit a unimodal Gaussian-shaped student to a bimodal teacher over a 1D discrete grid.

    Teacher has two sharp valid modes at x=-2 and x=+2, with near-zero "invalid
    bridge" mass in the middle (-0.6 <= x <= 0.6). A unimodal student parameterized
    by (mu, log_sigma) illustrates mode-covering (Forward KL puts mass on the
    invalid bridge) vs mode-seeking (Reverse KL locks onto one valid mode).
    """
    grid = np.linspace(-4.0, 4.0, 81)
    mode_left = np.exp(-0.5 * ((grid + 2.0) / 0.35) ** 2)
    mode_right = np.exp(-0.5 * ((grid - 2.0) / 0.35) ** 2)
    teacher = 0.5 * mode_left + 0.5 * mode_right + 1e-6
    teacher /= np.sum(teacher)
    bridge_mask = np.abs(grid) <= 0.6

    def fit(objective: str) -> dict[str, float]:
        # Initialize slightly right of zero so symmetry breaks deterministically
        mu = 0.6
        log_sigma = -0.3
        for _ in range(num_steps):
            sigma = float(np.exp(log_sigma))
            logits = -0.5 * ((grid - mu) / sigma) ** 2
            if objective == "forward_kl":
                _, d_logits = forward_kl_loss_and_grad(logits, teacher)
            else:
                _, d_logits = reverse_kl_loss_and_grad(logits, teacher)
            d_mu = float(np.sum(d_logits * ((grid - mu) / (sigma**2))))
            d_log_sigma = float(np.sum(d_logits * (((grid - mu) ** 2) / (sigma**2))))
            mu -= lr * float(np.clip(d_mu, -2.0, 2.0))
            log_sigma -= lr * float(np.clip(d_log_sigma, -2.0, 2.0))
            log_sigma = float(np.clip(log_sigma, -1.5, 1.5))

        sigma = float(np.exp(log_sigma))
        probs = _softmax(-0.5 * ((grid - mu) / sigma) ** 2)
        fkl, _ = forward_kl_loss_and_grad(-0.5 * ((grid - mu) / sigma) ** 2, teacher)
        rkl, _ = reverse_kl_loss_and_grad(-0.5 * ((grid - mu) / sigma) ** 2, teacher)
        return {
            "mu": float(mu),
            "sigma": sigma,
            "invalid_bridge_mass": float(np.sum(probs[bridge_mask])),
            "forward_kl": fkl,
            "reverse_kl": rkl,
        }

    return {
        "teacher_bridge_mass": {"value": float(np.sum(teacher[bridge_mask]))},
        "forward_kl_student": fit("forward_kl"),
        "reverse_kl_student": fit("reverse_kl"),
    }


def mopd_multi_domain_distillation(
    *,
    num_steps: int = 120,
    lr: float = 0.35,
) -> dict[str, object]:
    """Compare single-domain vs Multi-Teacher On-Policy Distillation (MOPD).

    Two domains (e.g., math and coding) have disjoint target token distributions
    over a 6-token vocabulary. Distilling from only Teacher A degrades Domain B
    (catastrophic forgetting), whereas routed MOPD (each prompt supervised on-policy
    by its domain teacher via reverse KL) drives both domain KLs near zero.
    """
    teacher_math = np.array([0.65, 0.25, 0.04, 0.02, 0.02, 0.02], dtype=np.float64)
    teacher_code = np.array([0.02, 0.02, 0.02, 0.04, 0.30, 0.60], dtype=np.float64)

    # Context-conditioned tabular policy: row 0 = math prompt, row 1 = code prompt
    # Single-teacher baseline shares logits across prompts (no domain routing)
    def run_shared_single_teacher() -> dict[str, float]:
        z = np.zeros(6, dtype=np.float64)
        for _ in range(num_steps):
            _, g = reverse_kl_loss_and_grad(z, teacher_math)
            z -= lr * g
        kl_math, _ = reverse_kl_loss_and_grad(z, teacher_math)
        kl_code, _ = reverse_kl_loss_and_grad(z, teacher_code)
        return {"math_reverse_kl": kl_math, "code_reverse_kl": kl_code}

    def run_routed_mopd() -> dict[str, float]:
        z_math = np.zeros(6, dtype=np.float64)
        z_code = np.zeros(6, dtype=np.float64)
        for _ in range(num_steps):
            _, g_m = reverse_kl_loss_and_grad(z_math, teacher_math)
            _, g_c = reverse_kl_loss_and_grad(z_code, teacher_code)
            z_math -= lr * g_m
            z_code -= lr * g_c
        kl_math, _ = reverse_kl_loss_and_grad(z_math, teacher_math)
        kl_code, _ = reverse_kl_loss_and_grad(z_code, teacher_code)
        return {"math_reverse_kl": kl_math, "code_reverse_kl": kl_code}

    return {
        "single_teacher_math_only": run_shared_single_teacher(),
        "routed_mopd_math_plus_code": run_routed_mopd(),
    }


@dataclass(frozen=True)
class StalenessReport:
    """Importance-sampling health under policy-version drift."""

    mean_abs_log_ratio: float
    ratio_max: float
    ratio_std: float
    ess_fraction: float
    symmetric_clip_fraction: float
    asymmetric_clip_fraction: float


def diagnose_policy_staleness(
    *,
    num_trajectories: int = 256,
    seq_len: int = 32,
    per_token_logprob_drift_std: float = 0.05,
    clip_low: float = 0.2,
    clip_high_asymmetric: float = 0.28,
    seed: int = 0,
) -> StalenessReport:
    """Simulate token-level vs sequence-level importance ratios under async policy drift.

    When rollout workers lag behind the learner by several optimizer steps,
    per-token log-prob differences accumulate along long trajectories:
    log rho_seq = sum_t (log pi_theta(a_t) - log pi_old(a_t)).
    Even modest per-token drift causes sequence-level ESS collapse and heavy clipping.
    """
    if per_token_logprob_drift_std < 0 or not np.isfinite(per_token_logprob_drift_std):
        raise ValueError("per_token_logprob_drift_std must be nonnegative and finite")
    rng = np.random.default_rng(seed)
    # Centered negative drift reflects KL(pi_old || pi_theta) >= 0 so E_{pi_old}[rho] ~ 1
    var = per_token_logprob_drift_std**2
    token_deltas = rng.normal(loc=-0.5 * var, scale=per_token_logprob_drift_std, size=(num_trajectories, seq_len))
    seq_log_ratios = np.sum(token_deltas, axis=1)
    seq_ratios = np.exp(np.clip(seq_log_ratios, -20.0, 20.0))

    # Kish effective sample size normalized to [0, 1]
    ess = float((np.sum(seq_ratios) ** 2) / (num_trajectories * np.sum(seq_ratios**2)))
    sym_clipped = float(np.mean((seq_ratios < 1.0 - clip_low) | (seq_ratios > 1.0 + clip_low)))
    asym_clipped = float(np.mean((seq_ratios < 1.0 - clip_low) | (seq_ratios > 1.0 + clip_high_asymmetric)))

    return StalenessReport(
        mean_abs_log_ratio=float(np.mean(np.abs(seq_log_ratios))),
        ratio_max=float(np.max(seq_ratios)),
        ratio_std=float(np.std(seq_ratios)),
        ess_fraction=ess,
        symmetric_clip_fraction=sym_clipped,
        asymmetric_clip_fraction=asym_clipped,
    )
