"""Unit tests for KDA/AttnRes analytic backward passes, Per-Head Muon, and MOPD."""

import numpy as np
import pytest

from k3lab.mechanisms.attnres import depth_attention, depth_attention_backward
from k3lab.mechanisms.kda import kda_chunkwise, kda_recurrent, kda_recurrent_backward
from k3lab.mechanisms.mopd import (
    compare_forward_vs_reverse_kl_unimodal,
    diagnose_policy_staleness,
    forward_kl_loss_and_grad,
    mopd_multi_domain_distillation,
    reverse_kl_loss_and_grad,
)
from k3lab.mechanisms.muon import (
    diagnose_cross_head_imbalance,
    muon_step,
    newton_schulz_orthogonalize,
    optimize_imbalanced_heads_benchmark,
    per_head_muon_step,
    svd_polar_factor,
)


def _central_diff_grad(fn, x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    grad = np.zeros_like(x, dtype=np.float64)
    it = np.nditer(x, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        xp = x.copy()
        xm = x.copy()
        xp[idx] += eps
        xm[idx] -= eps
        grad[idx] = (fn(xp) - fn(xm)) / (2.0 * eps)
        it.iternext()
    return grad


@pytest.mark.parametrize("normalize_qk", [True, False])
@pytest.mark.parametrize("scale", [1.0, 0.5])
def test_kda_analytic_backward_matches_recurrent_and_chunkwise_finite_diff(normalize_qk, scale):
    rng = np.random.default_rng(7)
    q = rng.normal(size=(9, 3))
    k = rng.normal(size=(9, 3))
    v = rng.normal(size=(9, 2))
    alpha = rng.uniform(0.6, 0.98, size=(9, 3))
    beta = rng.uniform(0.05, 0.95, size=9)
    init = rng.normal(size=(3, 2))
    g_out = rng.normal(size=(9, 2))
    g_state = rng.normal(size=(3, 2))

    grads = kda_recurrent_backward(
        q, k, v, alpha, beta, g_out, g_state,
        initial_state=init, normalize_qk=normalize_qk, scale=scale,
    )

    def loss_rec(qq, kk, vv, aa, bb, s0):
        out, st = kda_recurrent(qq, kk, vv, aa, bb, initial_state=s0, normalize_qk=normalize_qk, scale=scale)
        return float(np.sum(out * g_out) + np.sum(st * g_state))

    def loss_chunk(qq, kk, vv, aa, bb, s0):
        out, st = kda_chunkwise(qq, kk, vv, aa, bb, chunk_size=4, initial_state=s0, normalize_qk=normalize_qk, scale=scale)
        return float(np.sum(out * g_out) + np.sum(st * g_state))

    checks = [
        ("q", q, lambda x: loss_rec(x, k, v, alpha, beta, init), lambda x: loss_chunk(x, k, v, alpha, beta, init)),
        ("k", k, lambda x: loss_rec(q, x, v, alpha, beta, init), lambda x: loss_chunk(q, x, v, alpha, beta, init)),
        ("v", v, lambda x: loss_rec(q, k, x, alpha, beta, init), lambda x: loss_chunk(q, k, x, alpha, beta, init)),
        ("alpha", alpha, lambda x: loss_rec(q, k, v, x, beta, init), lambda x: loss_chunk(q, k, v, x, beta, init)),
        ("beta", beta, lambda x: loss_rec(q, k, v, alpha, x, init), lambda x: loss_chunk(q, k, v, alpha, x, init)),
        ("initial_state", init, lambda x: loss_rec(q, k, v, alpha, beta, x), lambda x: loss_chunk(q, k, v, alpha, beta, x)),
    ]
    for name, arr, fn_rec, fn_chunk in checks:
        fd_rec = _central_diff_grad(fn_rec, arr)
        fd_chunk = _central_diff_grad(fn_chunk, arr)
        assert np.max(np.abs(grads[name] - fd_rec)) < 1e-7, f"analytic vs recurrent FD mismatch on {name}"
        assert np.max(np.abs(grads[name] - fd_chunk)) < 1e-7, f"analytic vs chunkwise FD mismatch on {name}"


def test_depth_attention_analytic_backward_matches_finite_diff():
    rng = np.random.default_rng(11)
    sources = rng.normal(size=(5, 2, 4))
    query = rng.normal(size=(4,))
    g_out = rng.normal(size=(2, 4))

    d_src, d_q = depth_attention_backward(sources, query, g_out, eps=1e-8)

    def loss_fn(s, q):
        out, _ = depth_attention(s, q, eps=1e-8)
        return float(np.sum(out * g_out))

    fd_src = _central_diff_grad(lambda x: loss_fn(x, query), sources)
    fd_q = _central_diff_grad(lambda x: loss_fn(sources, x), query)
    assert np.max(np.abs(d_src - fd_src)) < 1e-7
    assert np.max(np.abs(d_q - fd_q)) < 1e-7


def test_newton_schulz_orthogonalization_and_shapes():
    rng = np.random.default_rng(3)
    for shape in [(6, 12), (12, 6), (8, 8)]:
        mat = rng.normal(size=shape)
        ns = newton_schulz_orthogonalize(mat, steps=5)
        exact = svd_polar_factor(mat)
        assert ns.shape == shape
        sv = np.linalg.svd(ns, compute_uv=False)
        # Quintic 5-step Muon iteration concentrates singular values near [0.7, 1.3]
        assert np.min(sv) > 0.55 and np.max(sv) < 1.35
        # Direction aligns closely with exact polar factor (high cosine similarity)
        cos = float(np.sum(ns * exact) / (np.linalg.norm(ns) * np.linalg.norm(exact)))
        assert cos > 0.96

    zeros = np.zeros((4, 6))
    assert np.all(newton_schulz_orthogonalize(zeros) == 0.0)


def test_per_head_muon_eliminates_cross_head_starvation():
    diag = diagnose_cross_head_imbalance(seed=0)
    assert diag.full_muon_max_over_min_ratio > 10.0
    assert diag.per_head_muon_max_over_min_ratio < 1.05

    bench = optimize_imbalanced_heads_benchmark(seed=0)
    assert bench["per_head_muon"]["worst_head_mse"] < bench["full_muon"]["worst_head_mse"] * 0.5
    assert bench["per_head_muon"]["mean_mse"] < bench["full_muon"]["mean_mse"]

    # head_axis=1 (W_O layout) must match transposed head_axis=0
    rng = np.random.default_rng(5)
    g = rng.normal(size=(16, 12))
    u0, _ = per_head_muon_step(g, num_heads=4, head_axis=0, momentum=0.0, nesterov=False)
    u1, _ = per_head_muon_step(g.T, num_heads=4, head_axis=1, momentum=0.0, nesterov=False)
    assert np.max(np.abs(u0.T - u1)) < 1e-12

    # Single head Per-Head Muon equals full-matrix Muon
    uf, _ = muon_step(g, momentum=0.9)
    up, _ = per_head_muon_step(g, num_heads=1, head_axis=0, momentum=0.9)
    assert np.max(np.abs(uf - up)) < 1e-12


def test_kl_gradients_match_finite_diff_and_mode_seeking():
    rng = np.random.default_rng(13)
    logits = rng.normal(size=7)
    teacher = rng.uniform(0.1, 1.0, size=7)
    teacher /= teacher.sum()

    _, g_f = forward_kl_loss_and_grad(logits, teacher)
    _, g_r = reverse_kl_loss_and_grad(logits, teacher)
    fd_f = _central_diff_grad(lambda z: forward_kl_loss_and_grad(z, teacher)[0], logits)
    fd_r = _central_diff_grad(lambda z: reverse_kl_loss_and_grad(z, teacher)[0], logits)
    assert np.max(np.abs(g_f - fd_f)) < 1e-7
    assert np.max(np.abs(g_r - fd_r)) < 1e-7

    comp = compare_forward_vs_reverse_kl_unimodal()
    assert comp["forward_kl_student"]["invalid_bridge_mass"] > 0.15
    assert comp["reverse_kl_student"]["invalid_bridge_mass"] < 0.01
    assert abs(comp["reverse_kl_student"]["mu"] - 2.0) < 0.25


def test_mopd_routing_and_policy_staleness():
    mopd = mopd_multi_domain_distillation()
    assert mopd["single_teacher_math_only"]["code_reverse_kl"] > 1.0
    assert mopd["routed_mopd_math_plus_code"]["math_reverse_kl"] < 0.01
    assert mopd["routed_mopd_math_plus_code"]["code_reverse_kl"] < 0.01

    fresh = diagnose_policy_staleness(per_token_logprob_drift_std=0.01, seed=0)
    stale = diagnose_policy_staleness(per_token_logprob_drift_std=0.15, seed=0)
    assert stale.ess_fraction < fresh.ess_fraction * 0.5
    assert stale.asymmetric_clip_fraction <= stale.symmetric_clip_fraction
