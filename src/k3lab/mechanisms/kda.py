"""Single-head KDA state kernels, independently written in NumPy float64.

The state has shape [key_dim, value_dim].  Inputs are projected features rather
than hidden states: the neural projections, short convolution, output RMSNorm,
and output gate are outside this reference.  Alpha is a retention factor, NOT
the log-decay accepted by FLA.  See docs/foundation-models/01-kda.md for the
derivation and the explicit normalization/readout-scale conventions.

Public formula references:
https://arxiv.org/html/2607.24653v1#S2.SS1.SSS1
https://arxiv.org/html/2510.26692v1#S3
https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/kda/naive.py
"""

from __future__ import annotations

from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def _unit_rows(x: FloatArray) -> FloatArray:
    """Normalize nonzero rows; preserve zero rows without an arbitrary epsilon."""
    magnitude = np.max(np.abs(x), axis=-1, keepdims=True)
    scaled = np.divide(x, magnitude, out=np.zeros_like(x), where=magnitude != 0)
    norm = np.linalg.norm(scaled, axis=-1, keepdims=True)
    return np.divide(scaled, norm, out=np.zeros_like(x), where=norm != 0)


def _prepare(
    q: ArrayLike,
    k: ArrayLike,
    v: ArrayLike,
    alpha: ArrayLike,
    beta: ArrayLike,
    initial_state: ArrayLike | None,
    normalize_qk: bool,
    scale: float,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
    q, k, v, alpha, beta = [
        np.asarray(x, dtype=np.float64) for x in (q, k, v, alpha, beta)
    ]
    if q.ndim != 2 or q.shape[1] == 0:
        raise ValueError("q must have shape [T, K] with K > 0")
    if k.shape != q.shape:
        raise ValueError("k must have the same [T, K] shape as q")
    if v.ndim != 2 or v.shape[0] != q.shape[0] or v.shape[1] == 0:
        raise ValueError("v must have shape [T, V] with V > 0")
    if alpha.shape != q.shape:
        raise ValueError("alpha must have shape [T, K], one gate per key channel")
    if beta.shape != (q.shape[0],):
        raise ValueError("beta must have shape [T], one write strength per token")
    if not all(np.all(np.isfinite(x)) for x in (q, k, v, alpha, beta)):
        raise ValueError("all KDA inputs must be finite")
    if np.any((alpha < 0) | (alpha > 1)):
        raise ValueError("alpha retention factors must be in [0, 1]")
    if np.any((beta < 0) | (beta > 1)):
        raise ValueError("beta write strengths must be in [0, 1]")
    if not isinstance(normalize_qk, (bool, np.bool_)):
        raise ValueError("normalize_qk must be a boolean")
    if not np.isfinite(scale):
        raise ValueError("scale must be finite")
    state_shape = (q.shape[1], v.shape[1])
    if initial_state is None:
        state = np.zeros(state_shape, dtype=np.float64)
    else:
        state = np.array(initial_state, dtype=np.float64, copy=True)
        if state.shape != state_shape or not np.all(np.isfinite(state)):
            raise ValueError("initial_state must be finite with shape [K, V]")
    if normalize_qk:
        q, k = _unit_rows(q), _unit_rows(k)
    return q * scale, k, v, alpha, beta, state


def kda_recurrent(
    q: ArrayLike,
    k: ArrayLike,
    v: ArrayLike,
    alpha: ArrayLike,
    beta: ArrayLike,
    *,
    initial_state: ArrayLike | None = None,
    normalize_qk: bool = True,
    scale: float = 1.0,
) -> tuple[FloatArray, FloatArray]:
    """Evaluate decay -> predict -> delta write -> read for each token.

    q/k: [T,K], v: [T,V], alpha: [T,K], beta: [T].  Returns
    (outputs[T,V], final_state[K,V]); inputs are never modified.  q and k are
    L2-normalized by default.  Readout scale defaults to 1, matching the displayed
    recurrence; FLA's default scale is K**-0.5.  Boundary alpha/beta values 0 and 1
    are accepted for controlled interventions, beyond sigmoid-open intervals.
    """
    q, k, v, alpha, beta, state = _prepare(
        q, k, v, alpha, beta, initial_state, normalize_qk, scale
    )
    output = np.empty((len(q), v.shape[1]), dtype=np.float64)
    for t in range(len(q)):
        decayed = alpha[t, :, None] * state
        prediction = k[t] @ decayed
        state = decayed + np.outer(k[t], beta[t] * (v[t] - prediction))
        output[t] = q[t] @ state
    return output, state


def kda_chunkwise(
    q: ArrayLike,
    k: ArrayLike,
    v: ArrayLike,
    alpha: ArrayLike,
    beta: ArrayLike,
    *,
    chunk_size: int = 64,
    initial_state: ArrayLike | None = None,
    normalize_qk: bool = True,
    scale: float = 1.0,
) -> tuple[FloatArray, FloatArray]:
    """Solve a causal lower-triangular system inside each chunk.

    This is a readable NumPy reference, not a FlashKDA speed reproduction.
    The within-chunk computation does not call the token recurrence.  It solves
    (I+L) Z = diag(beta) (V - (Gamma*K) @ incoming_state) for innovations Z,
    computes all chunk outputs, and carries the outgoing [K,V] state forward.

    Relative decay products are formed directly, with no division by cumulative
    alpha.  This supports zero gates and avoids reciprocal overflow.  The
    [C,C,K] temporary and generic np.linalg.solve favor clarity over GPU-style
    tiling; the final chunk may be shorter than chunk_size.
    """
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, Integral) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    q, k, v, alpha, beta, state = _prepare(
        q, k, v, alpha, beta, initial_state, normalize_qk, scale
    )
    output = np.empty((len(q), v.shape[1]), dtype=np.float64)
    for start in range(0, len(q), chunk_size):
        stop = min(start + chunk_size, len(q))
        qc, kc, vc, ac, bc = [x[start:stop] for x in (q, k, v, alpha, beta)]
        size = stop - start
        prefix = np.cumprod(ac, axis=0)

        # relative[i,j] = product(alpha[j+1:i+1]); current writes do not decay.
        relative = np.zeros((size, size, k.shape[1]), dtype=np.float64)
        for j in range(size):
            relative[j, j] = 1.0
            relative[j + 1 :, j] = np.cumprod(ac[j + 1 :], axis=0)

        interactions = np.einsum("ik,ijk,jk->ij", kc, relative, kc)
        lower = np.tril(bc[:, None] * interactions, k=-1)
        system = np.eye(size, dtype=np.float64) + lower
        rhs = bc[:, None] * (vc - (prefix * kc) @ state)
        innovations = np.linalg.solve(system, rhs)

        read_weights = np.einsum("ik,ijk,jk->ij", qc, relative, kc)
        output[start:stop] = (prefix * qc) @ state + np.tril(read_weights) @ innovations
        state = prefix[-1, :, None] * state + (relative[-1] * kc).T @ innovations
    return output, state


def k3_retention(
    logits: ArrayLike, *, log_scale: float = 0.0, g_min: float = -5.0
) -> FloatArray:
    """K3's bounded-decay mapping only: alpha = exp(g_min*sigmoid(exp(A)*z)).

    This helper does not implement K3's learned projections or output gate.
    In real arithmetic alpha lies in (exp(g_min), 1); floating-point sigmoid
    saturation may attain the endpoints.  Unlike Kimi Linear's negative-softplus
    mapping, the log retention has an explicit lower bound.
    """
    z = np.asarray(logits, dtype=np.float64)
    if not np.all(np.isfinite(z)) or not np.isfinite(log_scale):
        raise ValueError("logits and log_scale must be finite")
    if not np.isfinite(g_min) or g_min >= 0:
        raise ValueError("g_min must be finite and negative")
    # Saturating at +/-inf in the scaled logit is safe for the sigmoid below.
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = z * np.exp(log_scale)
    scaled = np.where(z == 0, 0.0, scaled)
    sigmoid = np.exp(-np.logaddexp(0.0, -scaled))
    return np.asarray(np.exp(g_min * sigmoid), dtype=np.float64)


def _unit_rows_vjp(x: FloatArray, grad_y: FloatArray) -> FloatArray:
    """Exact vector-Jacobian product for row-wise L2 normalization y = x / ||x||_2."""
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    y = _unit_rows(x)
    dot = np.sum(y * grad_y, axis=-1, keepdims=True)
    return np.divide(grad_y - y * dot, norms, out=np.zeros_like(x), where=norms != 0)


def kda_recurrent_backward(
    q: ArrayLike,
    k: ArrayLike,
    v: ArrayLike,
    alpha: ArrayLike,
    beta: ArrayLike,
    grad_output: ArrayLike,
    grad_final_state: ArrayLike | None = None,
    *,
    initial_state: ArrayLike | None = None,
    normalize_qk: bool = True,
    scale: float = 1.0,
) -> dict[str, FloatArray]:
    """Exact reverse-mode VJP (BPTT) for KDA in float64.

    Propagates upstream gradients from `grad_output` [T, V] and optional
    `grad_final_state` [K, V] back to raw inputs (q, k, v, alpha, beta,
    initial_state), including through optional row-wise L2 normalization of q/k.
    """
    q_raw, k_raw = np.asarray(q, dtype=np.float64), np.asarray(k, dtype=np.float64)
    q_eff, k_eff, v_arr, alpha_arr, beta_arr, init_state = _prepare(
        q, k, v, alpha, beta, initial_state, normalize_qk, scale
    )
    t_len, k_dim = q_eff.shape
    v_dim = v_arr.shape[1]

    d_out = np.asarray(grad_output, dtype=np.float64)
    if d_out.shape != (t_len, v_dim) or not np.all(np.isfinite(d_out)):
        raise ValueError("grad_output must be finite with shape [T, V]")
    if grad_final_state is None:
        d_state = np.zeros((k_dim, v_dim), dtype=np.float64)
    else:
        d_state = np.array(grad_final_state, dtype=np.float64, copy=True)
        if d_state.shape != (k_dim, v_dim) or not np.all(np.isfinite(d_state)):
            raise ValueError("grad_final_state must be finite with shape [K, V]")

    # Forward cache of states S_0..S_T, decayed states, and errors (v_t - k_t^T D_t)
    states = np.empty((t_len + 1, k_dim, v_dim), dtype=np.float64)
    decayed_list = np.empty((t_len, k_dim, v_dim), dtype=np.float64)
    errors = np.empty((t_len, v_dim), dtype=np.float64)
    states[0] = init_state
    for t in range(t_len):
        decayed = alpha_arr[t, :, None] * states[t]
        pred = k_eff[t] @ decayed
        err = v_arr[t] - pred
        decayed_list[t] = decayed
        errors[t] = err
        states[t + 1] = decayed + np.outer(k_eff[t], beta_arr[t] * err)

    d_q_eff = np.zeros_like(q_eff)
    d_k_eff = np.zeros_like(k_eff)
    d_v = np.zeros_like(v_arr)
    d_alpha = np.zeros_like(alpha_arr)
    d_beta = np.zeros_like(beta_arr)

    for t in range(t_len - 1, -1, -1):
        # output[t] = q_eff[t] @ states[t + 1]
        d_q_eff[t] = states[t + 1] @ d_out[t]
        d_s_next = d_state + np.outer(q_eff[t], d_out[t])

        # states[t + 1] = decayed + outer(k_eff[t], beta[t] * err)
        # Let u_t = beta[t] * err
        u_t = beta_arr[t] * errors[t]
        d_decayed = d_s_next.copy()
        d_k_write = d_s_next @ u_t
        d_u = k_eff[t] @ d_s_next

        d_beta[t] = float(np.dot(d_u, errors[t]))
        d_err = beta_arr[t] * d_u
        d_v[t] = d_err
        d_pred = -d_err

        # pred = k_eff[t] @ decayed
        d_k_pred = decayed_list[t] @ d_pred
        d_decayed += np.outer(k_eff[t], d_pred)
        d_k_eff[t] = d_k_write + d_k_pred

        # decayed = alpha[t, :, None] * states[t]
        d_alpha[t] = np.sum(d_decayed * states[t], axis=-1)
        d_state = alpha_arr[t, :, None] * d_decayed

    d_q = d_q_eff * scale
    d_k = d_k_eff
    if normalize_qk:
        d_q = _unit_rows_vjp(q_raw, d_q)
        d_k = _unit_rows_vjp(k_raw, d_k)

    return {
        "q": d_q,
        "k": d_k,
        "v": d_v,
        "alpha": d_alpha,
        "beta": d_beta,
        "initial_state": d_state,
    }
