"""Parameterization helpers for AlphaFlow-X (clean-latent / x-prediction).

AlphaFlow-X keeps the AlphaFlow data space, backbone and loss, but changes the
semantics of the output head: instead of predicting the mean velocity ``u`` it
predicts ``z0_hat``, the latent prediction obtained by extrapolating the
interval mean velocity to ``t = 0`` (with a unit skip, the head learns the
residual ``z0_hat - z_t``).  The mean velocity that the AlphaFlow loss and
sampler operate on is recovered with

    u = (z_t - z0_pred) / clip(t, t_eps, 1)

The conversion is deliberately kept as a differentiable tensor operation: the
MeanFlow target differentiates ``u`` with respect to ``t`` via a JVP, and that
derivative must include the explicit ``1 / t`` dependence of the conversion.
"""
from __future__ import annotations

import torch

# The original AlphaFlow time distribution has support in (0, 1).  This floor
# only guards the division for very small t; it is not a change to the time
# distribution.  1e-3 is the time epsilon already used by the RecFlow/AlphaFlow
# time-sampling code (configs/loss/recflow.yaml).
DEFAULT_XPRED_T_EPS = 1e-3


def x0_pred_to_velocity(
    x_t: torch.Tensor,
    x0_pred: torch.Tensor,
    t: torch.Tensor,
    t_eps: float = DEFAULT_XPRED_T_EPS,
) -> torch.Tensor:
    """Convert a clean-latent prediction into AlphaFlow's mean velocity.

    Args:
        x_t: Noisy latent ``z_t``, shape ``[b, ...]``.
        x0_pred: Clean-latent prediction ``z0_pred``, same shape as ``x_t``.
        t: Time / noise level ``t``, broadcastable to ``x_t`` (usually
            ``[b, 1, 1, 1, 1]`` for videos).
        t_eps: Numerical floor for the denominator.  For ``t >= t_eps`` this is
            exactly ``(x_t - x0_pred) / t``; below the floor the denominator is
            held at ``t_eps`` to avoid a division by zero.

    Returns:
        The mean velocity ``u`` with the same shape as ``x_t``.

    Note:
        ``x0_pred`` is the latent prediction obtained by extrapolating the
        interval mean velocity to ``t = 0``.  For ``r = 0`` it corresponds to
        the clean-latent prediction.  For ``r > 0`` it must not be confused
        with the interval endpoint ``z_r``; the head output is not ``z_r``.
    """
    if not torch.is_tensor(t):
        t = torch.as_tensor(t, dtype=x_t.dtype, device=x_t.device)
    if t.ndim == 1 and x_t.ndim > 1:
        # ``[b]`` -> ``[b, 1, ...]``; ``_forward`` already passes the
        # broadcasted shape, but accepting a flat batch keeps the helper usable
        # from tests and from future call sites.
        t = t.reshape(len(t), *([1] * (x_t.ndim - 1)))
    denom = t.clamp(min=t_eps, max=1.0)
    return (x_t - x0_pred) / denom


def apply_cfg_to_x0(
    x0_cond: torch.Tensor,
    x0_uncond: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Apply classifier-free guidance in clean-latent space.

    ``x0 = z_t - t * u`` is affine in ``u`` and ``t`` is shared by a batch
    element, so guiding ``x0`` is equivalent to guiding the velocity.  Keeping
    the guidance in x0 space lets the AlphaFlow-X sampler use the head's direct
    clean-latent prediction for decoding.
    """
    return x0_uncond + scale * (x0_cond - x0_uncond)
