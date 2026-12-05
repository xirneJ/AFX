"""Tests for the AlphaFlow-X clean-latent (x-prediction) parameterization.

These tests only need PyTorch; the production helper in
``src/training/xpred.py`` intentionally has no heavier dependencies so the
math can be checked without loading the full training stack.
"""
import unittest

import torch

from src.training.xpred import DEFAULT_XPRED_T_EPS, apply_cfg_to_x0, x0_pred_to_velocity


class TestX0PredToVelocity(unittest.TestCase):
    def test_round_trip(self):
        torch.manual_seed(0)
        x0 = torch.randn(2, 2, 3, 4, 5)
        v = torch.randn_like(x0)
        t = torch.tensor([0.2, 0.8]).view(2, 1, 1, 1, 1)
        x_t = x0 + t * v

        u = x0_pred_to_velocity(x_t, x0, t)  # [2, 2, 3, 4, 5]

        torch.testing.assert_close(u, v)

    def test_flat_t_is_broadcast(self):
        x0 = torch.zeros(2, 3, 4, 5, 6)
        x_t = torch.ones_like(x0)
        t = torch.tensor([0.5, 0.25])  # [b]

        u = x0_pred_to_velocity(x_t, x0, t)

        torch.testing.assert_close(u[0], torch.full_like(u[0], 2.0))
        torch.testing.assert_close(u[1], torch.full_like(u[1], 4.0))

    def test_denominator_is_clipped(self):
        x_t = torch.zeros(1, 1, 1, 1, 1)
        x0 = torch.ones_like(x_t)
        t = torch.full_like(x_t, 0.0)

        u = x0_pred_to_velocity(x_t, x0, t, t_eps=0.1)

        torch.testing.assert_close(u, torch.full_like(u, -10.0))
        self.assertGreater(DEFAULT_XPRED_T_EPS, 0.0)

    def test_jvp_includes_explicit_time_dependence(self):
        """The JVP must differentiate the division by t, not only the head.

        Toy head: z0(x, t) = x - t*v0 + 0.5*t^2*a.
        The converted velocity is u = v0 - 0.5*t*a, so du/dt = -0.5*a.  A naive
        JVP of the head alone would instead return dz0/dt = -v0 + t*a.
        """
        torch.manual_seed(0)
        v0 = torch.randn(1, 2, 3, 4, 5)
        a = torch.randn_like(v0)

        def head(x, t):
            return x - t * v0 + 0.5 * t * t * a

        def u_fn(x, t):
            return x0_pred_to_velocity(x, head(x, t), t)

        x = torch.randn_like(v0)
        t = torch.full((1, 1, 1, 1, 1), 0.4)
        tangent_x = torch.randn_like(x)
        _, du_dt = torch.autograd.functional.jvp(
            u_fn, (x, t), (tangent_x, torch.ones_like(t)), create_graph=False,
        )

        torch.testing.assert_close(du_dt, -0.5 * a)
        naive_head_derivative = -v0 + t * a
        self.assertFalse(torch.allclose(du_dt, naive_head_derivative))


class TestApplyCfgToX0(unittest.TestCase):
    def test_guidance(self):
        x0_cond = torch.tensor([1.0, 2.0])
        x0_uncond = torch.tensor([0.0, 0.0])

        out = apply_cfg_to_x0(x0_cond, x0_uncond, scale=3.0)

        torch.testing.assert_close(out, torch.tensor([3.0, 6.0]))

    def test_scale_one_is_conditional(self):
        x0_cond = torch.randn(4)
        x0_uncond = torch.randn(4)

        out = apply_cfg_to_x0(x0_cond, x0_uncond, scale=1.0)

        torch.testing.assert_close(out, x0_cond)


if __name__ == "__main__":
    unittest.main()
