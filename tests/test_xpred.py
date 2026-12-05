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

    # ------------------------------------------------------------------
    # JVP tests around clip(t, t_eps, 1).  The toy head is
    #     z0(x, t) = x - t*v0 + 0.5*t^2*a
    # so N(t) = x - z0 = t*v0 - 0.5*t^2*a and u = N / D(t), with
    # D(t) = clamp(t, t_eps, 1).  The x tangent cancels exactly; the tests
    # below exercise the three clamp regions.
    # ------------------------------------------------------------------

    @staticmethod
    def _toy_head(x, t, v0, a):
        return x - t * v0 + 0.5 * t * t * a

    @classmethod
    def _toy_u(cls, x, t, v0, a, t_eps):
        return x0_pred_to_velocity(x, cls._toy_head(x, t, v0, a), t, t_eps=t_eps)

    @classmethod
    def _toy_jvp(cls, x, t, v0, a, t_eps):
        tangent_x = torch.randn_like(x)
        _, du_dt = torch.autograd.functional.jvp(
            lambda xx, tt: cls._toy_u(xx, tt, v0, a, t_eps),
            (x, t),
            (tangent_x, torch.ones_like(t)),
            create_graph=False,
        )
        return du_dt

    def _toy_inputs(self, t_val, t_eps=0.1):
        torch.manual_seed(0)
        x = torch.randn(1, 2, 3, 4, 5)
        v0 = torch.randn_like(x)
        a = torch.randn_like(x)
        t = torch.full((1, 1, 1, 1, 1), float(t_val))
        return x, t, v0, a, t_eps

    def test_jvp_below_clamp(self):
        """t < t_eps: D(t) is constant, so the denominator derivative is zero.

        The numerator still depends on t through z0, hence
        du/dt = (v0 - t*a) / t_eps, not the unclamped -0.5*a.
        """
        t_eps = 0.1
        x, t, v0, a, t_eps = self._toy_inputs(t_val=0.5 * t_eps, t_eps=t_eps)

        du_dt = self._toy_jvp(x, t, v0, a, t_eps)

        expected = (v0 - t * a) / t_eps
        torch.testing.assert_close(du_dt, expected)
        self.assertFalse(torch.allclose(du_dt, -0.5 * a))

    def test_jvp_at_clamp_boundary(self):
        """t == t_eps: verify the actual clamp derivative used by autograd.

        PyTorch's clamp uses inclusive bounds, so its derivative at the lower
        boundary is 1 on current releases.  The test records the observed
        one-sided derivative instead of hard-coding it, then checks that the
        conversion's JVP obeys the quotient rule with that derivative.
        """
        t_eps = 0.1
        x, t, v0, a, t_eps = self._toy_inputs(t_val=t_eps, t_eps=t_eps)

        _, d_denom_dt = torch.autograd.functional.jvp(
            lambda tt: tt.clamp(min=t_eps, max=1.0),
            (t,),
            (torch.ones_like(t),),
            create_graph=False,
        )
        d_denom_dt_value = float(d_denom_dt)
        self.assertGreaterEqual(d_denom_dt_value, 0.0)
        self.assertLessEqual(d_denom_dt_value, 1.0)

        du_dt = self._toy_jvp(x, t, v0, a, t_eps)
        denom = t.clamp(min=t_eps, max=1.0)
        numerator = t * v0 - 0.5 * t * t * a
        d_numerator_dt = v0 - t * a
        expected = (d_numerator_dt * denom - numerator * d_denom_dt) / (denom ** 2)
        torch.testing.assert_close(du_dt, expected)

        if d_denom_dt_value == 1.0:
            torch.testing.assert_close(du_dt, -0.5 * a)
        elif d_denom_dt_value == 0.0:
            torch.testing.assert_close(du_dt, (v0 - t * a) / t_eps)

    def test_jvp_includes_explicit_time_dependence(self):
        """The original t=0.4 case: JVP must differentiate the division by t.

        A naive JVP of the head alone would return dz0/dt = -v0 + t*a; the
        converted velocity instead gives du/dt = -0.5*a.
        """
        t_eps = 0.1
        x, t, v0, a, t_eps = self._toy_inputs(t_val=0.4, t_eps=t_eps)

        du_dt = self._toy_jvp(x, t, v0, a, t_eps)

        torch.testing.assert_close(du_dt, -0.5 * a)
        naive_head_derivative = -v0 + t * a
        self.assertFalse(torch.allclose(du_dt, naive_head_derivative))

    def test_jvp_above_clamp(self):
        """t > t_eps: the explicit denominator term is present (another t)."""
        t_eps = 0.1
        x, t, v0, a, t_eps = self._toy_inputs(t_val=0.7, t_eps=t_eps)

        du_dt = self._toy_jvp(x, t, v0, a, t_eps)

        torch.testing.assert_close(du_dt, -0.5 * a)
        self.assertFalse(torch.allclose(du_dt, -v0 + t * a))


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


class TestCfgEquivalence(unittest.TestCase):
    """CFG in velocity space and CFG in x0 space must agree.

    Method A:
        u_cfg = u_uncond + s*(u_cond - u_uncond)
        x0_from_velocity_cfg = x_t - D(t)*u_cfg
    Method B:
        x0_cfg = x0_uncond + s*(x0_cond - x0_uncond)

    The test uses the actual D(t) = clamp(t, t_eps, 1), so it also covers
    the clipped region where D(t) != t.
    """

    def _assert_equivalence(self, t_val, scale, t_eps=0.1):
        torch.manual_seed(0)
        x_t = torch.randn(2, 3, 4, 5, 6)
        x0_cond = torch.randn_like(x_t)
        x0_uncond = torch.randn_like(x_t)
        t = torch.full((2, 1, 1, 1, 1), float(t_val))

        u_cond = x0_pred_to_velocity(x_t, x0_cond, t, t_eps=t_eps)
        u_uncond = x0_pred_to_velocity(x_t, x0_uncond, t, t_eps=t_eps)

        u_cfg = u_uncond + scale * (u_cond - u_uncond)
        denom = t.clamp(min=t_eps, max=1.0)
        x0_from_velocity_cfg = x_t - denom * u_cfg

        x0_cfg = apply_cfg_to_x0(x0_cond, x0_uncond, scale)

        torch.testing.assert_close(x0_from_velocity_cfg, x0_cfg)

    def test_cfg_equivalence_above_eps(self):
        for scale in (1.0, 3.0):
            with self.subTest(scale=scale):
                self._assert_equivalence(t_val=0.5, scale=scale)

    def test_cfg_equivalence_below_eps(self):
        for scale in (1.0, 3.0):
            with self.subTest(scale=scale):
                self._assert_equivalence(t_val=0.05, scale=scale)

    def test_cfg_equivalence_at_eps(self):
        for scale in (1.0, 3.0):
            with self.subTest(scale=scale):
                self._assert_equivalence(t_val=0.1, scale=scale)


if __name__ == "__main__":
    unittest.main()
