"""Sampler and LatentDiffusion layout tests for AlphaFlow-X.

These tests exercise the inference-side behaviour without changing
``reverse_recflow_step``'s algorithm:

1. AlphaFlow-X: the denoised output is the direct ``x0_pred``.
2. AlphaFlow: there is no ``x0_pred``, so ``x_denoised = x_t - t*u``.
3. The Euler state update always uses the converted velocity.
4. Consistency sampling uses the denoised output (direct x0 for AlphaFlow-X,
   the velocity-derived x0 for AlphaFlow) and the consistency formula.
5. LatentDiffusion breaks the input latent, receives ``x0_pred`` in the broken
   layout, and unbreaks it back to the public latent layout.
"""
import unittest

import einops
import torch

from src.structs import EasyDict
from src.training.xpred import apply_cfg_to_x0, x0_pred_to_velocity


class _FakeNet:
    """Minimal network returning a fixed velocity and optional x0 prediction."""

    def __init__(self, velocity, x0_pred=None):
        self.velocity = velocity
        self.x0_pred = x0_pred
        self.num_calls = 0

    def __call__(self, x, sigma=None, **kwargs):
        self.num_calls += 1
        extra = EasyDict()
        if self.x0_pred is not None:
            extra['x0_pred'] = self.x0_pred
        return self.velocity, extra


class _CfgFakeNet:
    """Fake net with distinct conditional and unconditional outputs."""

    def __init__(self, velocity_cond, x0_cond, velocity_uncond, x0_uncond):
        self.velocity_cond = velocity_cond
        self.velocity_uncond = velocity_uncond
        self.x0_cond = x0_cond
        self.x0_uncond = x0_uncond
        self.num_calls = 0

    def __call__(self, x, sigma=None, force_label_dropout=False, **kwargs):
        self.num_calls += 1
        if force_label_dropout:
            return self.velocity_uncond, EasyDict(x0_pred=self.x0_uncond)
        return self.velocity_cond, EasyDict(x0_pred=self.x0_cond)


def _sampling_cfg(enable_consistency_sampling: bool, cfg_scale: float = 1.0) -> EasyDict:
    return EasyDict(
        name='recflow',
        enable_consistency_sampling=enable_consistency_sampling,
        enable_trajectory_sampling=True,
        cfg=EasyDict(scale=cfg_scale, t_min=0.0, t_max=1.0),
    )


class TestReverseRecflowStep(unittest.TestCase):
    def _inputs(self):
        torch.manual_seed(0)
        x_cur = torch.randn(2, 3, 4, 5, 6, dtype=torch.float64)
        t_cur = torch.full((2, 1, 1, 1, 1), 0.5, dtype=torch.float64)
        t_next = torch.full((2, 1, 1, 1, 1), 0.25, dtype=torch.float64)
        t_eps = 1e-3
        return x_cur, t_cur, t_next, t_eps

    def _xpred_velocity(self, x_cur, x0_pred, t_cur, t_eps):
        return x0_pred_to_velocity(x_cur, x0_pred, t_cur, t_eps=t_eps)

    def test_xpred_denoised_uses_direct_x0(self):
        from src.inference import reverse_recflow_step

        x_cur, t_cur, t_next, t_eps = self._inputs()
        x0_pred = torch.randn_like(x_cur)
        velocity = self._xpred_velocity(x_cur, x0_pred, t_cur, t_eps)

        x_next, x_denoised, _ = reverse_recflow_step(
            net=_FakeNet(velocity, x0_pred),
            sampling_cfg=_sampling_cfg(enable_consistency_sampling=False),
            x_cur=x_cur,
            t_cur=t_cur,
            t_next=t_next,
            dtype=torch.float64,
        )

        torch.testing.assert_close(x_denoised, x0_pred)
        torch.testing.assert_close(x_next, x_cur - (t_cur - t_next) * velocity)

    def test_original_denoised_uses_velocity(self):
        from src.inference import reverse_recflow_step

        x_cur, t_cur, t_next, _ = self._inputs()
        velocity = torch.randn_like(x_cur)

        x_next, x_denoised, _ = reverse_recflow_step(
            net=_FakeNet(velocity),
            sampling_cfg=_sampling_cfg(enable_consistency_sampling=False),
            x_cur=x_cur,
            t_cur=t_cur,
            t_next=t_next,
            dtype=torch.float64,
        )

        expected_denoised = x_cur - t_cur * velocity
        torch.testing.assert_close(x_denoised, expected_denoised)
        torch.testing.assert_close(x_next, x_cur - (t_cur - t_next) * velocity)

    def test_multistep_euler_uses_converted_velocity(self):
        """Non-consistency path: the Euler update uses the converted velocity.

        The consistency path is tested separately; by design it uses the
        consistency update ``(1-t_next)*x_denoised + t_next*noise`` rather than
        an Euler step.
        """
        from src.inference import reverse_recflow_step

        x_cur, t_cur, t_next, t_eps = self._inputs()
        x0_pred = torch.randn_like(x_cur)
        velocity = self._xpred_velocity(x_cur, x0_pred, t_cur, t_eps)

        x_next, _, _ = reverse_recflow_step(
            net=_FakeNet(velocity, x0_pred),
            sampling_cfg=_sampling_cfg(enable_consistency_sampling=False),
            x_cur=x_cur,
            t_cur=t_cur,
            t_next=t_next,
            dtype=torch.float64,
        )

        torch.testing.assert_close(x_next, x_cur - (t_cur - t_next) * velocity)

    def test_cfg_guides_both_velocity_and_x0(self):
        """Conditional/unconditional x0_pred retrieval and CFG are consistent."""
        from src.inference import reverse_recflow_step

        x_cur, t_cur, t_next, t_eps = self._inputs()
        x0_cond = torch.randn_like(x_cur)
        x0_uncond = torch.randn_like(x_cur)
        denom = t_cur.clamp(min=t_eps, max=1.0)
        velocity_cond = (x_cur - x0_cond) / denom
        velocity_uncond = (x_cur - x0_uncond) / denom
        scale = 3.0
        net = _CfgFakeNet(velocity_cond, x0_cond, velocity_uncond, x0_uncond)

        x_next, x_denoised, _ = reverse_recflow_step(
            net=net,
            sampling_cfg=_sampling_cfg(
                enable_consistency_sampling=False, cfg_scale=scale,
            ),
            x_cur=x_cur,
            t_cur=t_cur,
            t_next=t_next,
            dtype=torch.float64,
            cond=EasyDict(label=torch.zeros(2, 1)),
        )

        expected_velocity = velocity_uncond + scale * (velocity_cond - velocity_uncond)
        expected_x0 = apply_cfg_to_x0(x0_cond, x0_uncond, scale)

        self.assertEqual(net.num_calls, 2)
        torch.testing.assert_close(x_denoised, expected_x0)
        torch.testing.assert_close(x_next, x_cur - (t_cur - t_next) * expected_velocity)

    def test_consistency_xpred_uses_direct_x0(self):
        from src.inference import reverse_recflow_step

        x_cur, t_cur, t_next, t_eps = self._inputs()
        x0_pred = torch.randn_like(x_cur)
        velocity = self._xpred_velocity(x_cur, x0_pred, t_cur, t_eps)
        noise = torch.randn_like(x_cur)

        x_next, x_denoised, _ = reverse_recflow_step(
            net=_FakeNet(velocity, x0_pred),
            sampling_cfg=_sampling_cfg(enable_consistency_sampling=True),
            x_cur=x_cur,
            t_cur=t_cur,
            t_next=t_next,
            dtype=torch.float64,
            randn_like=lambda _: noise,
        )

        torch.testing.assert_close(x_denoised, x0_pred)
        torch.testing.assert_close(x_next, (1 - t_next) * x0_pred + t_next * noise)

    def test_consistency_original_uses_velocity_denoised(self):
        from src.inference import reverse_recflow_step

        x_cur, t_cur, t_next, _ = self._inputs()
        velocity = torch.randn_like(x_cur)
        noise = torch.randn_like(x_cur)

        x_next, x_denoised, _ = reverse_recflow_step(
            net=_FakeNet(velocity),
            sampling_cfg=_sampling_cfg(enable_consistency_sampling=True),
            x_cur=x_cur,
            t_cur=t_cur,
            t_next=t_next,
            dtype=torch.float64,
            randn_like=lambda _: noise,
        )

        expected_denoised = x_cur - t_cur * velocity
        torch.testing.assert_close(x_denoised, expected_denoised)
        torch.testing.assert_close(
            x_next, (1 - t_next) * expected_denoised + t_next * noise,
        )


class TestDiffusionJvp(unittest.TestCase):
    def test_forward_jvp_differentiates_converted_velocity(self):
        """JVP through Diffusion._forward includes the z0->u denominator."""
        from src.training.networks import LatentDiffusion

        class _FakeJvpModel:
            def __init__(self, v0, a):
                self.v0 = v0
                self.a = a

            def __call__(self, x, noise_labels=None, cond=None, **kwargs):
                # z0 = x + F, with F = -t*v0 + 0.5*t^2*a.
                t = noise_labels
                return -t * self.v0 + 0.5 * t * t * self.a, EasyDict()

        torch.manual_seed(0)
        x = torch.randn(2, 3, 4, 5, 6)
        v0 = torch.randn_like(x)
        a = torch.randn_like(x)
        t = torch.full((2,), 0.5)
        tangent_x = torch.randn_like(x)
        tangent_t = torch.ones_like(t)

        ldm = object.__new__(LatentDiffusion)
        torch.nn.Module.__init__(ldm)
        ldm.cfg = EasyDict(
            precond='alphaflow_x',
            xpred_t_eps=1e-3,
            latent_channel_break=None,
            act_dtype='float32',
            autocast=False,
            reparam_recflow_from_xpred=False,
            is_autoencoder=False,
            sampling=EasyDict(sigma_min=0.0),
        )
        ldm.model = _FakeJvpModel(v0, a)
        ldm.logvar_net = None
        ldm.input_resolution = (3, 4, 5)
        ldm.in_channels = 3
        ldm.out_channels = 3

        def u_fn(xx, tt):
            return ldm._forward(xx, sigma=tt, cond=None, return_extra_output=False)

        _, du_dt = torch.autograd.functional.jvp(
            u_fn, (x, t), (tangent_x, tangent_t), create_graph=False,
        )

        # u = -F/t = v0 - 0.5*t*a, so du/dt = -0.5*a.
        torch.testing.assert_close(du_dt, -0.5 * a)


class TestLatentDiffusionLayout(unittest.TestCase):
    def test_x0_pred_is_unbroken_to_public_latent_layout(self):
        from src.training.networks import LatentDiffusion

        class _FakeResidualModel:
            def __init__(self):
                self.seen_shape = None

            def __call__(self, x, noise_labels=None, cond=None, **kwargs):
                self.seen_shape = tuple(x.shape)
                return 0.5 * x + 1.0, EasyDict()

        # Bypass LatentDiffusion.__init__ (it loads a VAE checkpoint);
        # _forward only needs cfg, model, and logvar_net.
        ldm = object.__new__(LatentDiffusion)
        torch.nn.Module.__init__(ldm)
        ldm.cfg = EasyDict(
            precond='alphaflow_x',
            xpred_t_eps=1e-3,
            latent_channel_break=(1, 2, 2),
            act_dtype='float32',
            autocast=False,
            reparam_recflow_from_xpred=False,
            is_autoencoder=False,
            sampling=EasyDict(sigma_min=0.0),
        )
        ldm.model = _FakeResidualModel()
        ldm.logvar_net = None
        ldm.input_resolution = (3, 6, 8)
        ldm.in_channels = 4
        ldm.out_channels = 4

        x = torch.randn(2, 3, 4, 6, 8)  # [b, t, c, h, w]
        sigma = torch.full((2,), 0.5)  # [b]
        velocity, extra = ldm._forward(
            x, sigma=sigma, cond=None, return_extra_output=True,
        )

        broken_x = ldm.maybe_break_latents(x)  # [b, t*ct, c, h*ch, w*cw]
        expected_broken_x = einops.rearrange(
            x,
            'b t (c ct ch cw) h w -> b (t ct) c (h ch) (w cw)',
            ct=1, ch=2, cw=2,
        )
        torch.testing.assert_close(broken_x, expected_broken_x)
        torch.testing.assert_close(ldm.maybe_unbreak_latents(broken_x), x)

        expected_broken_x0 = expected_broken_x + (0.5 * expected_broken_x + 1.0)  # c_skip=1, c_out=1
        expected_x0 = einops.rearrange(
            expected_broken_x0,
            'b (t ct) c (h ch) (w cw) -> b t (c ct ch cw) h w',
            ct=1, ch=2, cw=2,
        )

        # 1. The input latent reaches the network in the broken layout.
        self.assertEqual(ldm.model.seen_shape, tuple(expected_broken_x.shape))
        # 2/3. x0_pred is unbroken back to the original latent layout.
        self.assertEqual(extra['x0_pred'].shape, x.shape)
        torch.testing.assert_close(extra['x0_pred'], expected_x0)
        # 4. It has the same shape as the denoised output (which is also unbroken).
        self.assertEqual(extra['x0_pred'].shape, velocity.shape)


if __name__ == "__main__":
    unittest.main()
