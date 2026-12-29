import unittest

import torch

from model import RAW_DIM, ResidualTrajectoryModel


class SamplingTest(unittest.TestCase):
    def test_zero_temperature_preserves_bounded_landing_mean(self):
        net = ResidualTrajectoryModel().eval()
        with torch.no_grad():
            net.landing.weight.zero_()
            net.landing.bias.copy_(torch.tensor([3., 4., 0., 0., 0.]))
        x = torch.zeros(1, 5, RAW_DIM)
        x[..., :3] = torch.tensor([32., 32., 500.])
        x[:, 2, 0] = 12.
        opts = dict(note_indices=[[7, 15]], mode_strength=1.)
        a = net.generate(x, seed=1, temperature=0., **opts)
        b = net.generate(x, seed=2, temperature=0., landing_strength=0., **opts)
        torch.testing.assert_close(a, b)
        expected = torch.tensor([.48, .64]) * 32
        torch.testing.assert_close(a[0, [1, 3], 3], expected.expand(2, 2))
        c = net.generate(x, seed=3, temperature=.15, landing_strength=0., **opts)
        torch.testing.assert_close(c[0, [1, 3], 3], expected.expand(2, 2))

    def test_compact_buzz_preserves_endpoints_and_removes_oscillation(self):
        from model import smooth_sliders

        x = torch.zeros(1, 29, RAW_DIM)
        x[..., :2] = torch.tensor([22., 36.])
        x[0, 1:, 27:30] = torch.tensor([1., .616, 14.])
        x[0, 1:, 30] = torch.arange(28) / 28
        x[0, 1:, 31] = torch.arange(1, 29) / 28
        x[0, 1:, 61] = 1.28
        path = torch.zeros(1, 29, 4, 2)
        body = path.view(-1, 2)[3:]
        body[:, 0] = 8 * torch.sin(torch.arange(len(body)) * torch.pi / 8)
        body[-1] = torch.tensor([-30., -25.])
        endpoints = body[[0, -1]].clone()
        smooth_sliders(path, x, None)
        torch.testing.assert_close(body[[0, -1]], endpoints)
        self.assertLess(body[24:-24].abs().max().item(), .01)

    def test_retime_only_uninterrupted_jumps(self):
        from motion import retime_jumps

        t = torch.arange(1, 25, dtype=torch.float64) * 8
        q = torch.stack((t, torch.zeros_like(t)), -1).float()
        features = torch.zeros(6, RAW_DIM)
        features[:, 1] = 32
        heads = torch.tensor([3, 19])
        path = q.clone()
        retime_jumps(path, q, t, features, heads)
        torch.testing.assert_close(path[heads], q[heads])
        self.assertTrue((path[:, 0].diff() > 0).all())
        self.assertLess(path[4, 0] - path[3, 0], 5.)
        self.assertLess(path[19, 0] - path[18, 0], 5.)
        features[2, 27] = 1
        path = q.clone()
        retime_jumps(path, q, t, features, heads)
        torch.testing.assert_close(path, q)

    def test_wide_slider_preserves_small_errors_and_releases_before_next_hit(self):
        from motion import guide_sliders

        features = torch.zeros(6, RAW_DIM)
        features[:, 1] = 32
        features[1:4, 27:30] = torch.tensor([1., .096, 1.])
        features[1:4, 30] = torch.arange(3) / 3
        features[1:4, 31] = torch.arange(1, 4) / 3
        features[1:4, 61] = 7.
        features[3, 56] = .064
        features[4, 51] = 1
        t = torch.arange(1, 25, dtype=torch.float64) * 8
        q = torch.zeros(24, 2)
        path = q.clone()
        path[:, 0] = 128.
        path[4, 0] = 10.
        guide_sliders(path, q, t, features)
        self.assertEqual(path[3, 0], 128.)
        self.assertEqual(path[4, 0], 10.)
        self.assertLess(path[10, 0], 1.2 * 32)
        self.assertTrue((path[15:20, 0].diff() > 0).all())
        self.assertEqual(path[19, 0], 128.)

    def test_mode_bridge_softens_switch_without_moving_heads(self):
        from motion import bridge_modes

        t = torch.arange(1, 25, dtype=torch.float64) * 8
        q = torch.stack((t, torch.zeros_like(t)), -1).float()
        path = q.clone()
        path[4:, 1] = 32
        means = torch.zeros(6, 3, 4, 2)
        means[0, 1, -1, 1] = 1.
        bridge_modes(path, q, t, 32., means, [0, 1, 6], [0, 1])
        self.assertEqual(path[3, 1], 0.)
        self.assertLess(path[4, 1], 3.2)
        self.assertEqual(path[-1, 1], 32.)

    def test_landing_temperature_is_independent_of_motion(self):
        net = ResidualTrajectoryModel().eval()
        x = torch.zeros(1, 5, RAW_DIM)
        x[..., :3] = torch.tensor([32., 32., 500.])
        opts = dict(note_indices=[[7, 15]], temperature=0., landing_temperature=1., noise_ms=200.)
        a = net.generate(x, seed=4, **opts)
        b = net.generate(x, seed=5, **opts)
        torch.testing.assert_close(a, net.generate(x, seed=4, **opts))
        self.assertFalse(torch.equal(a[0, 1, 3], b[0, 1, 3]))
        self.assertLessEqual(a[0, [1, 3], 3].norm(dim=-1).max(), 1.08 * 32)
