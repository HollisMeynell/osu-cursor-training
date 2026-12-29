"""Continuous cursor residuals in circle-radius units."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def sampling_args(parser):
    parser.add_argument("--temperature", type=float, help="Continuous OU noise strength (default 0)")
    parser.add_argument("--landing-strength", type=float, help="Per-note offset strength (default 0.5)")
    parser.add_argument("--noise-ms", type=float, help="OU correlation time in ms (default 100)")


def sampling_options(args, checkpoint=None):
    options = dict(temperature=0.0, noise_ms=100.0, landing_strength=0.5)
    options.update((checkpoint or {}).get("sampling", {}))
    for key in options:
        value = getattr(args, key, None)
        if value is not None:
            options[key] = value
    if (not all(map(math.isfinite, options.values())) or options["temperature"] < 0
            or options["noise_ms"] <= 0 or options["landing_strength"] < 0):
        raise ValueError("Expected finite nonnegative strengths and positive noise-ms")
    return options


def geometry(x):
    # [batch, steps, 51]. Express motion relative to the previous reference.
    p = x[..., 3:27].reshape(*x.shape[:2], 4, 6)
    q = p[..., :2]
    prev = torch.cat((q[:, :1, 0], q[:, :-1, -1]), 1)
    delta = (q - prev.unsqueeze(2)) / x[..., 1:2].unsqueeze(2)
    return torch.cat((x[..., :3] / x.new_tensor([64, 32, 1000]),
                      (q[:, :, -1] - x.new_tensor([256, 192])) / 192,
                      delta.flatten(2), p[..., 2:].flatten(2), x[..., 27:]), -1)


class ResidualTrajectoryModel(nn.Module):
    def __init__(self):
        super().__init__()
        # Offline lookahead identifies turns and stops before reaching them.
        self.slider_encoder = nn.Linear(24, 16)
        self.context = nn.Conv1d(45, 64, 7, padding=3)
        self.gru = nn.GRU(64, 64, batch_first=True)
        self.head = nn.Linear(64, 16)
        self.landing = nn.Linear(64, 5)  # mean XY, marginal scales XY, correlation

    def encode_context(self, features):
        slider = features[..., 29:]
        code = F.silu(self.slider_encoder(slider)) * slider[..., :1]
        x = torch.cat((features[..., :29], code), -1)
        return F.silu(self.context(x.transpose(1, 2)).transpose(1, 2))

    def forward(self, features, state=None, start=0, length=None):
        x = self.encode_context(features)
        if length is not None:
            x = x[:, start:start + length]
        h, state = self.gru(x, state)
        out = self.head(h).reshape(h.size(0), -1, 4, 4)
        # Marginal spread and persistence of standardized signed residuals.
        return (out[..., :2], F.softplus(out[..., 2:3]) + 0.01,
                torch.sigmoid(out[..., 3:4]) * 0.999, self.landing(h)), state

    @torch.no_grad()
    def generate(self, features, seed=None, *, temperature=0.0, noise_ms=100.0,
                 landing_strength=0.5, note_indices=None):
        (mean, scale, _, landing), _ = self(geometry(features))
        if temperature == 0:
            residual = mean
        else:
            rng = torch.Generator(device=features.device).manual_seed(42 if seed is None else seed)
            # Four equally spaced points per variable-duration step.
            dt = features[..., :1] / mean.size(2)
            rho = torch.exp(-dt / noise_ms).unsqueeze(2).expand_as(scale)
            eps = torch.randn(mean.shape, generator=rng, device=features.device)
            z = torch.zeros_like(mean[:, 0, 0])
            samples = []
            for i, (r, e) in enumerate(zip(rho.flatten(1, 2).unbind(1),
                                          eps.flatten(1, 2).unbind(1))):
                z = r * z + (1 - r.square()).sqrt() * e if i else e
                samples.append(z)
            residual = mean + temperature * scale * torch.stack(samples, 1).reshape_as(mean)
        if landing_strength and note_indices is not None:
            rng = torch.Generator(device=features.device).manual_seed(42 if seed is None else seed)
            offsets = torch.zeros_like(mean).flatten(1, 2)
            for b, indices in enumerate(note_indices):
                idx = torch.as_tensor(indices, device=features.device, dtype=torch.long).unique(sorted=True)
                if not idx.numel():
                    continue
                times = (features[b, :, 0].double() / 4).repeat_interleave(4).cumsum(0)
                knots = F.pad(times[idx], (1, 0))
                draws = torch.randn((idx.numel(), 2), generator=rng, device=mean.device, dtype=mean.dtype)
                mu, std, corr = landing_params(landing[b, idx // 4])
                dx, dy = draws.unbind(-1)
                noise = torch.stack((dx, corr * dx + (1 - corr.square()).sqrt() * dy), -1)
                target = mu + landing_strength * std * noise
                values = F.pad(target - residual[b].flatten(0, 1)[idx], (0, 0, 1, 0))
                right = torch.searchsorted(knots, times).clamp(1, idx.numel())
                left = right - 1
                u = ((times - knots[left]) / (knots[right] - knots[left])).clamp(0, 1)
                blend = (u.square() * (3 - 2 * u)).to(mean.dtype).unsqueeze(-1)
                offsets[b] = torch.lerp(values[left], values[right], blend)
            residual = residual + offsets.reshape_as(mean)
        q = features[..., 3:27].reshape(*features.shape[:2], 4, 6)[..., :2]
        positions = q + features[..., 1:2].unsqueeze(2) * residual
        return smooth_jumps(positions, features, note_indices)


def smooth_jumps(positions, features, note_indices):
    """Relax absolute positions toward constant velocity, keeping heads and sliders fixed."""
    if note_indices is None:
        return positions
    p = positions.flatten(1, 2)
    dt = (features[..., 0] / 4).repeat_interleave(4, 1)
    fixed = (features[..., 27] > 0).repeat_interleave(4, 1)
    for b, indices in enumerate(note_indices):
        fixed[b, torch.as_tensor(indices, device=p.device, dtype=torch.long)] = True
    left, right = dt[:, 1:-1], dt[:, 2:]
    u = (left / (left + right).clamp_min(1e-6)).unsqueeze(-1)
    weight = (64 / (left * right).clamp_min(1)).clamp_max(.5)
    weight = weight.masked_fill(fixed[:, 1:-1] | (left <= 0) | (right <= 0), 0)
    # Jacobi passes, mirrored in prepare/src/inference.rs.
    for _ in range(6):
        line = torch.lerp(p[:, :-2], p[:, 2:], u)
        middle = torch.lerp(p[:, 1:-1], line, weight.unsqueeze(-1))
        p = torch.cat((p[:, :1], middle, p[:, -1:]), 1)
    return p.reshape_as(positions)


def landing_params(raw):
    return raw[..., :2], F.softplus(raw[..., 2:4]) + .01, .95 * raw[..., 4].tanh()


def loss(params, y, w, velocity, notes, features):
    mean, scale, rho, landing = params
    z = (y - mean) / scale
    previous = F.pad(z.flatten(1, 2)[:, :-1], (0, 0, 1, 0)).reshape_as(z)
    valid = velocity.clone()
    valid[:, 0] = False
    r = rho.clone()
    r[:, :, 0] = rho[:, :, 0] * valid.unsqueeze(-1)
    sigma = (1 - r.square()).sqrt()
    # Robust conditional likelihood limits influence of rare large misses.
    innovation = (z - r * previous) / sigma
    nll = (scale * sigma).log() + 3 * torch.log1p(innovation.square() / 5)
    # Fit the marginal distribution too. Highly persistent predictions can
    # otherwise hide excessive spread behind small conditional innovations.
    marginal = scale.log() + 3 * torch.log1p(z.square() / 5)
    position = F.smooth_l1_loss(mean, y, reduction="none", beta=0.4)
    trajectory = ((nll + marginal + position).mean((2, 3)) * w).sum() / w.sum().clamp_min(1)
    # The reference cancels in predicted minus observed velocity. Normalize
    # to an 8 ms displacement, limiting amplification on tiny event intervals.
    error = (mean - y).flatten(1, 2)
    delta = error.diff(dim=1)
    dt = (features[..., 0] * 16).repeat_interleave(4, 1)[:, 1:]
    speed = delta * (8 / dt.clamp_min(2)).unsqueeze(-1)
    jump = (features[..., 29] == 0) & (w > 0)
    links = valid[:, 1:] & jump[:, :-1] & jump[:, 1:]
    weights = (w * jump).repeat_interleave(4, 1)[:, 1:]
    weights[:, 3::4] *= links
    penalty = F.smooth_l1_loss(speed, torch.zeros_like(speed), beta=.1, reduction="none")
    trajectory = trajectory + .5 * (penalty.mean(-1) * weights).sum() / weights.sum().clamp_min(1)
    mask = notes & (w > 0)
    mu, std, corr = landing_params(landing[mask])
    dx, dy = ((y[:, :, -1][mask] - mu) / std).unbind(-1)
    variance = 1 - corr.square()
    distance = dx.square() + (dy - corr * dx).square() / variance
    # Robust bivariate Student-t likelihood (5 degrees of freedom).
    landing_nll = std.log().sum(-1) + .5 * variance.log() + 3.5 * torch.log1p(distance / 5)
    weights = w[mask]
    return trajectory + .25 * (landing_nll * weights).sum() / weights.sum().clamp_min(1)


def load_best(run_dir):
    checkpoint = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    if checkpoint.get("architecture") != "cursor-slider-v1":
        raise ValueError("Checkpoint lacks the slider encoder. Retrain with just train-all.")
    net = ResidualTrajectoryModel()
    net.load_state_dict(checkpoint["model"])
    net.eval()
    return net, checkpoint
