"""Continuous cursor residuals in circle-radius units."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

RAW_DIM = 63
CTX_START = 29
SLIDER_START = 41
HALO = 16
ARCHITECTURE = "cursor-bi-v2"


def sampling_args(parser):
    parser.add_argument("--temperature", type=float, help="Continuous OU noise strength (default 0.15)")
    parser.add_argument("--landing-strength", type=float, help="Per-note offset strength (default 0.5)")
    parser.add_argument("--noise-ms", type=float, help="OU correlation time in ms (default 80)")


def sampling_options(args, checkpoint=None):
    options = dict(temperature=0.15, noise_ms=80.0, landing_strength=0.5)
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
    # [batch, steps, 63]: [0..3] timing/R, [3..27] 4*(q,in,out), [27..51] slider(24), [51..63] context(12).
    # Output [batch, steps, 65]: [0..29] motion geom, [29..41] context(12), [41..65] slider(24).
    p = x[..., 3:27].reshape(*x.shape[:2], 4, 6)
    q = p[..., :2]
    prev = torch.cat((q[:, :1, 0], q[:, :-1, -1]), 1)
    delta = (q - prev.unsqueeze(2)) / x[..., 1:2].unsqueeze(2)
    return torch.cat((x[..., :3] / x.new_tensor([64, 32, 1000]),
                      (q[:, :, -1] - x.new_tensor([256, 192])) / 192,
                      delta.flatten(2), p[..., 2:].flatten(2),
                      x[..., 51:63], x[..., 27:51]), -1)


class ResidualTrajectoryModel(nn.Module):
    def __init__(self):
        super().__init__()
        # Multi-scale dilated lookahead + bidirectional GRU (~410K params, CPU-friendly).
        self.slider_encoder = nn.Linear(24, 24)
        self.conv_in = nn.Conv1d(65, 128, 5, padding=2)
        self.conv_mid = nn.Conv1d(128, 128, 5, padding=4, dilation=2)
        self.conv_far = nn.Conv1d(128, 128, 5, padding=8, dilation=4)
        self.gru = nn.GRU(128, 128, batch_first=True, bidirectional=True)
        self.head = nn.Linear(256, 16)
        self.landing = nn.Linear(256, 5)  # mean XY, marginal scales XY, correlation

    def encode_context(self, features):
        slider = features[..., SLIDER_START:]
        code = F.silu(self.slider_encoder(slider)) * slider[..., :1]
        x = torch.cat((features[..., :SLIDER_START], code), -1).transpose(1, 2)
        h1 = F.silu(self.conv_in(x))
        h2 = h1 + F.silu(self.conv_mid(h1))
        h3 = h2 + F.silu(self.conv_far(h2))
        return h3.transpose(1, 2)

    def forward(self, features, start=0, length=None):
        x = self.encode_context(features)
        h, _ = self.gru(x)
        if length is not None:
            h = h[:, start:start + length]
        out = self.head(h).reshape(h.size(0), -1, 4, 4)
        # Marginal spread and persistence of standardized signed residuals.
        return (out[..., :2], F.softplus(out[..., 2:3]) + 0.01,
                torch.sigmoid(out[..., 3:4]) * 0.999, self.landing(h))

    @torch.no_grad()
    def generate(self, features, seed=None, *, temperature=0.15, noise_ms=80.0,
                 landing_strength=0.5, note_indices=None):
        mean, scale, _, landing = self(geometry(features))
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
        return q + features[..., 1:2].unsqueeze(2) * residual


def landing_params(raw):
    return raw[..., :2], F.softplus(raw[..., 2:4]) + .01, .95 * raw[..., 4].tanh()


def scene_weights(features):
    """Upweight high-speed sliders, compact buzz sliders, sharp tech turns, and fast jumps."""
    ctx = features[..., CTX_START:SLIDER_START]
    is_slider = features[..., SLIDER_START] > 0
    jump_speed = ctx[..., 8]
    turn_cos = ctx[..., 9]
    ball_range_r = ctx[..., 10]
    slider_speed = ctx[..., 11]

    boost = torch.ones_like(jump_speed)
    boost = boost + is_slider.float() * 0.6 * ((slider_speed - 1.2) / 2.0).clamp(0.0, 2.0)
    compact = is_slider & (ball_range_r > 0.0) & (ball_range_r <= 2.2)
    boost = boost + compact.float() * 1.0
    boost = boost + (~is_slider).float() * 0.5 * ((jump_speed - 1.5) / 2.0).clamp(0.0, 1.5)
    boost = boost + 0.4 * (-turn_cos).clamp(0.0, 1.0)
    return boost


def loss(params, y, w, velocity, notes, features):
    mean, scale, rho, landing = params
    eff_w = w * scene_weights(features)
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
    # Fit the marginal distribution too.
    marginal = scale.log() + 3 * torch.log1p(z.square() / 5)
    position = F.smooth_l1_loss(mean, y, reduction="none", beta=0.4)
    trajectory = ((nll + marginal + position).mean((2, 3)) * eff_w).sum() / eff_w.sum().clamp_min(1)

    # Jump kinematics: match full cursor velocity, speed magnitude (S-curve: slow ends,
    # fast middle), and acceleration/deceleration rather than pulling toward constant speed.
    delta_q = features[..., 5:13].reshape(y.size(0), y.size(1), 4, 2)
    ref_step = torch.cat((delta_q[:, :, :1], delta_q.diff(dim=2)), dim=2).flatten(1, 2)[:, 1:]
    dp_pred = ref_step + mean.flatten(1, 2).diff(dim=1)
    dp_true = ref_step + y.flatten(1, 2).diff(dim=1)
    dt = (features[..., 0] * 16).repeat_interleave(4, 1)[:, 1:]
    rate = (8 / dt.clamp_min(2)).unsqueeze(-1)
    vp, vq = dp_pred * rate, dp_true * rate

    jump = (features[..., SLIDER_START] == 0) & (w > 0)
    links = valid[:, 1:] & jump[:, :-1] & jump[:, 1:]
    v_weights = (eff_w * jump).repeat_interleave(4, 1)[:, 1:]
    v_weights[:, 3::4] *= links
    v_denom = v_weights.sum().clamp_min(1)

    vel_err = F.smooth_l1_loss(vp, vq, beta=0.25, reduction="none").mean(-1)
    spd_err = F.smooth_l1_loss(vp.norm(dim=-1), vq.norm(dim=-1), beta=0.2, reduction="none")
    trajectory = trajectory + 0.35 * (vel_err * v_weights).sum() / v_denom
    trajectory = trajectory + 0.35 * (spd_err * v_weights).sum() / v_denom

    # Second-order acceleration match preserves jump departure burst and landing braking.
    a_weights = v_weights[:, 1:] * (v_weights[:, :-1] > 0)
    acc_err = F.smooth_l1_loss(vp.diff(dim=1), vq.diff(dim=1), beta=0.25, reduction="none").mean(-1)
    trajectory = trajectory + 0.2 * (acc_err * a_weights).sum() / a_weights.sum().clamp_min(1)

    mask = notes & (w > 0)
    mu, std, corr = landing_params(landing[mask])
    dx, dy = ((y[:, :, -1][mask] - mu) / std).unbind(-1)
    variance = 1 - corr.square()
    distance = dx.square() + (dy - corr * dx).square() / variance
    # Robust bivariate Student-t likelihood (5 degrees of freedom).
    landing_nll = std.log().sum(-1) + .5 * variance.log() + 3.5 * torch.log1p(distance / 5)
    l_weights = eff_w[mask]
    return trajectory + .25 * (landing_nll * l_weights).sum() / l_weights.sum().clamp_min(1)


def load_best(run_dir):
    checkpoint = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    if checkpoint.get("architecture") != ARCHITECTURE:
        raise ValueError(f"Expected checkpoint architecture {ARCHITECTURE}. Retrain with just train-all.")
    net = ResidualTrajectoryModel()
    net.load_state_dict(checkpoint["model"])
    net.eval()
    return net, checkpoint
