"""Continuous cursor residuals in circle-radius units."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

RAW_DIM = 63
CTX_START = 29
SLIDER_START = 41
HALO = 32
NUM_MODES = 3
HEAD_DIM = NUM_MODES * 8 + 8 + NUM_MODES  # 24 means + 4 scales + 4 rhos + 3 mode logits = 35
ARCHITECTURE = "cursor-bi-v3"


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
        # Multi-scale dilated lookahead (d=1,3,9 -> +/-26 steps, zero gridding holes)
        # + bidirectional GRU (~415K params, CPU-friendly).
        self.slider_encoder = nn.Linear(24, 24)
        self.conv_in = nn.Conv1d(65, 128, 5, padding=2, dilation=1)
        self.conv_mid = nn.Conv1d(128, 128, 5, padding=6, dilation=3)
        self.conv_far = nn.Conv1d(128, 128, 5, padding=18, dilation=9)
        self.gru = nn.GRU(128, 128, batch_first=True, bidirectional=True)
        self.head = nn.Linear(256, HEAD_DIM)
        self.landing = nn.Linear(256, 5)  # mean XY, marginal scales XY, correlation

    def encode_context(self, features):
        slider = features[..., SLIDER_START:]
        code = F.silu(self.slider_encoder(slider)) * slider[..., :1]
        x = torch.cat((features[..., :SLIDER_START], code), -1).transpose(1, 2)
        h1 = F.silu(self.conv_in(x))
        h2 = h1 + F.silu(self.conv_mid(h1))
        h3 = h2 + F.silu(self.conv_far(h2))
        return h3.transpose(1, 2)

    def forward(self, features, start=0, length=None, *, mean_only=False):
        x = self.encode_context(features)
        h, _ = self.gru(x)
        if length is not None:
            h = h[:, start:start + length]
        out = self.head(h)
        b, t = h.shape[:2]
        means = out[..., :NUM_MODES * 8].reshape(b, t, NUM_MODES, 4, 2)
        mode_logits = out[..., NUM_MODES * 8 + 8:]
        if mean_only:
            probs = F.softmax(mode_logits, dim=-1)
            return (probs[..., None, None] * means).sum(dim=2)
        scale = F.softplus(out[..., NUM_MODES * 8:NUM_MODES * 8 + 4]).unsqueeze(-1) + 0.01
        rho = torch.sigmoid(out[..., NUM_MODES * 8 + 4:NUM_MODES * 8 + 8]).unsqueeze(-1) * 0.999
        return means, scale, rho, mode_logits, self.landing(h)

    @torch.no_grad()
    def generate(self, features, seed=None, *, temperature=0.15, noise_ms=80.0,
                 landing_strength=0.5, note_indices=None):
        means, scale, _, mode_logits, landing = self(geometry(features))
        b_size, t_len = means.shape[:2]
        rng = torch.Generator(device=features.device).manual_seed(42 if seed is None else seed)
        # Select one consistent trajectory mode per note-to-note segment to prevent
        # unimodal averaging and mid-jump mode-switching jitter.
        q = features[..., 3:27].reshape(*features.shape[:2], 4, 6)[..., :2]
        radius = features[..., 1:2].unsqueeze(2)
        chosen = torch.empty((b_size, t_len, 4, 2), device=means.device, dtype=means.dtype)
        for b in range(b_size):
            bounds = [0]
            if note_indices is not None:
                step_bounds = sorted({int(i) // 4 + 1 for i in note_indices[b] if 0 <= int(i) // 4 + 1 < t_len})
                bounds.extend(step_bounds)
            bounds.append(t_len)
            prev_k = None
            prev_end_q = None
            for seg_a, seg_b in zip(bounds[:-1], bounds[1:]):
                if seg_a >= seg_b:
                    continue
                seg_end_q = q[b, seg_b - 1, 3]
                seg_r = features[b, seg_b - 1, 1].clamp_min(1.0)
                is_stack = prev_end_q is not None and float((seg_end_q - prev_end_q).norm() / seg_r) <= 0.35
                if is_stack and prev_k is not None:
                    k = prev_k
                else:
                    seg_logits = mode_logits[b, seg_a:seg_b].mean(dim=0)
                    if temperature == 0:
                        k = int(seg_logits.argmax().item())
                    else:
                        probs = F.softmax(seg_logits, dim=-1)
                        k = int(torch.multinomial(probs, 1, generator=rng).item())
                prev_k = k
                prev_end_q = seg_end_q
                chosen[b, seg_a:seg_b] = means[b, seg_a:seg_b, k]
        mean = chosen
        if temperature == 0:
            residual = mean
        else:
            # Four equally spaced points per variable-duration step.
            # Gate OU drift by reference motion speed so stacked/stationary notes stay steady.
            dt = (features[..., :1] / mean.size(2)).clamp_min(1.0)
            q_flat = q.flatten(1, 2)
            q_prev = torch.cat((q_flat[:, :1], q_flat[:, :-1]), 1)
            dq_r = (q_flat - q_prev).norm(dim=-1) / features[..., 1].repeat_interleave(4, 1).clamp_min(1.0)
            speed_r = dq_r / (dt.repeat_interleave(4, 1).squeeze(-1) / 100.0)
            motion_gate = (speed_r / 0.5).clamp(0.0, 1.0).reshape(b_size, t_len, 4, 1)
            rho = torch.exp(-dt / noise_ms).unsqueeze(2).expand_as(scale)
            eps = torch.randn(mean.shape, generator=rng, device=features.device)
            z = torch.zeros_like(mean[:, 0, 0])
            samples = []
            for i, (r, e) in enumerate(zip(rho.flatten(1, 2).unbind(1),
                                          eps.flatten(1, 2).unbind(1))):
                z = r * z + (1 - r.square()).sqrt() * e if i else e
                samples.append(z)
            residual = mean + temperature * motion_gate * scale * torch.stack(samples, 1).reshape_as(mean)
        if landing_strength and note_indices is not None:
            rng_l = torch.Generator(device=features.device).manual_seed(42 if seed is None else seed)
            offsets = torch.zeros_like(mean).flatten(1, 2)
            for b, indices in enumerate(note_indices):
                idx = torch.as_tensor(indices, device=features.device, dtype=torch.long).unique(sorted=True)
                if not idx.numel():
                    continue
                times = (features[b, :, 0].double() / 4).repeat_interleave(4).cumsum(0)
                knots = F.pad(times[idx], (1, 0))
                draws = torch.randn((idx.numel(), 2), generator=rng_l, device=mean.device, dtype=mean.dtype)
                mu, std, corr = landing_params(landing[b, idx // 4])
                dx, dy = draws.unbind(-1)
                fresh = torch.stack((dx, corr * dx + (1 - corr.square()).sqrt() * dy), -1)
                # Correlate landing noise across closely stacked notes so stationary stacks don't jitter.
                note_q = q[b].flatten(0, 1)[idx]
                note_r = features[b, idx // 4, 1].clamp_min(1.0)
                noise = fresh.clone()
                for n_i in range(1, idx.numel()):
                    dist_r = (note_q[n_i] - note_q[n_i - 1]).norm() / note_r[n_i]
                    rho_stack = torch.exp(-(dist_r - 0.35).clamp_min(0.0) / 0.5)
                    s = (1 - rho_stack.square()).clamp_min(0.0).sqrt()
                    noise[n_i] = rho_stack * noise[n_i - 1] + s * fresh[n_i]
                target = mu + landing_strength * std * noise
                values = F.pad(target - residual[b].flatten(0, 1)[idx], (0, 0, 1, 0))
                right = torch.searchsorted(knots, times).clamp(1, idx.numel())
                left = right - 1
                u = ((times - knots[left]) / (knots[right] - knots[left])).clamp(0, 1)
                blend = (u.square() * (3 - 2 * u)).to(mean.dtype).unsqueeze(-1)
                offsets[b] = torch.lerp(values[left], values[right], blend)
            residual = residual + offsets.reshape_as(mean)
        return q + radius * residual


def landing_params(raw):
    return raw[..., :2], F.softplus(raw[..., 2:4]) + .01, .95 * raw[..., 4].tanh()


def scene_weights(features):
    """Upweight high-speed sliders, compact buzz sliders, sharp tech turns, fast jumps, and slow jumps."""
    ctx = features[..., CTX_START:SLIDER_START]
    is_slider = features[..., SLIDER_START] > 0
    time_since = ctx[..., 4]
    time_to = ctx[..., 5]
    jump_dist_r = ctx[..., 7]
    jump_speed = ctx[..., 8]
    turn_cos = ctx[..., 9]
    ball_range_r = ctx[..., 10]
    slider_speed = ctx[..., 11]

    boost = torch.ones_like(jump_speed)
    boost = boost + is_slider.float() * 0.6 * ((slider_speed - 1.2) / 2.0).clamp(0.0, 2.0)
    compact = is_slider & (ball_range_r > 0.0) & (ball_range_r <= 2.2)
    boost = boost + compact.float() * 1.0
    boost = boost + (~is_slider).float() * 0.5 * ((jump_speed - 1.5) / 2.0).clamp(0.0, 1.5)
    # Upweight medium/slow non-trivial jumps (>250ms, >1.2R) to preserve pause-flick-pause rhythm.
    jump_dt_500 = time_since + time_to
    slow_jump = (~is_slider) & (jump_dist_r > 1.2) & (jump_dt_500 > 0.5)
    boost = boost + slow_jump.float() * 0.8 * ((jump_dt_500 - 0.5) / 0.5).clamp(0.0, 1.5)
    boost = boost + 0.4 * (-turn_cos).clamp(0.0, 1.0)
    return boost


def loss(params, y, w, velocity, notes, features, *, eff_w=None):
    means, scale, rho, mode_logits, landing = params
    if eff_w is None:
        eff_w = w * scene_weights(features)
    # Compute per-mode Student-t conditional & marginal NLL: [B, T, K, 4, 2]
    z = (y.unsqueeze(2) - means) / scale.unsqueeze(2)
    z_flat = z.transpose(1, 2).flatten(2, 3)  # [B, K, T*4, 2]
    prev_flat = F.pad(z_flat[:, :, :-1], (0, 0, 1, 0))
    previous = prev_flat.reshape(z.size(0), NUM_MODES, z.size(1), 4, 2).transpose(1, 2)
    valid = velocity.clone()
    valid[:, 0] = False
    r = rho.clone()
    r[:, :, 0] = rho[:, :, 0] * valid.unsqueeze(-1)
    r_k = r.unsqueeze(2)
    sigma_k = (1 - r_k.square()).sqrt()
    innovation = (z - r_k * previous) / sigma_k
    nll_k = (scale.unsqueeze(2) * sigma_k).log() + 3 * torch.log1p(innovation.square() / 5)
    marginal_k = scale.unsqueeze(2).log() + 3 * torch.log1p(z.square() / 5)
    step_nll_k = (nll_k + marginal_k).mean((-2, -1))  # [B, T, K]

    log_pi = F.log_softmax(mode_logits, dim=-1)
    mix_nll = -torch.logsumexp(log_pi - step_nll_k, dim=-1)  # [B, T]
    # Posterior mode responsibilities: pull only the responsible mode to avoid mean collapse.
    resp = F.softmax((log_pi - step_nll_k).detach(), dim=-1)  # [B, T, K]
    pos_k = F.smooth_l1_loss(means, y.unsqueeze(2).expand_as(means), reduction="none", beta=0.4).mean((-2, -1))
    position = (resp * pos_k).sum(-1)
    trajectory = ((mix_nll + position) * eff_w).sum() / eff_w.sum().clamp_min(1)
    # Encourage temporal consistency of mode selection within segments.
    if mode_logits.size(1) > 1:
        mode_smooth = (mode_logits[:, 1:] - mode_logits[:, :-1]).square().mean(-1)
        smooth_w = eff_w[:, 1:] * valid[:, 1:].float()
        trajectory = trajectory + 0.05 * (mode_smooth * smooth_w).sum() / smooth_w.sum().clamp_min(1)

    # Jump kinematics evaluated on the posterior-responsible mode trajectory.
    delta_q = features[..., 5:13].reshape(y.size(0), y.size(1), 4, 2)
    ref_step = torch.cat((delta_q[:, :, :1], delta_q.diff(dim=2)), dim=2).flatten(1, 2)[:, 1:]
    dt = (features[..., 0] * 16).repeat_interleave(4, 1)[:, 1:]
    rate = (8 / dt.clamp_min(2)).unsqueeze(-1)
    dp_true = ref_step + y.flatten(1, 2).diff(dim=1)
    vq = dp_true * rate

    jump = (features[..., SLIDER_START] == 0) & (w > 0)
    links = valid[:, 1:] & jump[:, :-1] & jump[:, 1:]
    v_weights = (eff_w * jump).repeat_interleave(4, 1)[:, 1:]
    v_weights[:, 3::4] *= links
    v_denom = v_weights.sum().clamp_min(1)
    a_weights = v_weights[:, 1:] * (v_weights[:, :-1] > 0)
    a_denom = a_weights.sum().clamp_min(1)

    resp_sub = resp.repeat_interleave(4, 1)[:, 1:]  # [B, T*4-1, K]
    vel_loss = means.new_zeros(())
    spd_loss = means.new_zeros(())
    acc_loss = means.new_zeros(())
    for k in range(NUM_MODES):
        dp_pred = ref_step + means[:, :, k].flatten(1, 2).diff(dim=1)
        vp = dp_pred * rate
        rk = resp_sub[..., k]
        vel_loss = vel_loss + (F.smooth_l1_loss(vp, vq, beta=0.25, reduction="none").mean(-1) * rk * v_weights).sum()
        spd_loss = spd_loss + (F.smooth_l1_loss(vp.norm(dim=-1), vq.norm(dim=-1), beta=0.2, reduction="none") * rk * v_weights).sum()
        acc_loss = acc_loss + (F.smooth_l1_loss(vp.diff(dim=1), vq.diff(dim=1), beta=0.25, reduction="none").mean(-1) * rk[:, 1:] * a_weights).sum()
    trajectory = trajectory + 0.35 * vel_loss / v_denom + 0.35 * spd_loss / v_denom + 0.2 * acc_loss / a_denom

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
