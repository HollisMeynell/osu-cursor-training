"""Continuous cursor residuals in circle-radius units."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

if __package__:
    from .motion import bridge_modes, guide_sliders, retime_jumps, sample_landings
else:
    from motion import bridge_modes, guide_sliders, retime_jumps, sample_landings

RAW_DIM = 63
CTX_START = 29
SLIDER_START = 41
HALO = 32
NUM_MODES = 3
HEAD_DIM = NUM_MODES * 8 + 8 + NUM_MODES  # 24 means + 4 scales + 4 rhos + 3 mode logits = 35
ARCHITECTURE = "cursor-bi-v3"


def sampling_args(parser):
    parser.add_argument("--temperature", type=float, help="Motion temperature and fallback for landing temperature")
    parser.add_argument("--mode-strength", type=float, help="Mode temperature multiplier (default 0, use argmax)")
    parser.add_argument("--landing-temperature", type=float, help="Override temperature for note landings only")
    parser.add_argument("--landing-strength", type=float, help="Landing noise multiplier (0 retains mean correction)")
    parser.add_argument("--noise-ms", type=float, help="OU correlation time in ms (default 80)")


def sampling_options(args, checkpoint=None):
    options = dict(temperature=0.0, mode_strength=0.0, noise_ms=80.0, landing_strength=1.0)
    options.update((checkpoint or {}).get("sampling", {}))
    if getattr(args, "landing_temperature", None) is not None:
        options["landing_temperature"] = args.landing_temperature
    for key in options:
        value = getattr(args, key, None)
        if value is not None:
            options[key] = value
    if (not all(map(math.isfinite, options.values())) or options["temperature"] < 0
            or options.get("landing_temperature", 0) < 0 or options["mode_strength"] < 0 or options["noise_ms"] <= 0 or options["landing_strength"] < 0):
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


def smooth_sliders(path, features, drift):
    # Filter absolute positions, not residuals relative to a reversing ball.
    slider = features[..., 27:51]
    context = features[..., 51:63]
    extent = context[..., 10]
    repeats = (slider[..., 2] >= 3) & (extent < 1.6)
    active = (slider[..., 0] > 0) & (repeats | ((slider[..., 2] == 1) & (slider[..., 1] > .12)))
    for b in range(path.size(0)):
        flat = path[b].flatten(0, 1)
        times = (features[b, :, 0].double() / 4).repeat_interleave(4).cumsum(0)
        step_ends = times[3::4].contiguous()
        starts = torch.where(active[b] & (slider[b, :, 3] == 0))[0]
        for i in starts.tolist():
            if not i:
                continue
            start = 4 * i - 1
            duration = float(slider[b, i, 1]) * 1000
            span = duration / float(slider[b, i, 2])
            end_step = int(torch.searchsorted(step_ends, times[start] + duration - .01))
            if end_step >= slider.size(1) or slider[b, end_step, 4] != 1 or span <= 0:
                continue
            if context[b, i:end_step, :2].any():
                continue
            end = end_step * 4 + 3
            t = times[start:end + 1]
            p = flat[start:end + 1]
            repeat = bool(repeats[b, i])
            buzz = False
            if repeat and slider[b, i, 2] >= 4 and span <= 100 and extent[b, i] <= 1.4:
                body = p[(t >= t[0] + min(span * .5, 40.) - .001) & (t <= t[0] + duration - span + .001)]
                if len(body) > 2:
                    excess = body.diff(dim=0).norm(dim=-1).sum() - (body[-1] - body[0]).norm()
                    buzz = excess > .5 * features[b, i, 1] * duration / 100
            width = min(span, 100.) if repeat else min(duration * .14, 56.)
            if buzz:
                width = 2 * span
            left = torch.searchsorted(t, t - width + .001)
            right = torch.searchsorted(t, t + width + .001)
            if repeat:
                # A fast following jump needs the early departure, not a forced hold.
                exit_ms = min(60., width * .75) * (1 - context[b, i, 8] / 4).clamp(0, 1)
                if buzz:
                    exit_ms = span
                inside = (t >= t[0] + min(40., width * .5) - .001) & (t <= t[-1] - exit_ms + .001)
                interior = torch.where(inside)[0]
                if not interior.numel():
                    continue
                first, last = interior[0], interior[-1]
                left = left.clamp(first, last)
                right = right.clamp(first + 1, last + 1)
            ids = left[:, None] + torch.arange(int((right - left).max()), device=t.device)
            valid = ids < right[:, None]
            ids = ids.clamp_max(len(t) - 1)
            u = ((t[ids] - t[:, None]) / width).float()
            weights = valid.float() if repeat else valid * (1 - u.square()).clamp_min(0).square()
            if buzz:
                weights = valid * (1 - u.abs()).clamp_min(0)
            center = (p[ids] * weights[..., None]).sum(1) / weights.sum(1, keepdim=True).clamp_min(1)
            edge_ms = torch.minimum(t - t[0], t[-1] - t).float()
            edge = (edge_ms / width).clamp(0, 1)
            follow = (p - center).norm(dim=-1) / features[b, i, 1]
            blend = edge.square() * (3 - 2 * edge) * (1 - (follow / .55).pow(4)).clamp(0, 1)
            blend *= ((1.6 - extent[b, i]) / .5).clamp(0, 1) if repeat else .7
            if buzz:
                blend = edge.square() * (3 - 2 * edge)
                endpoints = torch.where((torch.arange(len(t), device=t.device) * 2 < len(t))[:, None], p[0], p[-1])
                p.copy_(torch.lerp(endpoints, center, blend[:, None]))
            else:
                p.copy_(torch.lerp(p, center, blend[:, None]))
            if not repeat and drift is not None:
                # One body offset, not amplified frame noise that can introduce loops.
                bias = 6 * drift[b].flatten(0, 1)[(start + end) // 2]
                bias *= min(1., (duration - 120) / 330) / (bias.norm() / .65).clamp_min(1)
                ramp = (edge_ms / min(180., duration * .4)).clamp(0, 1)
                p.add_((ramp.square() * (3 - 2 * ramp))[:, None] * bias * features[b, i, 1])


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
    def generate(self, features, seed=None, *, temperature=0.0, mode_strength=0.0, noise_ms=80.0,
                 landing_strength=1.0, landing_temperature=None, note_indices=None):
        means, scale, _, mode_logits, landing = self(geometry(features))
        b_size, t_len = means.shape[:2]
        rng = torch.Generator(device=features.device).manual_seed(42 if seed is None else seed)
        # Select one consistent trajectory mode per note-to-note segment to prevent
        # unimodal averaging and mid-jump mode-switching jitter.
        q = features[..., 3:27].reshape(*features.shape[:2], 4, 6)[..., :2]
        radius = features[..., 1:2].unsqueeze(2)
        chosen = torch.empty((b_size, t_len, 4, 2), device=means.device, dtype=means.dtype)
        routes = []
        for b in range(b_size):
            modes = []
            bounds = [0]
            if note_indices is not None:
                step_bounds = sorted({int(i) // 4 + 1 for i in note_indices[b] if 0 <= int(i) // 4 + 1 < t_len})
                bounds.extend(step_bounds)
            bounds.append(t_len)
            for seg_a, seg_b in zip(bounds[:-1], bounds[1:]):
                seg_logits = mode_logits[b, seg_a:seg_b].mean(dim=0)
                mode_temp = temperature * mode_strength
                if mode_temp == 0:
                    k = int(seg_logits.argmax().item())
                else:
                    probs = F.softmax((seg_logits - seg_logits.max()) / mode_temp, dim=-1)
                    k = int(torch.multinomial(probs, 1, generator=rng).item())
                modes.append(k)
                chosen[b, seg_a:seg_b] = means[b, seg_a:seg_b, k]
            routes.append((bounds, modes))
        mean = chosen
        drift = None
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
            drift = temperature * scale * torch.stack(samples, 1).reshape_as(mean)
            residual = mean + motion_gate * drift
        if note_indices is not None:
            rng_l = torch.Generator(device=features.device).manual_seed(42 if seed is None else seed)
            offsets = torch.zeros_like(mean).flatten(1, 2)
            for b, indices in enumerate(note_indices):
                idx = torch.as_tensor(indices, device=features.device, dtype=torch.long).unique(sorted=True)
                if not idx.numel():
                    continue
                times = (features[b, :, 0].double() / 4).repeat_interleave(4).cumsum(0)
                knots = F.pad(times[idx], (1, 0))
                mu, std, corr = landing_params(landing[b, idx // 4])
                noise = (temperature if landing_temperature is None else landing_temperature) * landing_strength
                if noise > 0:
                    draws = torch.randn((idx.numel(), 2), generator=rng_l, device=mean.device, dtype=mean.dtype)
                    target = sample_landings(mu, std, corr, noise, times[idx], noise_ms, draws)
                else:
                    target = mu * (.8 / mu.norm(dim=-1, keepdim=True).clamp_min(.8))
                reference = q[b].flatten(0, 1)
                note_q = reference[idx]
                note_r = features[b, idx // 4, 1].clamp_min(1.0)
                # Carry absolute position, but never across a slider or a long gap.
                slider_count = (features[b, :, 27] > 0).long().cumsum(0)[idx // 4]
                delta = note_q.diff(dim=0) / note_r[1:, None]
                carry = (1 - delta.norm(dim=-1) / .35).clamp(0, 1)
                carry *= ((250 - times[idx].diff()) / 100).clamp(0, 1) * (slider_count.diff() == 0)
                stacked = torch.where(carry > 0)[0].tolist()
                for n in stacked:
                    held = target[n] - delta[n]
                    carry[n] *= ((.85 - held.norm()) / .45).clamp(0, 1)
                    target[n + 1].lerp_(held, carry[n])
                values = F.pad(target - residual[b].flatten(0, 1)[idx], (0, 0, 1, 0))
                right = torch.searchsorted(knots, times).clamp(1, idx.numel())
                left = right - 1
                u = ((times - knots[left]) / (knots[right] - knots[left])).clamp(0, 1)
                blend = (u.square() * (3 - 2 * u)).to(mean.dtype).unsqueeze(-1)
                offsets[b] = torch.lerp(values[left], values[right], blend)
                # Dampen excursions between stacked anchors without shifting either endpoint.
                for n in stacked:
                    a, c = int(idx[n]), int(idx[n + 1])
                    mid = slice(a + 1, c)
                    chord = target[n] + blend[mid] * (target[n + 1] + delta[n] - target[n])
                    chord -= (reference[mid] - note_q[n]) / note_r[n]
                    offsets[b, mid].lerp_(chord - residual[b].flatten(0, 1)[mid], carry[n])
            residual = residual + offsets.reshape_as(mean)
        path = q + radius * residual
        times_ms = (features[..., 0].double() / 4).repeat_interleave(4, dim=1).cumsum(1)
        for b, (bounds, modes) in enumerate(routes):
            bridge_modes(path[b].flatten(0, 1), q[b].flatten(0, 1), times_ms[b],
                         features[b, 0, 1], means[b], bounds, modes)
        smooth_sliders(path, features, drift)
        for b in range(b_size):
            guide_sliders(path[b].flatten(0, 1), q[b].flatten(0, 1), times_ms[b], features[b])
        # Match the Rust time-weighted filter without moving landing anchors.
        flat = path.flatten(1, 2)
        dt = features[..., 0].repeat_interleave(4, dim=1)
        u = dt[:, 1:-1] / (dt[:, 1:-1] + dt[:, 2:]).clamp_min(1e-6)
        chord = torch.lerp(flat[:, :-2], flat[:, 2:], u.unsqueeze(-1))
        blend = torch.full_like(dt, .5)
        if note_indices is not None:
            for b, indices in enumerate(note_indices):
                blend[b, torch.as_tensor(indices, device=path.device, dtype=torch.long)] = 0
        flat[:, 1:-1].lerp_(chord, blend[:, 1:-1, None])
        for b in range(b_size):
            indices = note_indices[b] if note_indices is not None else []
            heads = torch.as_tensor(indices, device=path.device, dtype=torch.long).unique(sorted=True)
            retime_jumps(flat[b], q[b].flatten(0, 1), times_ms[b], features[b], heads)
        return path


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
    stack = (~is_slider) & (jump_dist_r < .4) & (jump_dt_500 > 0) & (jump_dt_500 < .5)
    boost = boost + stack.float()
    boost = boost + 0.4 * (-turn_cos).clamp(0.0, 1.0)
    return boost


def motion_targets(features, y, ref, dt, dp_true, segment_mean):
    """Use replay timing or repeat travel to distinguish the three segment modes."""
    slider = features[..., SLIDER_START:]
    body = slider[..., 0] > 0
    has_slider = segment_mean(body.float().unsqueeze(-1)).squeeze(-1) > 0
    # Project the residual onto reference velocity to estimate lead in milliseconds.
    # The jump following a slider shares its mode but must not dominate the estimate.
    keep = (body == has_slider).float()
    dot = (ref * y).sum((-2, -1)) * keep
    energy = ref.square().sum((-2, -1)) * keep / dt.clamp_min(1)
    travel = F.pad(dp_true.norm(dim=-1), (1, 0)).reshape(*dt.shape, 4)
    compact = body & (slider[..., 2] >= 3) & (features[..., CTX_START + 10] <= 1.6)
    t = slider[..., 4:5] * slider[..., 1:2] * 1000 - dt[..., None] * y.new_tensor([3, 2, 1, 0])
    inside = compact[..., None] & (t > 40) & (t < slider[..., 1:2] * 1000 - 60)
    stats = segment_mean(torch.stack((dot, energy, (travel * inside).sum(-1),
                                      (ref.norm(dim=-1) * inside).sum(-1)), -1))
    dot, energy, moved, distance = stats.unbind(-1)
    lead_ms = dot / energy.clamp_min(1e-6)
    phase = (lead_ms - 16 * (~has_slider).float()) / 16
    tracking = 2 * moved / distance.clamp_min(1e-6) - 1
    score = torch.where(distance > 0, tracking, phase).clamp(-1, 1)
    target = (1 - (score[..., None] - y.new_tensor([-1, 0, 1])).abs()).clamp_min(0)
    return target, (energy > .001) | (distance > 0)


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
    starts = F.pad(notes[:, :-1], (1, 0)) | ~valid
    r = rho.clone()
    r[:, :, 0] = rho[:, :, 0] * (~starts).unsqueeze(-1)
    r_k = r.unsqueeze(2)
    sigma_k = (1 - r_k.square()).sqrt()
    innovation = (z - r_k * previous) / sigma_k
    nll_k = (scale.unsqueeze(2) * sigma_k).log() + 3 * torch.log1p(innovation.square() / 5)
    marginal_k = scale.unsqueeze(2).log() + 3 * torch.log1p(z.square() / 5)
    step_nll_k = (nll_k + marginal_k).mean((-2, -1))  # [B, T, K]

    # A note ends its incoming segment. Split at invalid links and chunk boundaries too.
    group = starts.long().cumsum(1) - 1
    count = w.new_zeros(w.shape).scatter_add_(1, group, (w > 0).float()).clamp_min(1)

    def segment_mean(values):
        ids = group[..., None].expand_as(values)
        sums = torch.zeros_like(values).scatter_add_(1, ids, values * (w > 0)[..., None])
        return (sums / count[..., None]).gather(1, ids)

    log_pi = F.log_softmax(segment_mean(mode_logits), dim=-1)
    # Preserve within-segment scene weighting even when a slider and its exit share a mode.
    segment_weight = segment_mean(eff_w[..., None]).clamp_min(1e-8)
    joint = log_pi - segment_mean(step_nll_k * eff_w[..., None]) / segment_weight
    mix_nll = -torch.logsumexp(joint, dim=-1)
    resp = F.softmax(joint.detach(), dim=-1)
    delta_q = features[..., 5:13].reshape(*w.shape, 4, 2)
    ref = torch.cat((delta_q[:, :, :1], delta_q.diff(dim=2)), dim=2)
    sub_ms = features[..., 0] * 16
    ref_step = ref.flatten(1, 2)[:, 1:]
    dp_true = ref_step + y.flatten(1, 2).diff(dim=1)
    # Pure posterior routing starves the unused heads once a single mode dominates.
    targets, routed = motion_targets(features, y, ref, sub_ms, dp_true, segment_mean)
    strength = .6 * routed.float()
    mix_nll = torch.lerp(mix_nll, -(targets * joint).sum(-1), strength)
    resp = torch.lerp(resp, targets, strength[..., None])
    pos_k = F.smooth_l1_loss(means, y.unsqueeze(2).expand_as(means), reduction="none", beta=0.4).mean((-2, -1))
    position = (resp * pos_k).sum(-1)
    trajectory = ((mix_nll + position) * eff_w).sum() / eff_w.sum().clamp_min(1)
    # Encourage temporal consistency of mode selection within segments.
    if mode_logits.size(1) > 1:
        mode_smooth = (mode_logits[:, 1:] - mode_logits[:, :-1]).square().mean(-1)
        smooth_w = eff_w[:, 1:] * (~starts[:, 1:]).float()
        trajectory = trajectory + 0.05 * (mode_smooth * smooth_w).sum() / smooth_w.sum().clamp_min(1)

    # Jump kinematics evaluated on the posterior-responsible mode trajectory.
    dt = sub_ms.repeat_interleave(4, 1)[:, 1:]
    rate = (8 / dt.clamp_min(2)).unsqueeze(-1)
    vq = dp_true * rate

    jump = (features[..., SLIDER_START] == 0) & (w > 0)
    links = valid[:, 1:] & (w[:, :-1] > 0) & jump[:, 1:]
    switched = links & starts[:, 1:]
    # At a mode change the outgoing velocity starts at the incoming landing, not
    # the outgoing expert's hypothetical position on the previous segment.
    incoming = (means[:, :-1, :, -1].detach() * resp[:, :-1, :, None]).sum(2)
    v_weights = (eff_w * jump).repeat_interleave(4, 1)[:, 1:]
    v_weights[:, 3::4] *= links
    v_denom = v_weights.sum().clamp_min(1)
    a_weights = v_weights[:, 1:] * (v_weights[:, :-1] > 0)
    a_weights[:, 2::4] *= ~switched
    a_denom = a_weights.sum().clamp_min(1)
    # 0.04 R per 8 ms corresponds to 5 R/s. Preserve slow movement near a click.
    target_speed = vq.norm(dim=-1)
    log_speed = torch.log1p(target_speed / .04)
    pause_w = v_weights * (.04 / (.04 + target_speed))
    pause_loss = means.new_zeros(())

    resp_sub = resp.repeat_interleave(4, 1)[:, 1:]  # [B, T*4-1, K]
    vel_loss = means.new_zeros(())
    spd_loss = means.new_zeros(())
    acc_loss = means.new_zeros(())
    for k in range(NUM_MODES):
        dp_pred = ref_step + means[:, :, k].flatten(1, 2).diff(dim=1)
        outgoing = ref_step[:, 3::4] + means[:, 1:, k, 0] - incoming
        dp_pred[:, 3::4] = torch.where(switched[..., None], outgoing, dp_pred[:, 3::4])
        vp = dp_pred * rate
        rk = resp_sub[..., k]
        vel_loss = vel_loss + (F.smooth_l1_loss(vp, vq, beta=0.25, reduction="none").mean(-1) * rk * v_weights).sum()
        speed = vp.norm(dim=-1)
        spd_loss = spd_loss + (F.smooth_l1_loss(speed, target_speed, beta=0.2, reduction="none") * rk * v_weights).sum()
        pause = F.smooth_l1_loss(torch.log1p(speed / .04), log_speed, beta=.3, reduction="none")
        pause_loss = pause_loss + (pause * rk * pause_w).sum()
        acc_loss = acc_loss + (F.smooth_l1_loss(vp.diff(dim=1), vq.diff(dim=1), beta=0.25, reduction="none").mean(-1) * rk[:, 1:] * a_weights).sum()
    trajectory = trajectory + 0.35 * vel_loss / v_denom + 0.35 * spd_loss / v_denom + 0.2 * acc_loss / a_denom
    trajectory = trajectory + .15 * pause_loss / pause_w.sum().clamp_min(1)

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
