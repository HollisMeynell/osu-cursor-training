"""Inference-only motion corrections, shared semantics with prepare/src/inference/motion.rs."""
import torch


def ease(t):
    u = t.clamp(0, 1)
    return u.square() * (3 - 2 * u)


def bridge_modes(path, q, times, radius, means, bounds, modes):
    """Bridge only the component of expert disagreement that adds a velocity kink."""
    for i in range(1, len(modes)):
        if modes[i - 1] == modes[i]:
            continue
        prev, a, b = bounds[i - 1:i + 2]
        head = 4 * a - 1
        if (q[head] - q[b * 4 - 1]).norm() < .35 * radius:
            continue
        if prev and (q[head] - q[prev * 4 - 1]).norm() < .35 * radius:
            continue
        delta = (means[a - 1, modes[i - 1], -1] - means[a - 1, modes[i], -1]) * radius
        ratio = (times[head + 1] - times[head]) / (times[head] - times[head - 1])
        incoming = (path[head] - path[head - 1]) * ratio
        kink = path[head + 1] - path[head] - incoming
        factor = (-kink.dot(delta) / delta.square().sum().clamp_min(1)).clamp(0, 1)
        width = (times[b * 4 - 1] - times[head]).clamp_max(48)
        fade = 1 - ease((times[a * 4:b * 4] - times[head]) / width)
        path[a * 4:b * 4].add_(fade[:, None].to(path.dtype) * (factor * delta))


def guide_sliders(path, q, times, features):
    """Compress large errors relative to the smooth slider reference, then release on exit."""
    slider, context = features[:, 27:51], features[:, 51:63]
    starts = (slider[:, 0] > 0) & (slider[:, 3] == 0) & (context[:, 10] > 1.6)
    step_ends = times[3::4].contiguous()
    for i in torch.where(starts)[0].tolist():
        first = i * 4
        t0 = times[first - 1] if first else 0.
        end = int(torch.searchsorted(step_ends, t0 + slider[i, 1].double() * 1000 - .01))
        if end >= len(slider) or slider[end, 4] != 1 or context[i:end + 1, :2].any():
            continue
        stop = end * 4 + 4
        tail = times[stop - 1]
        strength = ease((context[i, 10] - 1.6) / .8)
        width = (tail - t0).clamp_max(60)
        exit_gain = (context[i, 8] / 4).clamp_max(1) * ease(1 - (tail - times[first:stop]) / width)
        delta = path[first:stop] - q[first:stop]
        distance = delta.norm(dim=-1) / features[i, 1]
        excess = (distance - .8).clamp_min(0)
        factor = -strength * excess.square() / ((.32 + .9 * exit_gain.to(path.dtype) + excess)
                                                * distance.clamp_min(.8))
        correction = factor[:, None] * delta
        path[first:stop].add_(correction)
        fade_ms = (context[end, 5] * 500).clamp_max(56)
        if fade_ms <= 0:
            continue
        for k in range(end + 1, len(slider)):
            if times[4*k - 1] >= tail + fade_ms or slider[k, 0] != 0:
                break
            fade = 1 - ease((times[4*k:4*k+4] - tail) / fade_ms)
            if context[k, :2].any():
                fade[-1] = 0
            path[4*k:4*k+4].add_(fade[:, None].to(path.dtype) * correction[-1])


def retime_jumps(path, q, times, features, heads):
    """Resample each uninterrupted jump with a monotone cubic time map."""
    if len(heads) < 2:
        return
    a, b = heads[:-1], heads[1:]
    radius = features[a // 4, 1]
    duration = times[b] - times[a]
    distance = (q[b] - q[a]).norm(dim=-1) / radius
    sliders = (features[:, 27] > 0).long().cumsum(0)[heads // 4]
    valid = (sliders.diff() == 0) & (duration >= 65) & (duration <= 550) & (distance > 1.25)
    if not valid.any():
        return
    amount = ((.36 + .46 * ((duration - 65) / 85).clamp(0, 1))
              * ease((duration - 65) / 20) * ease((550 - duration) / 300)
              * ((distance - 1.25) / 1.2).clamp(0, 1)
              * (.065 * duration / distance.clamp_min(1)).clamp_max(1))

    def weight(left):
        speed = (path[left + 1] - path[left]).norm(dim=-1) * 8 / (radius * (times[left + 1] - times[left]))
        return amount * ((speed - .04) / .06).clamp(0, 1)

    start, end = weight(a), weight(b - 1)
    idx = torch.arange(len(path), device=path.device)
    leg = (torch.searchsorted(heads, idx) - 1).clamp(0, len(a) - 1)
    interior = (idx > a[leg]) & (idx < b[leg]) & valid[leg] & ((start + end)[leg] > 0)
    leg = leg[interior]
    u = (times[interior] - times[a[leg]]) / duration[leg]
    warped = u + u * (1 - u) * (u * end[leg] - (1 - u) * start[leg])
    t = times[a[leg]] + duration[leg] * warped
    right = torch.searchsorted(times, t).clamp(1, len(times) - 1)
    left = right - 1
    blend = ((t - times[left]) / (times[right] - times[left])).to(path.dtype)
    path[interior] = torch.lerp(path[left], path[right], blend[:, None])

def sample_landings(mu, std, corr, noise, times, noise_ms, draws):
    """Correlate nearby clicks and combine the learned covariance with a 0.45R prior."""
    z = draws.clone()
    memory = torch.exp(-times.diff() / noise_ms).to(draws.dtype)
    fresh = (1 - memory.square()).clamp_min(0).sqrt()
    for i in range(1, len(z)):
        z[i] = memory[i-1] * z[i-1] + fresh[i-1] * draws[i]
    sx, sy = (std * noise).unbind(-1)
    prior = .45 ** 2
    a, b, c = sx.square() + prior, sy.square() + prior, corr * sx * sy
    inv = prior / (a*b - c.square())
    gx, gy, gxy = b*inv, a*inv, -c*inv
    l00 = (prior * (1 - gx)).clamp_min(0).sqrt()
    l10 = -prior * gxy / l00.clamp_min(1e-6)
    l11 = (prior * (1 - gy) - l10.square()).clamp_min(0).sqrt()
    x, y = mu.unbind(-1)
    point = torch.stack((gx*x + gxy*y + l00*z[:, 0],
                         gy*y + gxy*x + l10*z[:, 0] + l11*z[:, 1]), dim=-1)
    r = point.norm(dim=-1, keepdim=True)
    return point * ((.7 + .38 * ((r - .7).clamp_min(0) / .38).tanh()) / r.clamp_min(.7))
