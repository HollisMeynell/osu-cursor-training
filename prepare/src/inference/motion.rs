//! Inference-only corrections. Keep the clock, training features and head positions unchanged.
use crate::alignment::Vec2;
use crate::trajectory::{Labels, Step};

fn ease(x: f64) -> f64 {
    let u = x.clamp(0., 1.);
    u * u * (3. - 2. * u)
}

// At a switch, the two heads may predict different positions for the same knot.
// Cancel only the component that would produce an abrupt change in velocity.
pub(super) fn bridge_modes(
    steps: &[Step],
    radius: f64,
    path: &mut [Labels],
    bounds: &[usize],
    modes: &[usize],
    outputs: &[Vec<f32>],
) {
    for (i, pair) in bounds.windows(2).enumerate().skip(1) {
        let (a, b) = (pair[0], pair[1]);
        if modes[a - 1] == modes[a] {
            continue;
        }
        let head = steps[a - 1].points[3];
        let near = |k: usize| k > 0 && head.q.dist(steps[k - 1].points[3].q) < 0.35 * radius;
        if near(bounds[i - 1]) || near(b) {
            continue;
        }
        let xy = |m| {
            let j: usize = 8 * m + 6;
            Vec2::new(outputs[a - 1][j].into(), outputs[a - 1][j + 1].into())
        };
        let diff = xy(modes[a - 1]).sub(xy(modes[a])).scale(radius);
        let before = steps[a - 1].restore(path[a - 1], radius);
        let after = steps[a].restore(path[a], radius)[0];
        let ratio = (after.time_real_ms - head.time) / (head.time - before[2].time_real_ms);
        let incoming = before[3].pos.sub(before[2].pos).scale(ratio);
        let kink = after.pos.sub(before[3].pos).sub(incoming);
        let factor = (-kink.dot(diff) / diff.len_sq().max(1.)).clamp(0., 1.);
        let width = (steps[b - 1].points[3].time - head.time).min(48.);
        for k in a..b {
            if steps[k].start >= head.time + width {
                break;
            }
            for (p, r) in steps[k].points.iter().zip(&mut path[k]) {
                let fade = 1. - ease((p.time - head.time) / width);
                let offset = diff.scale(factor * fade / radius);
                r[0] += offset.x as f32;
                r[1] += offset.y as f32;
            }
        }
    }
}

// Leave small deviations untouched. Compress only the excess over the inner
// radius, with a continuous derivative. Allow a wider exit on fast jumps.
fn follow_offset(r: [f32; 2], exit: f64) -> Vec2 {
    let delta = Vec2::new(r[0].into(), r[1].into());
    let distance = delta.len();
    let excess = (distance - 0.80).max(0.);
    delta.scale(-excess * excess / ((0.32 + 0.9 * exit + excess) * distance.max(0.8)))
}

pub(super) fn guide_sliders(steps: &[Step], path: &mut [Labels]) {
    let mut i = 0;
    while i < steps.len() {
        let first = &steps[i];
        let s = first.slider;
        if s[0] == 0. || s[3] != 0. || first.context[10] <= 1.6 {
            i += 1;
            continue;
        }
        let end = steps
            .partition_point(|v| v.points[3].time < first.start + f64::from(s[1]) * 1000. - 0.01);
        if end >= steps.len()
            || steps[end].slider[4] != 1.
            || steps[i..=end]
                .iter()
                .any(|v| v.context[0] != 0. || v.context[1] != 0.)
        {
            i += 1;
            continue;
        }
        let tail = steps[end].points[3].time;
        let width = (tail - first.start).min(60.);
        let speed = (f64::from(first.context[8]) / 4.).min(1.);
        let strength = ease((f64::from(first.context[10]) - 1.6) / 0.8);
        let mut carry = Vec2::default();
        for k in i..=end {
            for (p, r) in steps[k].points.iter().zip(&mut path[k]) {
                let exit = speed * ease(1. - (tail - p.time) / width);
                carry = follow_offset(*r, exit).scale(strength);
                r[0] += carry.x as f32;
                r[1] += carry.y as f32;
            }
        }
        // Fade the tail correction through the exit, stopping at the next head.
        let fade_ms = (f64::from(steps[end].context[5]) * 500.).min(56.);
        for k in end + 1..steps.len() {
            if steps[k].start >= tail + fade_ms || steps[k].slider[0] != 0. {
                break;
            }
            for (j, (p, r)) in steps[k].points.iter().zip(&mut path[k]).enumerate() {
                if j == 3 && (steps[k].context[0] != 0. || steps[k].context[1] != 0.) {
                    break;
                }
                let correction = carry.scale(1. - ease((p.time - tail) / fade_ms));
                r[0] += correction.x as f32;
                r[1] += correction.y as f32;
            }
        }
        i = end + 1;
    }
}

// Monotone cubic time map with fixed endpoints and independent entry/exit
// speeds. Resample the chosen path, never replace its shape with a new line.
fn warp(u: f64, start: f64, end: f64) -> f64 {
    u + u * (1. - u) * (u * end - (1. - u) * start)
}

pub(super) fn retime_jumps(steps: &[Step], radius: f64, path: &mut [Labels], heads: &[usize]) {
    let point = |k: usize| steps[k / 4].points[k % 4];
    let mut positions = Vec::new();
    for pair in heads.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let (first, last) = (point(a), point(b));
        let duration = last.time - first.time;
        let distance = first.q.dist(last.q) / radius;
        if !(65.0..=550.0).contains(&duration)
            || distance <= 1.25
            || steps[a / 4 + 1..=b / 4].iter().any(|v| v.slider[0] != 0.)
        {
            continue;
        }
        positions.clear();
        positions.extend((a..=b).map(|k| {
            let r = path[k / 4][k % 4];
            point(k)
                .q
                .add(Vec2::new(r[0].into(), r[1].into()).scale(radius))
        }));
        // Limit peak speed inflation on extreme jumps. Fast streams and
        // already slow endpoints need little or no extra easing.
        let amount = (0.36 + 0.46 * ((duration - 65.) / 85.).min(1.))
            * ease((duration - 65.) / 20.)
            * ease((550. - duration) / 300.)
            * ((distance - 1.25) / 1.2).min(1.)
            * (0.065 * duration / distance).min(1.);
        let weight = |i: usize, j: usize| {
            let speed = positions[i].dist(positions[j]) * 8.
                / (radius * (point(a + j).time - point(a + i).time));
            amount * ((speed - 0.04) / 0.06).clamp(0., 1.)
        };
        let start = weight(0, 1);
        let end = weight(b - a - 1, b - a);
        if start + end == 0. {
            continue;
        }
        let mut j = a;
        for k in a + 1..b {
            let p = point(k);
            let u = (p.time - first.time) / duration;
            let time = first.time + duration * warp(u, start, end);
            while j + 1 < b && point(j + 1).time < time {
                j += 1;
            }
            let t = (time - point(j).time) / (point(j + 1).time - point(j).time);
            let left = positions[j - a];
            let pos = left.add(positions[j + 1 - a].sub(left).scale(t));
            let r = pos.sub(p.q).scale(1. / radius);
            path[k / 4][k % 4] = [r.x as f32, r.y as f32];
        }
    }
}

// Combine the predicted bivariate Gaussian with a weak isotropic accuracy
// prior. This preserves the learned axes without letting uncertain jumps
// dominate the entire click distribution.
pub(super) fn sample_landing(head: &[f32], noise: f32, z: [f32; 2]) -> [f32; 2] {
    let scale = |v: f32| (v.max(0.) + (-v.abs()).exp().ln_1p() + 0.01) * noise;
    let sx = scale(head[2]);
    let sy = scale(head[3]);
    let prior = 0.45_f32.powi(2);
    let (a, b, c) = (
        sx * sx + prior,
        sy * sy + prior,
        0.95 * head[4].tanh() * sx * sy,
    );
    let inv = prior / (a * b - c * c);
    let (gx, gy, gxy) = (b * inv, a * inv, -c * inv);
    let l00 = (prior * (1. - gx)).max(0.).sqrt();
    let l10 = -prior * gxy / l00.max(1e-6);
    let l11 = (prior * (1. - gy) - l10 * l10).max(0.).sqrt();
    let x = gx * head[0] + gxy * head[1] + l00 * z[0];
    let y = gy * head[1] + gxy * head[0] + l10 * z[0] + l11 * z[1];
    // A soft tail avoids a pile-up at one exact radius.
    let r = x.hypot(y);
    let gain = if r > 0.7 {
        (0.7 + 0.38 * ((r - 0.7) / 0.38).tanh()) / r
    } else {
        1.
    };
    [x * gain, y * gain]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trajectory::Reference;

    fn straight() -> Vec<Step> {
        (0..6)
            .map(|i| Step {
                start: 32. * i as f64,
                points: std::array::from_fn(|j| {
                    let t = (4 * i + j + 1) as f64 * 8.;
                    Reference {
                        time: t,
                        q: Vec2::new(t, 0.),
                        incoming: Vec2::default(),
                        outgoing: Vec2::default(),
                    }
                }),
                slider: [0.; 24],
                context: [0.; 12],
                warmup: false,
            })
            .collect()
    }

    #[test]
    fn timing_is_monotone_and_keeps_landings() {
        let steps = straight();
        let mut path = vec![[[0.; 2]; 4]; steps.len()];
        retime_jumps(&steps, 32., &mut path, &[3, 19]);
        let x: Vec<_> = steps
            .iter()
            .zip(path)
            .flat_map(|(s, r)| s.restore(r, 32.))
            .map(|p| p.pos.x)
            .collect();
        assert_eq!((x[3], x[19]), (32., 160.));
        assert!(x.windows(2).all(|w| w[1] > w[0]));
        assert!(x[4] - x[3] < 5. && x[19] - x[18] < 5.);
        assert_eq!((x[2], x[20]), (24., 168.));
    }

    #[test]
    fn timing_leaves_stacks_and_slider_interiors_alone() {
        let mut steps = straight();
        let mut path = vec![[[0.1, -0.1]; 4]; steps.len()];
        let original = path.clone();
        steps[2].slider[0] = 1.;
        retime_jumps(&steps, 32., &mut path, &[3, 19]);
        assert_eq!(path, original);
        steps[2].slider[0] = 0.;
        steps[4].points[3].q = steps[0].points[3].q;
        retime_jumps(&steps, 32., &mut path, &[3, 19]);
        assert_eq!(path, original);
    }

    #[test]
    fn wide_slider_errors_fade_before_next_head() {
        let mut steps = straight();
        for (i, step) in steps.iter_mut().enumerate().take(4).skip(1) {
            step.slider[..5].copy_from_slice(&[1., 0.096, 1., (i - 1) as f32 / 3., i as f32 / 3.]);
            step.context[10] = 7.;
        }
        steps[3].context[5] = 0.064;
        steps[4].context[0] = 1.;
        let mut path = vec![[[4., 0.]; 4]; steps.len()];
        path[1][0] = [0.3, 0.2];
        guide_sliders(&steps, &mut path);
        assert_eq!(path[0][3], [4., 0.]);
        assert_eq!(path[1][0], [0.3, 0.2]);
        assert!(path[2][1][0] < 1.2);
        assert!(path[3][3][0] < path[4][0][0] && path[4][0][0] < path[4][2][0]);
        assert_eq!(path[4][3], [4., 0.]);
        assert_eq!(path[5][0], [4., 0.]);
    }

    #[test]
    fn expert_transition_cancels_a_jump_but_keeps_both_heads() {
        let steps = straight();
        let mut path = vec![[[0., 0.]; 4]; steps.len()];
        path[1..].fill([[0., 1.]; 4]);
        let mut outputs = vec![vec![0.; 40]; steps.len()];
        outputs[0][15] = 1.;
        bridge_modes(
            &steps,
            32.,
            &mut path,
            &[0, 1, 6],
            &[0, 1, 1, 1, 1, 1],
            &outputs,
        );
        assert_eq!(path[0][3], [0., 0.]);
        assert!(path[1][0][1] < 0.1);
        assert_eq!(path[5][3], [0., 1.]);
    }
}
