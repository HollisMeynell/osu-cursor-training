//! Offline multi-scale dilated Conv1d + Bidirectional GRU. Tensor order matches trainer/export.py.
use crate::trajectory::{Labels, Step};

mod motion;

const RAW_DIM: usize = 63;
const F: usize = 65;
const H: usize = 128;
const K: usize = 5;
const SLIDER_IN: usize = 24;
const SLIDER_OUT: usize = 24;
const NUM_MODES: usize = 3;
const OUT: usize = NUM_MODES * 8 + 8 + NUM_MODES; // 35: 24 means + 4 scales + 4 rhos + 3 mode logits

struct Linear {
    weights: Vec<f32>,
    bias: Vec<f32>,
}

impl Linear {
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        self.weights
            .chunks_exact(x.len())
            .zip(&self.bias)
            .map(|(row, bias)| row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>() + bias)
            .collect()
    }
}

struct GruCell {
    input: Linear,
    recurrent: Linear,
}

impl GruCell {
    fn step(&self, x: &[f32], hidden: &mut [f32]) {
        let gi = self.input.apply(x);
        let gh = self.recurrent.apply(hidden);
        let h = hidden.len();
        let gate = |i: usize| 1.0 / (1.0 + (-(gi[i] + gh[i])).exp());
        for (i, prev) in hidden.iter_mut().enumerate() {
            let z = gate(h + i);
            let n = (gi[2 * h + i] + gate(i) * gh[2 * h + i]).tanh();
            *prev = (1. - z) * n + z * *prev;
        }
    }
}

pub struct Model {
    pub step_ms: f64,
    pub temperature: f32,
    pub mode_strength: f32,
    pub landing_strength: f32,
    pub landing_temperature: Option<f32>,
    pub noise_ms: f32,
    slider_encoder: Linear,
    conv_in: Linear,
    conv_mid: Linear,
    conv_far: Linear,
    gru_fwd: GruCell,
    gru_bwd: GruCell,
    head: Linear,
    landing: Linear,
    seed: u32,
}

fn silu(v: f32) -> f32 {
    v / (1. + (-v).exp())
}

fn smooth_sliders(steps: &[Step], radius: f64, path: &mut [Labels], drift: &[Labels]) {
    for (i, step) in steps.iter().enumerate().skip(1) {
        let s = step.slider;
        let repeat = s[2] >= 3. && step.context[10] < 1.6;
        let single = s[2] == 1. && s[1] > 0.12;
        if s[0] == 0. || s[3] != 0. || !(repeat || single) {
            continue;
        }
        let duration = f64::from(s[1]) * 1000.;
        // Average complete back-and-forth cycles on compact buzz sliders.
        let span = duration / f64::from(s[2]);
        let end = steps.partition_point(|v| v.points[3].time < step.start + duration - 0.01);
        if duration <= 0. || end >= steps.len() || steps[end].slider[4] != 1.
            || steps[i..end].iter().any(|v| v.context[0] != 0. || v.context[1] != 0.) {
            continue;
        }
        let time = |k: usize| steps[k / 4].points[k % 4].time;
        let first = i * 4 - 1;
        let last = end * 4 + 3;
        let mid = (first + last) / 2;
        let mut bias = drift[mid / 4][mid % 4].map(|x| 6. * x);
        let gain = ((s[1] - 0.12) / 0.33).clamp(0., 1.) / (bias[0].hypot(bias[1]) / 0.65).max(1.);
        bias = bias.map(|v| if single { v * gain } else { 0. });
        let origin = steps[i - 1].points[3].q;
        let mut times = Vec::with_capacity(last - first + 1);
        let mut positions = Vec::with_capacity(last - first + 1);
        for k in first..=last {
            let q = steps[k / 4].points[k % 4].q;
            let p = path[k / 4][k % 4];
            let xy = [p[0] + ((q.x - origin.x) / radius) as f32,
                      p[1] + ((q.y - origin.y) / radius) as f32];
            positions.push(xy);
            times.push(time(k));
        }
        // Detect actual oscillation, excluding the approach and the exit. A
        // short span alone does not imply that the cursor needs a strong filter.
        let buzz = if repeat && s[2] >= 4. && span <= 100. && step.context[10] <= 1.4 {
            let a = times.partition_point(|&t| t < times[0] + (span * 0.5).min(40.) - 0.001);
            let b = times.partition_point(|&t| t <= times[0] + duration - span + 0.001);
            let dist = |p: [f32; 2], q: [f32; 2]| (p[0] - q[0]).hypot(p[1] - q[1]);
            b > a + 2 && positions[a..b].windows(2).map(|w| dist(w[0], w[1])).sum::<f32>()
                - dist(positions[a], positions[b - 1]) > 0.5 * duration as f32 / 100.
        } else {
            false
        };
        let width = if buzz { 2. * span } else if repeat { span.min(100.) } else { (duration * 0.14).min(56.) };
        let strength = if repeat { ((1.6 - step.context[10]) / 0.5).clamp(0., 1.) } else { 0.7 };
        let (lo, hi) = if repeat {
            let lo = times.partition_point(|&v| v < times[0] + (width * 0.5).min(40.) - 0.001);
            let exit_ms = if buzz { span } else {
                (width * 0.75).min(60.) * f64::from((1. - step.context[8] / 4.).clamp(0., 1.))
            };
            let hi = times.partition_point(|&v| v <= time(last) - exit_ms + 0.001);
            (lo, hi)
        } else {
            (0, times.len())
        };
        if lo >= hi {
            continue;
        }
        for (j, &t) in times.iter().enumerate() {
            let left = times.partition_point(|&v| v < t - width + 0.001).clamp(lo, hi - 1);
            let right = times.partition_point(|&v| v < t + width + 0.001).clamp(lo + 1, hi);
            let mut delta = [0f32; 2];
            let mut total = 0.;
            for n in left..right {
                let u = ((times[n] - t) / width) as f32;
                let w = if buzz { (1. - u.abs()).max(0.) } else if repeat { 1. } else { (1. - u * u).max(0.).powi(2) };
                total += w;
                for d in 0..2 {
                    delta[d] += w * (positions[n][d] - positions[j][d]);
                }
            }
            let delta = delta.map(|v| v / total.max(1.));
            let edge_ms = (t - times[0]).min(time(last) - t);
            let edge = (edge_ms / width).clamp(0., 1.) as f32;
            let ramp = (edge_ms / (0.4 * duration).min(180.)).clamp(0., 1.) as f32;
            let follow = delta[0].hypot(delta[1]);
            let gain = if buzz { 1. } else { strength * (1. - (follow / 0.55).powi(4)).clamp(0., 1.) };
            let blend = gain * edge * edge * (3. - 2. * edge);
            let k = first + j;
            for d in 0..2 {
                let mut correction = blend * delta[d];
                if buzz {
                    // Crossfade from the actual endpoints, not the oscillating raw path.
                    let endpoint = if j * 2 < times.len() { positions[0] } else { positions[positions.len() - 1] };
                    correction += (1. - blend) * (endpoint[d] - positions[j][d]);
                }
                path[k / 4][k % 4][d] += correction + ramp * ramp * (3. - 2. * ramp) * bias[d];
            }
        }
    }
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &byte in bytes {
        crc ^= byte as u32;
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb88320 & 0u32.wrapping_sub(crc & 1));
        }
    }
    !crc
}

fn geometry(raw: &[[f32; RAW_DIM]], encoder: &Linear) -> Vec<Vec<f32>> {
    let mut prev = [0.; 2];
    raw.iter()
        .enumerate()
        .map(|(i, x)| {
            if i == 0 {
                prev = [x[3], x[4]];
            }
            let mut row = vec![0.; F];
            row[..5].copy_from_slice(&[
                x[0] / 64.,
                x[1] / 32.,
                x[2] / 1000.,
                (x[21] - 256.) / 192.,
                (x[22] - 192.) / 192.,
            ]);
            for j in 0..4 {
                let base = 3 + j * 6;
                for d in 0..2 {
                    row[5 + j * 2 + d] = (x[base + d] - prev[d]) / x[1];
                }
                row[13 + j * 4..17 + j * 4].copy_from_slice(&x[base + 2..base + 6]);
            }
            // Context features (12 floats) at [29..41]
            row[29..41].copy_from_slice(&x[51..63]);
            // Encoded slider features (24 floats) at [41..65], gated by is_slider (x[27])
            if x[27] != 0. {
                for (dst, v) in row[41..65].iter_mut().zip(encoder.apply(&x[27..51])) {
                    *dst = x[27] * silu(v);
                }
            }
            prev = [x[21], x[22]];
            row
        })
        .collect()
}

fn conv1d_dilated(seq: &[Vec<f32>], layer: &Linear, in_ch: usize, dilation: usize) -> Vec<Vec<f32>> {
    let pad = (K / 2) * dilation;
    let mut window = vec![0f32; in_ch * K];
    (0..seq.len())
        .map(|t| {
            window.fill(0.);
            for tap in 0..K {
                if let Some(idx) = (t + tap * dilation).checked_sub(pad)
                    && let Some(row) = seq.get(idx)
                {
                    for (c, v) in row.iter().enumerate() {
                        window[c * K + tap] = *v;
                    }
                }
            }
            let mut out = layer.apply(&window);
            for v in &mut out {
                *v = silu(*v);
            }
            out
        })
        .collect()
}

impl Model {
    pub fn from_bytes(data: &[u8]) -> Result<Self, &'static str> {
        const COUNT: usize = SLIDER_OUT * (SLIDER_IN + 1)
            + H * (F * K + 1)
            + H * (H * K + 1)
            + H * (H * K + 1)
            + 2 * 6 * H * (H + 1)
            + (OUT + 5) * (2 * H + 1);
        if data.len() != 16 + 4 * COUNT || &data[..8] != b"OSUCM006" {
            return Err("expected cursor-bi-v3 model (OSUCM006), run just train-all first");
        }
        let ms = u32::from_le_bytes(data[8..12].try_into().unwrap());
        let payload = &data[16..];
        if !matches!(ms, 32 | 64)
            || crc32(payload) != u32::from_le_bytes(data[12..16].try_into().unwrap())
        {
            return Err("invalid step or model CRC");
        }
        let mut floats = payload
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&v| f32::from_le_bytes(v));
        if floats.clone().any(|x| !x.is_finite()) {
            return Err("non-finite weights");
        }
        let mut take = |n| floats.by_ref().take(n).collect::<Vec<_>>();
        let slider_encoder = Linear {
            weights: take(SLIDER_OUT * SLIDER_IN),
            bias: take(SLIDER_OUT),
        };
        let conv_in = Linear {
            weights: take(H * F * K),
            bias: take(H),
        };
        let conv_mid = Linear {
            weights: take(H * H * K),
            bias: take(H),
        };
        let conv_far = Linear {
            weights: take(H * H * K),
            bias: take(H),
        };
        let mut take_gru = || {
            let wi = take(3 * H * H);
            let wh = take(3 * H * H);
            let bi = take(3 * H);
            let bh = take(3 * H);
            GruCell {
                input: Linear { weights: wi, bias: bi },
                recurrent: Linear { weights: wh, bias: bh },
            }
        };
        let gru_fwd = take_gru();
        let gru_bwd = take_gru();
        let head = Linear {
            weights: take(OUT * 2 * H),
            bias: take(OUT),
        };
        let landing = Linear {
            weights: take(5 * 2 * H),
            bias: take(5),
        };
        Ok(Self {
            step_ms: ms.into(),
            temperature: 0.,
            mode_strength: 0.,
            landing_strength: 1.,
            landing_temperature: None,
            noise_ms: 80.,
            slider_encoder,
            conv_in,
            conv_mid,
            conv_far,
            gru_fwd,
            gru_bwd,
            head,
            landing,
            seed: 42,
        })
    }

    fn forward(&mut self, raw: &[[f32; RAW_DIM]]) -> Vec<Vec<f32>> {
        let features = geometry(raw, &self.slider_encoder);
        let h1 = conv1d_dilated(&features, &self.conv_in, F, 1);
        let mut h2 = conv1d_dilated(&h1, &self.conv_mid, H, 3);
        for (dst, src) in h2.iter_mut().zip(&h1) {
            for (a, b) in dst.iter_mut().zip(src) {
                *a += *b;
            }
        }
        let mut h3 = conv1d_dilated(&h2, &self.conv_far, H, 9);
        for (dst, src) in h3.iter_mut().zip(&h2) {
            for (a, b) in dst.iter_mut().zip(src) {
                *a += *b;
            }
        }

        let t_len = h3.len();
        let mut fwd_states = Vec::with_capacity(t_len);
        let mut hf = vec![0f32; H];
        for row in &h3 {
            self.gru_fwd.step(row, &mut hf);
            fwd_states.push(hf.clone());
        }

        let mut bwd_states = vec![Vec::new(); t_len];
        let mut hb = vec![0f32; H];
        for t in (0..t_len).rev() {
            self.gru_bwd.step(&h3[t], &mut hb);
            bwd_states[t] = hb.clone();
        }

        let mut cat = vec![0f32; 2 * H];
        (0..t_len)
            .map(|t| {
                cat[..H].copy_from_slice(&fwd_states[t]);
                cat[H..].copy_from_slice(&bwd_states[t]);
                let mut output = self.head.apply(&cat);
                output.extend(self.landing.apply(&cat));
                output
            })
            .collect()
    }

    fn uniform(&mut self) -> f64 {
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 17;
        self.seed ^= self.seed << 5;
        (f64::from(self.seed) + 0.5) / 4294967296.
    }

    pub fn predict(&mut self, steps: &[Step], radius: f64, preempt: f64, notes: &[f64]) -> Vec<Labels> {
        if steps.is_empty() {
            return Vec::new();
        }
        let raw: Vec<_> = steps
            .iter()
            .map(|s| {
                let mut x = [0f32; RAW_DIM];
                x[..3].copy_from_slice(&[
                    (s.points[3].time - s.start) as f32,
                    radius as f32,
                    preempt as f32,
                ]);
                for (chunk, p) in x[3..27].as_chunks_mut::<6>().0.iter_mut().zip(&s.points) {
                    for (pair, v) in chunk.as_chunks_mut::<2>().0.iter_mut().zip([p.q, p.incoming, p.outgoing]) {
                        *pair = [v.x as f32, v.y as f32];
                    }
                }
                x[27..51].copy_from_slice(&s.slider);
                x[51..63].copy_from_slice(&s.context);
                x
            })
            .collect();
        let outputs = self.forward(&raw);
        let t_len = steps.len();
        // Pick one consistent trajectory mode per note-to-note segment.
        let mut bounds = vec![0usize];
        for &t in notes {
            let k = steps.partition_point(|s| s.points[3].time < t - 0.01);
            if k + 1 < t_len && k + 1 > *bounds.last().unwrap()
                && steps[k].points.iter().any(|p| (p.time - t).abs() <= 0.01) {
                bounds.push(k + 1);
            }
        }
        if *bounds.last().unwrap() != t_len {
            bounds.push(t_len);
        }
        let mut chosen: Vec<Labels> = vec![[[0f32; 2]; 4]; t_len];
        let mut modes = vec![0usize; t_len];
        for seg in bounds.windows(2) {
            let (seg_a, seg_b) = (seg[0], seg[1]);
            if seg_a >= seg_b {
                continue;
            }
            let mode = {
                let mut avg = [0f32; NUM_MODES];
                for y in &outputs[seg_a..seg_b] {
                    for m in 0..NUM_MODES {
                        avg[m] += y[NUM_MODES * 8 + 8 + m];
                    }
                }
                let inv = 1.0 / (seg_b - seg_a) as f32;
                for v in &mut avg {
                    *v *= inv;
                }
                let mode_temp = self.temperature * self.mode_strength;
                if mode_temp == 0. {
                    avg.iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .map_or(0, |(idx, _)| idx)
                } else {
                    let max_v = avg.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut probs = [0f64; NUM_MODES];
                    let mut sum = 0.0;
                    for m in 0..NUM_MODES {
                        probs[m] = f64::from(((avg[m] - max_v) / mode_temp).exp());
                        sum += probs[m];
                    }
                    let mut u = self.uniform() * sum;
                    let mut picked = NUM_MODES - 1;
                    for m in 0..NUM_MODES {
                        u -= probs[m];
                        if u <= 0.0 {
                            picked = m;
                            break;
                        }
                    }
                    picked
                }
            };
            modes[seg_a..seg_b].fill(mode);
            for i in seg_a..seg_b {
                let y = &outputs[i];
                for j in 0..4 {
                    chosen[i][j] = [y[mode * 8 + j * 2], y[mode * 8 + j * 2 + 1]];
                }
            }
        }
        let mut z = [0f32; 2];
        let mut drift = vec![[[0.; 2]; 4]; t_len];
        // Apply optional drift before anchoring so it cannot move a sampled landing.
        // Gate OU drift by reference motion speed so stacked/stationary notes stay steady.
        if self.temperature > 0. {
            let mut prev_q = steps[0].points[0].q;
            for (i, (y, c)) in outputs.iter().zip(chosen.iter_mut()).enumerate() {
                let dt_sub = (raw[i][0] / 4.).max(1.);
                for j in 0..4 {
                    let q = steps[i].points[j].q;
                    let speed_r = (q.dist(prev_q) / radius) as f32 / (dt_sub / 100.);
                    let motion_gate = (speed_r / 0.5).clamp(0., 1.);
                    prev_q = q;
                    let r = if i == 0 && j == 0 {
                        0.
                    } else {
                        (-raw[i][0] / 4. / self.noise_ms).exp()
                    };
                    let mag = (-2. * self.uniform().ln()).sqrt();
                    let angle = std::f64::consts::TAU * self.uniform();
                    let raw_s = y[NUM_MODES * 8 + j];
                    let scale = raw_s.max(0.) + (-raw_s.abs()).exp().ln_1p() + 0.01;
                    for (d, e) in [angle.cos(), angle.sin()].into_iter().enumerate() {
                        z[d] = r * z[d] + (1. - r * r).sqrt() * (mag * e) as f32;
                        drift[i][j][d] = self.temperature * scale * z[d];
                        c[j][d] += motion_gate * drift[i][j][d];
                    }
                }
            }
        }
        // Sample in radius units. Step::restore applies the actual CS radius once.
        let mut anchors = vec![(steps[0].start, [0f32; 2])];
        let mut stacks = Vec::new();
        let mut heads = Vec::with_capacity(notes.len());
        {
            let mut prev_note: Option<(usize, crate::alignment::Vec2, [f32; 2])> = None;
            let mut latent = [0.; 2];
            for &t in notes {
                if t <= anchors.last().unwrap().0 {
                    continue;
                }
                let k = steps.partition_point(|s| s.points[3].time < t - 0.01);
                let Some(step) = steps.get(k) else { break };
                let Some(j) = step.points.iter().position(|p| (p.time - t).abs() <= 0.01) else {
                    continue;
                };
                heads.push(k * 4 + j);
                let head = &outputs[k][OUT..];
                let pos = step.points[j].q;
                let noise = self.landing_temperature.unwrap_or(self.temperature) * self.landing_strength;
                let mut target = [head[0], head[1]];
                if noise > 0. {
                    let mag = (-2. * self.uniform().ln()).sqrt() as f32;
                    let angle = std::f64::consts::TAU * self.uniform();
                    let fresh = [mag * angle.cos() as f32, mag * angle.sin() as f32];
                    let memory = if prev_note.is_some() {
                        (-((t - anchors.last().unwrap().0) as f32) / self.noise_ms).exp()
                    } else { 0. };
                    for d in 0..2 {
                        latent[d] = memory * latent[d] + (1. - memory * memory).sqrt() * fresh[d];
                    }
                    target = motion::sample_landing(head, noise, latent);
                } else {
                    let gain = 0.8 / target[0].hypot(target[1]).max(0.8);
                    target = target.map(|v| v * gain);
                }
                if let Some((prev_idx, prev, offset)) = prev_note {
                    let gap = (t - anchors.last().unwrap().0) as f32;
                    let dist = (pos.dist(prev) / radius) as f32;
                    if gap < 250. && dist < 0.35 && steps[prev_idx / 4 + 1..k + 1].iter().all(|v| v.slider[0] == 0.) {
                        let held = [offset[0] + ((prev.x - pos.x) / radius) as f32,
                                    offset[1] + ((prev.y - pos.y) / radius) as f32];
                        let carry = (1. - dist / 0.35).clamp(0., 1.) * ((250. - gap) / 100.).clamp(0., 1.)
                            * ((0.85 - held[0].hypot(held[1])) / 0.45).clamp(0., 1.);
                        stacks.push((prev_idx, k * 4 + j, carry));
                        for d in 0..2 {
                            target[d] += carry * (held[d] - target[d]);
                        }
                    }
                }
                prev_note = Some((k * 4 + j, pos, target));
                anchors.push((t, std::array::from_fn(|d| target[d] - chosen[k][j][d])));
            }
        }
        let mut a = 0;
        let mut path: Vec<Labels> = chosen
            .into_iter()
            .enumerate()
            .map(|(i, c)| {
                std::array::from_fn(|j| {
                    let t = steps[i].points[j].time;
                    while a + 1 < anchors.len() && anchors[a + 1].0 <= t {
                        a += 1;
                    }
                    let (start, left) = anchors[a];
                    let mut pos = [c[j][0] + left[0], c[j][1] + left[1]];
                    if let Some(&(end, right)) = anchors.get(a + 1) {
                        let u = ((t - start) / (end - start)) as f32;
                        let blend = u * u * (3. - 2. * u);
                        for d in 0..2 {
                            pos[d] += blend * (right[d] - left[d]);
                        }
                    }
                    pos
                })
            })
            .collect();
        for (a, b, carry) in stacks {
            let start = &steps[a / 4].points[a % 4];
            let end = &steps[b / 4].points[b % 4];
            let left = path[a / 4][a % 4];
            let right = path[b / 4][b % 4];
            for k in a + 1..b {
                let p = &steps[k / 4].points[k % 4];
                let u = ((p.time - start.time) / (end.time - start.time)) as f32;
                let blend = u * u * (3. - 2. * u);
                let q = [(start.q.x, end.q.x, p.q.x), (start.q.y, end.q.y, p.q.y)];
                for (d, (x, y, v)) in q.into_iter().enumerate() {
                    let chord = left[d] + blend * (right[d] - left[d])
                        + ((x - v + f64::from(blend) * (y - x)) / radius) as f32;
                    let value = &mut path[k / 4][k % 4][d];
                    *value += carry * (chord - *value);
                }
            }
        }
        motion::bridge_modes(steps, radius, &mut path, &bounds, &modes, &outputs);
        smooth_sliders(steps, radius, &mut path, &drift);
        motion::guide_sliders(steps, &mut path);
        // Filter absolute positions at the actual knot times. Preserve note anchors.
        let point = |k: usize| &steps[k / 4].points[k % 4];
        let mut a = 1;
        let mut prev = path[0][0];
        for k in 1..t_len * 4 - 1 {
            let (l, p, r) = (point(k - 1), point(k), point(k + 1));
            let next = path[(k + 1) / 4][(k + 1) % 4];
            let cur = &mut path[k / 4][k % 4];
            let old = *cur;
            while a < anchors.len() && anchors[a].0 < p.time - 0.01 {
                a += 1;
            }
            if a == anchors.len() || anchors[a].0 > p.time + 0.01 {
                let u = (p.time - l.time) / (r.time - l.time);
                let q = l.q.add(r.q.sub(l.q).scale(u)).sub(p.q).scale(1. / radius);
                for (d, offset) in [q.x, q.y].into_iter().enumerate() {
                    let chord = prev[d] + u as f32 * (next[d] - prev[d]) + offset as f32;
                    cur[d] += 0.5 * (chord - old[d]);
                }
            }
            prev = old;
        }
        motion::retime_jumps(steps, radius, &mut path, &heads);
        path
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_bad_model() {
        assert!(Model::from_bytes(b"OSUCM004").is_err());
        assert_eq!(crc32(b"123456789"), 0xcbf43926);
    }

    #[test]
    #[ignore = "requires an exported model directory in PREVIEW_MODEL"]
    fn matches_export_reference() {
        let dir = std::path::PathBuf::from(std::env::var_os("PREVIEW_MODEL").unwrap());
        let mut model = Model::from_bytes(&std::fs::read(dir.join("model.bin")).unwrap()).unwrap();
        let refs: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("reference_io.json")).unwrap()).unwrap();
        let raw: Vec<[f32; RAW_DIM]> = serde_json::from_value::<Vec<Vec<f32>>>(refs["inputs"].clone())
            .unwrap()
            .into_iter()
            .map(|row| row.try_into().unwrap())
            .collect();
        let expected: Vec<Vec<f32>> = serde_json::from_value(refs["outputs"].clone()).unwrap();
        let actual = model.forward(&raw);
        assert!(!actual.is_empty());
        assert_eq!(actual.len(), expected.len());
        for (a, b) in actual.iter().zip(expected) {
            assert_eq!(a.len(), b.len());
            for (x, y) in a.iter().zip(b) {
                assert!((x - y).abs() < 1e-4, "mismatch: {x} vs {y}");
            }
        }
    }
}
