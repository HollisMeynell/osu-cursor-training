//! Offline multi-scale dilated Conv1d + Bidirectional GRU. Tensor order matches trainer/export.py.
use crate::trajectory::{Labels, Step};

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
    pub landing_strength: f32,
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
            temperature: 0.15,
            landing_strength: 0.5,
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
            if k + 1 < t_len && k + 1 > *bounds.last().unwrap() {
                bounds.push(k + 1);
            }
        }
        if *bounds.last().unwrap() != t_len {
            bounds.push(t_len);
        }
        let mut chosen: Vec<Labels> = vec![[[0f32; 2]; 4]; t_len];
        let mut prev_mode: Option<usize> = None;
        let mut prev_seg_end_q: Option<crate::alignment::Vec2> = None;
        for seg in bounds.windows(2) {
            let (seg_a, seg_b) = (seg[0], seg[1]);
            if seg_a >= seg_b {
                continue;
            }
            let seg_end_q = steps[seg_b - 1].points[3].q;
            let is_stack_seg = prev_seg_end_q
                .is_some_and(|pq| seg_end_q.dist(pq) / radius <= 0.35);
            let mode = if is_stack_seg && let Some(pm) = prev_mode {
                pm
            } else {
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
                if self.temperature == 0. {
                    avg.iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .map_or(0, |(idx, _)| idx)
                } else {
                    let max_v = avg.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut probs = [0f64; NUM_MODES];
                    let mut sum = 0.0;
                    for m in 0..NUM_MODES {
                        probs[m] = f64::from((avg[m] - max_v).exp());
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
            prev_mode = Some(mode);
            prev_seg_end_q = Some(seg_end_q);
            for i in seg_a..seg_b {
                let y = &outputs[i];
                for j in 0..4 {
                    chosen[i][j] = [y[mode * 8 + j * 2], y[mode * 8 + j * 2 + 1]];
                }
            }
        }
        let mut z = [0f32; 2];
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
                        c[j][d] += self.temperature * motion_gate * scale * z[d];
                    }
                }
            }
        }
        // Sample in radius units. Step::restore applies the actual CS radius once.
        // Correlate landing noise across closely stacked notes so stationary stacks don't jitter.
        let mut anchors = vec![(steps[0].start, [0f32; 2])];
        if self.landing_strength > 0. {
            let mut prev_note: Option<(crate::alignment::Vec2, [f32; 2])> = None;
            for &t in notes {
                if t <= anchors.last().unwrap().0 {
                    continue;
                }
                let k = steps.partition_point(|s| s.points[3].time < t - 0.01);
                let Some(step) = steps.get(k) else { break };
                let Some(j) = step.points.iter().position(|p| (p.time - t).abs() <= 0.01) else {
                    continue;
                };
                let head = &outputs[k][OUT..];
                let corr = 0.95 * head[4].tanh();
                let mag = (-2. * self.uniform().ln()).sqrt() as f32;
                let angle = std::f64::consts::TAU * self.uniform();
                let x = mag * angle.cos() as f32;
                let fresh = [x, corr * x + (1. - corr * corr).sqrt() * mag * angle.sin() as f32];
                let pos = step.points[j].q;
                let noise = if let Some((prev_pos, prev_noise)) = prev_note {
                    let dist_r = (pos.dist(prev_pos) / radius) as f32;
                    let rho_stack = if dist_r <= 0.35 {
                        1.0
                    } else {
                        (-(dist_r - 0.35) / 0.5).exp()
                    };
                    let s = (1. - rho_stack * rho_stack).max(0.).sqrt();
                    [
                        rho_stack * prev_noise[0] + s * fresh[0],
                        rho_stack * prev_noise[1] + s * fresh[1],
                    ]
                } else {
                    fresh
                };
                prev_note = Some((pos, noise));
                anchors.push((
                    t,
                    std::array::from_fn(|d| {
                        let v = head[d + 2];
                        let scale = v.max(0.) + (-v.abs()).exp().ln_1p() + 0.01;
                        head[d] + self.landing_strength * scale * noise[d] - chosen[k][j][d]
                    }),
                ));
            }
        }
        let mut a = 0;
        chosen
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
            .collect()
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
