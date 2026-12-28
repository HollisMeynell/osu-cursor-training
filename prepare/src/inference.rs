//! Offline temporal convolution + GRU. Tensor order matches trainer/export.py.
use crate::trajectory::{Labels, Step};

const H: usize = 64;
const F: usize = 45;
const K: usize = 7;
const OUT: usize = 16;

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

pub struct Model {
    pub step_ms: f64,
    pub temperature: f32,
    pub landing_strength: f32,
    pub noise_ms: f32,
    context: Linear,
    input: Linear,
    recurrent: Linear,
    head: Linear,
    landing: Linear,
    slider_encoder: Linear,
    hidden: Vec<f32>,
    seed: u32,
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

fn geometry(raw: &[[f32; 51]], encoder: &Linear) -> Vec<[f32; F]> {
    let mut prev = [0.; 2];
    raw.iter()
        .enumerate()
        .map(|(i, x)| {
            if i == 0 {
                prev = [x[3], x[4]];
            }
            let mut row = [0.; F];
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
            if x[27] != 0. {
                for (dst, v) in row[29..].iter_mut().zip(encoder.apply(&x[27..])) {
                    *dst = x[27] * v / (1. + (-v).exp());
                }
            }
            prev = [x[21], x[22]];
            row
        })
        .collect()
}

impl Model {
    pub fn from_bytes(data: &[u8]) -> Result<Self, &'static str> {
        const COUNT: usize = H * (F * K + 1) + 6 * H * (H + 1) + (OUT + 5) * (H + 1) + 16 * 25;
        if data.len() != 16 + 4 * COUNT || &data[..8] != b"OSUCM004" {
            return Err("expected continuous cursor model, run just train-all first");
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
        let context = Linear {
            weights: take(H * F * K),
            bias: take(H),
        };
        let wi = take(3 * H * H);
        let wh = take(3 * H * H);
        Ok(Self {
            step_ms: ms.into(),
            temperature: 0.,
            landing_strength: 0.5,
            noise_ms: 100.,
            context,
            input: Linear {
                weights: wi,
                bias: take(3 * H),
            },
            recurrent: Linear {
                weights: wh,
                bias: take(3 * H),
            },
            head: Linear {
                weights: take(OUT * H),
                bias: take(OUT),
            },
            landing: Linear {
                weights: take(5 * H),
                bias: take(5),
            },
            slider_encoder: Linear {
                weights: take(16 * 24),
                bias: take(16),
            },
            hidden: vec![0.; H],
            seed: 42,
        })
    }

    fn forward(&mut self, raw: &[[f32; 51]]) -> Vec<Vec<f32>> {
        self.hidden.fill(0.);
        let features = geometry(raw, &self.slider_encoder);
        (0..raw.len())
            .map(|t| {
                // PyTorch Conv1d is cross-correlation with [out, channel, tap] weights.
                let mut window = [0.; F * K];
                for tap in 0..K {
                    if let Some(row) = (t + tap).checked_sub(K / 2).and_then(|i| features.get(i)) {
                        for (c, v) in row.iter().enumerate() {
                            window[c * K + tap] = *v;
                        }
                    }
                }
                let mut x = self.context.apply(&window);
                for v in &mut x {
                    *v /= 1. + (-*v).exp();
                }
                let gi = self.input.apply(&x);
                let gh = self.recurrent.apply(&self.hidden);
                let h = self.hidden.len();
                let gate = |i: usize| 1.0 / (1.0 + (-(gi[i] + gh[i])).exp());
                for (i, prev) in self.hidden.iter_mut().enumerate() {
                    let z = gate(h + i);
                    let n = (gi[2 * h + i] + gate(i) * gh[2 * h + i]).tanh();
                    *prev = (1. - z) * n + z * *prev;
                }
                let mut output = self.head.apply(&self.hidden);
                output.extend(self.landing.apply(&self.hidden));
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
                let mut x = [0f32; 51];
                x[27..].copy_from_slice(&s.slider);
                x[..3].copy_from_slice(&[
                    (s.points[3].time - s.start) as f32,
                    radius as f32,
                    preempt as f32,
                ]);
                for (chunk, p) in x[3..].chunks_exact_mut(6).zip(&s.points) {
                    for (pair, v) in chunk.chunks_exact_mut(2).zip([p.q, p.incoming, p.outgoing]) {
                        pair.copy_from_slice(&[v.x as f32, v.y as f32]);
                    }
                }
                x
            })
            .collect();
        let mut z = [0f32; 2];
        let mut outputs = self.forward(&raw);
        // Apply optional drift before anchoring so it cannot move a sampled landing.
        if self.temperature > 0. {
            for (i, y) in outputs.iter_mut().enumerate() {
                for (j, p) in y[..OUT].chunks_exact_mut(4).enumerate() {
                    let r = if i == 0 && j == 0 { 0. } else {
                        (-raw[i][0] / 4. / self.noise_ms).exp()
                    };
                    let mag = (-2. * self.uniform().ln()).sqrt();
                    let angle = std::f64::consts::TAU * self.uniform();
                    let scale = p[2].max(0.) + (-p[2].abs()).exp().ln_1p() + 0.01;
                    for (d, e) in [angle.cos(), angle.sin()].into_iter().enumerate() {
                        z[d] = r * z[d] + (1. - r * r).sqrt() * (mag * e) as f32;
                        p[d] += self.temperature * scale * z[d];
                    }
                }
            }
        }
        // Sample in radius units. Step::restore applies the actual CS radius once.
        let mut anchors = vec![(steps[0].start, [0f32; 2])];
        if self.landing_strength > 0. {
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
                let noise = [x, corr * x + (1. - corr * corr).sqrt() * mag * angle.sin() as f32];
                anchors.push((t, std::array::from_fn(|d| {
                    let v = head[d + 2];
                    let scale = v.max(0.) + (-v.abs()).exp().ln_1p() + 0.01;
                    head[d] + self.landing_strength * scale * noise[d] - outputs[k][4 * j + d]
                })));
            }
        }
        let mut a = 0;
        let mut labels: Vec<Labels> = outputs
            .into_iter()
            .enumerate()
            .map(|(i, y)| {
                std::array::from_fn(|j| {
                    let p = &y[j * 4..j * 4 + 4];
                    let t = steps[i].points[j].time;
                    while a + 1 < anchors.len() && anchors[a + 1].0 <= t {
                        a += 1;
                    }
                    let (start, left) = anchors[a];
                    let mut pos = [p[0] + left[0], p[1] + left[1]];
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
        smooth_jumps(&mut labels, &raw, steps, notes);
        labels
    }
}

// Match trainer/model.py: interpolate in playfield space on the actual time grid.
fn smooth_jumps(labels: &mut [Labels], raw: &[[f32; 51]], steps: &[Step], notes: &[f64]) {
    let points = labels.as_flattened_mut();
    let mut next = points.to_vec();
    let mut updates = Vec::new();
    for i in 1..points.len().saturating_sub(1) {
        let row = &raw[i / 4];
        let t = steps[i / 4].points[i % 4].time;
        let n = notes.partition_point(|&head| head < t - 0.01);
        if row[27] > 0. || notes.get(n).is_some_and(|&head| head <= t + 0.01) {
            continue;
        }
        let left = row[0] / 4.;
        let right = raw[(i + 1) / 4][0] / 4.;
        if left <= 0. || right <= 0. {
            continue;
        }
        let u = left / (left + right);
        let weight = (64. / (left * right).max(1.)).min(0.5);
        // Convert the reference's deviation from the line into radius units.
        let q = |k: usize, d: usize| raw[k / 4][3 + 6 * (k % 4) + d];
        let correction: [f32; 2] = std::array::from_fn(|d| {
            (q(i - 1, d) + u * (q(i + 1, d) - q(i - 1, d)) - q(i, d)) / row[1]
        });
        updates.push((i, u, weight, correction));
    }
    for _ in 0..6 {
        for &(i, u, weight, correction) in &updates {
            for (d, offset) in correction.into_iter().enumerate() {
                let a = points[i - 1][d];
                let line = a + u * (points[i + 1][d] - a) + offset;
                next[i][d] = points[i][d] + weight * (line - points[i][d]);
            }
        }
        points.copy_from_slice(&next);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_bad_model() {
        assert!(Model::from_bytes(b"OSUCM001").is_err());
        assert_eq!(crc32(b"123456789"), 0xcbf43926);
    }

    #[test]
    #[ignore = "requires an exported model directory in PREVIEW_MODEL"]
    fn matches_export_reference() {
        let dir = std::path::PathBuf::from(std::env::var_os("PREVIEW_MODEL").unwrap());
        let mut model = Model::from_bytes(&std::fs::read(dir.join("model.bin")).unwrap()).unwrap();
        let refs: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("reference_io.json")).unwrap()).unwrap();
        let raw: Vec<[f32; 51]> = serde_json::from_value::<Vec<Vec<f32>>>(refs["inputs"].clone())
            .unwrap().into_iter().map(|row| row.try_into().unwrap()).collect();
        let expected: Vec<Vec<f32>> = serde_json::from_value(refs["outputs"].clone()).unwrap();
        let actual = model.forward(&raw);
        assert!(!actual.is_empty());
        assert_eq!(actual.len(), expected.len());
        for (a, b) in actual.iter().zip(expected) {
            assert_eq!(a.len(), b.len());
            for (x, y) in a.iter().zip(b) {
                assert!((x - y).abs() < 1e-4);
            }
        }
    }
}
