//! CPU inference for the v1 FP32 export. One recurrent step per inter-object move.
use crate::features::{INPUT_DIM, TARGET_DIM};

const STRIDE: usize = 1 + 2 * TARGET_DIM;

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
    mean: Vec<f32>,
    std: Vec<f32>,
    mask: Vec<u8>,
    input: Linear,
    recurrent: Linear,
    head: Linear,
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

impl Model {
    pub fn from_bytes(data: &[u8]) -> Result<Self, &'static str> {
        if data.len() < 48 || &data[..8] != b"OSUCM001" {
            return Err("invalid model header");
        }
        let word = |i: usize| u32::from_le_bytes(data[i..i + 4].try_into().unwrap()) as usize;
        let (h, k, out) = (word(20), word(24), word(32));
        if word(8) != 1
            || word(12) != 1
            || word(16) != INPUT_DIM
            || word(28) != TARGET_DIM
            || word(36) != 0
            || !(1..=4096).contains(&h)
            || !(1..=1024).contains(&k)
            || out != STRIDE * k
        {
            return Err("unsupported model dimensions or version");
        }
        let payload = &data[48..];
        let floats = 2 * INPUT_DIM + 3 * h * (INPUT_DIM + h + 2) + out * (h + 1);
        if payload.len() != 4 * floats + INPUT_DIM || crc32(payload) as usize != word(44) {
            return Err("model length or CRC mismatch");
        }
        let mask = payload[8 * INPUT_DIM..9 * INPUT_DIM].to_vec();
        let mut values = payload[..8 * INPUT_DIM]
            .as_chunks::<4>()
            .0
            .iter()
            .chain(payload[9 * INPUT_DIM..].as_chunks::<4>().0)
            .map(|&v| f32::from_le_bytes(v));
        if values.clone().any(|v| !v.is_finite()) || mask.iter().any(|&v| v > 1) {
            return Err("invalid model parameters");
        }
        let mut take = |n| values.by_ref().take(n).collect::<Vec<_>>();
        let mean = take(INPUT_DIM);
        let std = take(INPUT_DIM);
        if std.iter().zip(&mask).any(|(&s, &m)| m == 1 && s <= 0.) {
            return Err("invalid feature standard deviation");
        }
        let wi = take(3 * h * INPUT_DIM);
        let wh = take(3 * h * h);
        Ok(Self {
            mean,
            std,
            mask,
            input: Linear {
                weights: wi,
                bias: take(3 * h),
            },
            recurrent: Linear {
                weights: wh,
                bias: take(3 * h),
            },
            head: Linear {
                weights: take(out * h),
                bias: take(out),
            },
            hidden: vec![0.; h],
            seed: 42,
        })
    }

    pub fn reset(&mut self) {
        self.hidden.fill(0.);
    }

    fn step(&mut self, raw: &[f32; INPUT_DIM]) -> Vec<f32> {
        let mut x = *raw;
        for (i, v) in x.iter_mut().enumerate() {
            if self.mask[i] != 0 {
                *v = (*v - self.mean[i]) / self.std[i];
            }
        }
        for (i, edge) in x[..25].as_chunks_mut::<5>().0.iter_mut().enumerate() {
            if raw[5 * i + 4] <= 0.5 {
                edge.fill(0.);
            }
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
        self.head.apply(&self.hidden)
    }

    /// Sample one component with a repeatable xorshift32 stream. Use its mean without point noise.
    pub fn predict(&mut self, raw: &[f32; INPUT_DIM]) -> Result<[f32; TARGET_DIM], &'static str> {
        let y = self.step(raw);
        if y.iter().any(|v| !v.is_finite()) {
            return Err("non-finite model prediction");
        }
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 17;
        self.seed ^= self.seed << 5;
        let blocks = y.as_chunks::<STRIDE>().0.iter();
        let max = blocks
            .clone()
            .map(|b| b[0])
            .fold(f32::NEG_INFINITY, f32::max);
        let weight = |b: &[f32; STRIDE]| f64::from(b[0] - max).exp();
        let mut draw = (self.seed as f64 / 4294967296.) * blocks.clone().map(weight).sum::<f64>();
        for b in blocks {
            draw -= weight(b);
            if draw < 0. {
                return Ok(b[1..=TARGET_DIM].try_into().unwrap());
            }
        }
        Err("invalid mixture weights")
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
        let mut worst = 0f32;
        let mut count = 0;
        for seq in refs["sequences"].as_array().unwrap() {
            model.reset();
            for s in seq["steps"].as_array().unwrap() {
                let raw = serde_json::from_value(s["raw_features"].clone()).unwrap();
                let y = model.step(&raw);
                for (actual, key) in [(&model.hidden, "hidden_out"), (&y, "mdn_raw")] {
                    let expected: Vec<f32> = serde_json::from_value(s[key].clone()).unwrap();
                    assert_eq!(actual.len(), expected.len());
                    for (a, b) in actual.iter().zip(expected) {
                        worst = worst.max((a - b).abs());
                    }
                }
                count += 1;
            }
        }
        println!("{count} steps, max error {worst}");
        assert!(count > 0 && worst <= 1e-5);
    }
}
