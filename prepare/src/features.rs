//! Local coordinate frame, 32-dim input features, 28-dim supervision targets, and reversible decoding.

use serde::Serialize;

use crate::alignment::Vec2;

pub const FEATURE_VERSION: &str = "v1";
pub const INPUT_DIM: usize = 32;
pub const TARGET_DIM: usize = 28;
pub const ROW_FLOATS: usize = INPUT_DIM + TARGET_DIM; // 60
pub const SAMPLE_POINTS: usize = 16;

/// One segment in the 5-segment context window `[P-2->P-1, P-1->A, A->B, B->P+1, P+1->P+2]`.
#[derive(Debug, Clone, Copy, Default)]
pub struct ContextEdge {
    pub delta: Vec2,
    pub dt_real_ms: f64,
    pub valid: bool,
}

/// Metadata descriptor for each column of the 32-dim input vector (consumed by `trainer` for standardization).
#[derive(Debug, Clone, Serialize)]
pub struct FeatureFieldSpec {
    pub index: usize,
    pub name: &'static str,
    pub kind: &'static str, // "continuous" or "binary"
    pub unit: &'static str,
}

/// Ordered specification of all 32 input features matching `docs/NEURAL_TRAINING.md` section 2.
pub fn input_field_specs() -> Vec<FeatureFieldSpec> {
    let seg_names = [
        ("seg_m2_dx", "seg_m2_dy", "seg_m2_dt_ms", "seg_m2_len", "seg_m2_valid"),
        ("seg_m1_dx", "seg_m1_dy", "seg_m1_dt_ms", "seg_m1_len", "seg_m1_valid"),
        ("seg_cur_dx", "seg_cur_dy", "seg_cur_dt_ms", "seg_cur_len", "seg_cur_valid"),
        ("seg_p1_dx", "seg_p1_dy", "seg_p1_dt_ms", "seg_p1_len", "seg_p1_valid"),
        ("seg_p2_dx", "seg_p2_dy", "seg_p2_dt_ms", "seg_p2_len", "seg_p2_valid"),
    ];

    let mut specs = Vec::with_capacity(INPUT_DIM);
    for (seg_idx, (dx, dy, dt, len, valid)) in seg_names.into_iter().enumerate() {
        let base = seg_idx * 5;
        specs.push(FeatureFieldSpec {
            index: base,
            name: dx,
            kind: "continuous",
            unit: "circle_radius",
        });
        specs.push(FeatureFieldSpec {
            index: base + 1,
            name: dy,
            kind: "continuous",
            unit: "circle_radius",
        });
        specs.push(FeatureFieldSpec {
            index: base + 2,
            name: dt,
            kind: "continuous",
            unit: "real_ms",
        });
        specs.push(FeatureFieldSpec {
            index: base + 3,
            name: len,
            kind: "continuous",
            unit: "circle_radius",
        });
        specs.push(FeatureFieldSpec {
            index: base + 4,
            name: valid,
            kind: "binary",
            unit: "flag",
        });
    }

    specs.extend([
        FeatureFieldSpec {
            index: 25,
            name: "circle_radius",
            kind: "continuous",
            unit: "osu_px",
        },
        FeatureFieldSpec {
            index: 26,
            name: "preempt",
            kind: "continuous",
            unit: "real_ms",
        },
        FeatureFieldSpec {
            index: 27,
            name: "direction_x",
            kind: "continuous",
            unit: "unit_vector",
        },
        FeatureFieldSpec {
            index: 28,
            name: "direction_y",
            kind: "continuous",
            unit: "unit_vector",
        },
        FeatureFieldSpec {
            index: 29,
            name: "start_is_slider",
            kind: "binary",
            unit: "flag",
        },
        FeatureFieldSpec {
            index: 30,
            name: "end_is_slider",
            kind: "binary",
            unit: "flag",
        },
        FeatureFieldSpec {
            index: 31,
            name: "speed",
            kind: "continuous",
            unit: "osu_px_per_real_ms",
        },
    ]);

    debug_assert_eq!(specs.len(), INPUT_DIM);
    specs
}

/// Construct the 32-dim geometrically normalized input feature vector for target segment `context[2]` (`A -> B`).
///
/// Layout:
/// - `0..25`: 5 segments (`P-2->P-1`, `P-1->A`, `A->B`, `B->P+1`, `P+1->P+2`), each:
///   `[dot(delta, e)/R, dot(delta, n)/R, dt_real_ms, length(delta)/R, valid]`
/// - `25`: `circle_radius` (`R`)
/// - `26`: `preempt` (real ms after AR + clock rate)
/// - `27, 28`: `direction_x = e.x`, `direction_y = e.y`
/// - `29`: `start_is_slider` (`0.0` or `1.0`)
/// - `30`: `end_is_slider` (`0.0` or `1.0`)
/// - `31`: `speed = length(A->B) / dt_real_ms` (osu! px / real ms)
pub fn build_input_features(
    context: &[ContextEdge; 5],
    circle_radius: f64,
    preempt_real_ms: f64,
    start_is_slider: bool,
    end_is_slider: bool,
) -> Option<[f32; INPUT_DIM]> {
    let cur = context[2];
    if !cur.valid || !cur.dt_real_ms.is_finite() || cur.dt_real_ms <= 0.0 {
        return None;
    }
    if !circle_radius.is_finite() || circle_radius <= 0.0 || !preempt_real_ms.is_finite() {
        return None;
    }

    let dist_ab = cur.delta.len();
    if !dist_ab.is_finite() || dist_ab <= 1e-6 {
        return None;
    }

    let e = cur.delta.scale(1.0 / dist_ab);
    let n = e.perp();
    let inv_r = 1.0 / circle_radius;

    let mut out = [0.0_f32; INPUT_DIM];
    for (idx, seg) in context.iter().enumerate() {
        let base = idx * 5;
        if seg.valid && seg.delta.is_finite() && seg.dt_real_ms.is_finite() && seg.dt_real_ms > 0.0 {
            out[base] = (seg.delta.dot(e) * inv_r) as f32;
            out[base + 1] = (seg.delta.dot(n) * inv_r) as f32;
            out[base + 2] = seg.dt_real_ms as f32;
            out[base + 3] = (seg.delta.len() * inv_r) as f32;
            out[base + 4] = 1.0;
        }
    }

    out[25] = circle_radius as f32;
    out[26] = preempt_real_ms as f32;
    out[27] = e.x as f32;
    out[28] = e.y as f32;
    out[29] = if start_is_slider { 1.0 } else { 0.0 };
    out[30] = if end_is_slider { 1.0 } else { 0.0 };
    out[31] = (dist_ab / cur.dt_real_ms) as f32;

    if out.iter().all(|v| v.is_finite()) {
        Some(out)
    } else {
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetRejectReason {
    CursorDistanceTooSmall,
    NonFiniteTarget,
    RunawayNormalizedCoord,
}

/// Normalize 16 equal-time sampled real cursor points using the actual cursor endpoints `A'` and `B'`.
///
/// Endpoints `points[0]` -> `(0, 0)` and `points[15]` -> `(1, 0)` are omitted; returns the 14 interior points
/// packed as `[x1, y1, x2, y2, ..., x14, y14]`. Does NOT clamp `x` to `[0, 1]`.
pub fn normalize_target_points(
    points: &[Vec2; SAMPLE_POINTS],
    min_cursor_distance_px: f64,
    max_norm_coord: f64,
) -> Result<[f32; TARGET_DIM], TargetRejectReason> {
    let a_prime = points[0];
    let b_prime = points[SAMPLE_POINTS - 1];
    let d = b_prime.sub(a_prime);
    let d_sq = d.len_sq();
    if !d_sq.is_finite() || d_sq.sqrt() < min_cursor_distance_px {
        return Err(TargetRejectReason::CursorDistanceTooSmall);
    }

    let d_perp = d.perp();
    let inv_d_sq = 1.0 / d_sq;
    let mut targets = [0.0_f32; TARGET_DIM];

    for (k, &p) in points[1..SAMPLE_POINTS - 1].iter().enumerate() {
        let q = p.sub(a_prime);
        let x = q.dot(d) * inv_d_sq;
        let y = q.dot(d_perp) * inv_d_sq;
        if !x.is_finite() || !y.is_finite() {
            return Err(TargetRejectReason::NonFiniteTarget);
        }
        if x.abs() > max_norm_coord || y.abs() > max_norm_coord {
            return Err(TargetRejectReason::RunawayNormalizedCoord);
        }
        targets[k * 2] = x as f32;
        targets[k * 2 + 1] = y as f32;
    }

    Ok(targets)
}

/// Exact geometric inverse of [`normalize_target_points`], restoring all 16 playfield coordinates from `(A, B)`.
#[allow(dead_code)]
pub fn reconstruct_target_points(
    start: Vec2,
    end: Vec2,
    targets: &[f32; TARGET_DIM],
) -> [Vec2; SAMPLE_POINTS] {
    let d = end.sub(start);
    let d_perp = d.perp();
    let mut pts = [Vec2::default(); SAMPLE_POINTS];
    pts[0] = start;
    pts[SAMPLE_POINTS - 1] = end;
    for k in 0..(SAMPLE_POINTS - 2) {
        let x = f64::from(targets[k * 2]);
        let y = f64::from(targets[k * 2 + 1]);
        pts[k + 1] = Vec2::new(
            start.x + x * d.x + y * d_perp.x,
            start.y + x * d.y + y * d_perp.y,
        );
    }
    pts
}
