//! Inter-object segmentation, cursor interpolation, quality filtering, 16-point resampling,
//! contiguous sequence construction, and bucketed retention statistics.

use std::collections::BTreeMap;

use serde::Serialize;

use crate::alignment::{
    AlignedMap, AlignedObject, AlignedObjectKind, AlignedScore, BreakSpanReal, CursorFrameReal,
    PLAYFIELD_HEIGHT, PLAYFIELD_WIDTH, Vec2,
};
use crate::features::{
    ContextEdge, INPUT_DIM, SAMPLE_POINTS, TARGET_DIM, TargetRejectReason, build_input_features,
    normalize_target_points,
};

/// Configurable quality filtering and segmentation thresholds (serialized into `meta.json`).
#[derive(Debug, Clone, Serialize)]
pub struct FilterConfig {
    /// Maximum search half-window around target time for nearest cursor distance (real ms).
    pub max_aim_window_ms: f64,
    /// Half-window cap as a fraction of the adjacent segment duration on that side.
    pub aim_window_dt_ratio: f64,
    /// Upper bound of `aim_error = min_dist / R` for high-quality grade.
    pub aim_high_max: f64,
    /// Upper bound of `aim_error` for normal-quality grade.
    pub aim_normal_max: f64,
    /// Upper bound of `aim_error` for reduced-weight grade (above this is discarded).
    pub aim_low_max: f64,
    /// Loss weight multiplier assigned to the `(aim_normal_max, aim_low_max]` grade.
    pub low_aim_weight: f32,
    /// Hard requirement that cursor distance at exact target time is `<= R`.
    pub require_in_circle_at_target: bool,
    /// Minimum real-time segment duration (ms).
    pub min_dt_ms: f64,
    /// Maximum real-time segment duration before treating as a rest/reset boundary (ms).
    pub max_dt_ms: f64,
    /// Minimum beatmap target distance `|B - A|` in osu! playfield units.
    pub min_map_distance_px: f64,
    /// Minimum actual cursor endpoint distance `|B' - A'|` in osu! playfield units.
    pub min_cursor_distance_px: f64,
    /// Maximum allowed consecutive replay frame gap covering a segment (real ms).
    pub max_frame_gap_ms: f64,
    /// Minimum observed raw replay frames covering `[t_a, t_b]`.
    pub min_raw_frames: usize,
    /// Raw frame count at or above which density weight is 1.0 (below this gets downweighted).
    pub dense_raw_frames: usize,
    /// Minimum density weight floor for sparse-but-valid segments.
    pub min_density_weight: f32,
    /// Instantaneous speed threshold for teleport detection (osu! px / real ms).
    pub max_instant_speed_px_per_ms: f64,
    /// Large single-step jump threshold when frame dt <= `teleport_max_dt_ms` (osu! px).
    pub teleport_jump_px: f64,
    /// Frame dt cutoff paired with `teleport_jump_px` (real ms).
    pub teleport_max_dt_ms: f64,
    /// Maximum allowed absolute normalized target coordinate `|x_i|, |y_i|`.
    pub max_norm_coord: f64,
    /// Margin around recorded lazer pause timestamps that cuts segments (real ms).
    pub pause_margin_ms: f64,
    /// Whether to include slider-exit movements (`SliderEnd -> NextHead`) when they pass quality checks.
    pub include_slider_exits: bool,
    /// Minimum real-time gap after slider tail to accept slider-exit segments (avoids runtime shortcut ambiguity).
    pub min_slider_exit_gap_ms: f64,
}

impl Default for FilterConfig {
    fn default() -> Self {
        Self {
            max_aim_window_ms: 30.0,
            aim_window_dt_ratio: 0.30,
            aim_high_max: 0.30,
            aim_normal_max: 0.60,
            aim_low_max: 0.80,
            low_aim_weight: 0.5,
            require_in_circle_at_target: true,
            min_dt_ms: 15.0,
            max_dt_ms: 1500.0,
            min_map_distance_px: 8.0,
            min_cursor_distance_px: 8.0,
            max_frame_gap_ms: 50.0,
            min_raw_frames: 2,
            dense_raw_frames: 6,
            min_density_weight: 0.25,
            max_instant_speed_px_per_ms: 15.0,
            teleport_jump_px: 250.0,
            teleport_max_dt_ms: 2.0,
            max_norm_coord: 3.0,
            pause_margin_ms: 50.0,
            include_slider_exits: true,
            min_slider_exit_gap_ms: 36.0,
        }
    }
}

/// Endpoint aim quality tier (section 3.3). Worse tier of A and B governs the segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum AimGrade {
    High = 0,
    Normal = 1,
    Low = 2,
}

/// Single validated training sample (32 features + 28 targets + quality weight).
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct SegmentSample {
    pub object_index: usize,
    pub features: [f32; INPUT_DIM],
    pub targets: [f32; TARGET_DIM],
    pub weight: f32,
    pub aim_grade: AimGrade,
    pub is_sparse: bool,
    pub raw_frame_count: usize,
    pub max_frame_gap_ms: f64,
}

/// Maximal contiguous run of valid movement segments within one score (never spliced across cuts).
#[derive(Debug, Clone)]
pub struct ValidSequence {
    pub first_object_index: usize,
    pub samples: Vec<SegmentSample>,
}

/// Candidate vs kept counter for one distribution bucket.
#[derive(Debug, Clone, Default, Serialize)]
pub struct BucketRetention {
    pub candidates: usize,
    pub kept: usize,
    pub retention_rate: f64,
}

impl BucketRetention {
    pub fn record(&mut self, kept: bool) {
        self.candidates += 1;
        if kept {
            self.kept += 1;
        }
    }

    pub fn finalize(&mut self) {
        self.retention_rate = if self.candidates > 0 {
            self.kept as f64 / self.candidates as f64
        } else {
            0.0
        };
    }

    pub fn merge_from(&mut self, other: &Self) {
        self.candidates += other.candidates;
        self.kept += other.kept;
    }
}

/// Segment-level statistics aggregated across one or many scores.
#[derive(Debug, Clone, Default, Serialize)]
pub struct SegmentStats {
    pub total_candidate_segments: usize,
    pub kept_segments: usize,
    pub dropped_segments: usize,
    pub slider_entry_kept: usize,
    pub slider_exit_kept: usize,
    pub aim_grade_high: usize,
    pub aim_grade_normal: usize,
    pub aim_grade_low: usize,
    pub sparse_frame_segments_kept: usize,
    pub rejection_reasons: BTreeMap<String, usize>,
    pub retention_by_distance: BTreeMap<String, BucketRetention>,
    pub retention_by_rhythm_ms: BTreeMap<String, BucketRetention>,
    pub retention_by_turn_angle: BTreeMap<String, BucketRetention>,
}

impl SegmentStats {
    pub fn merge_from(&mut self, other: &Self) {
        self.total_candidate_segments += other.total_candidate_segments;
        self.kept_segments += other.kept_segments;
        self.dropped_segments += other.dropped_segments;
        self.slider_entry_kept += other.slider_entry_kept;
        self.slider_exit_kept += other.slider_exit_kept;
        self.aim_grade_high += other.aim_grade_high;
        self.aim_grade_normal += other.aim_grade_normal;
        self.aim_grade_low += other.aim_grade_low;
        self.sparse_frame_segments_kept += other.sparse_frame_segments_kept;

        for (k, &v) in &other.rejection_reasons {
            *self.rejection_reasons.entry(k.clone()).or_insert(0) += v;
        }
        for (k, v) in &other.retention_by_distance {
            self.retention_by_distance
                .entry(k.clone())
                .or_default()
                .merge_from(v);
        }
        for (k, v) in &other.retention_by_rhythm_ms {
            self.retention_by_rhythm_ms
                .entry(k.clone())
                .or_default()
                .merge_from(v);
        }
        for (k, v) in &other.retention_by_turn_angle {
            self.retention_by_turn_angle
                .entry(k.clone())
                .or_default()
                .merge_from(v);
        }
    }

    pub fn finalize_rates(&mut self) {
        for b in self.retention_by_distance.values_mut() {
            b.finalize();
        }
        for b in self.retention_by_rhythm_ms.values_mut() {
            b.finalize();
        }
        for b in self.retention_by_turn_angle.values_mut() {
            b.finalize();
        }
    }
}

/// Output of segmenting and filtering one aligned score.
pub struct ExtractedScoreSegments {
    pub sequences: Vec<ValidSequence>,
    pub stats: SegmentStats,
}

#[derive(Debug, Clone, Copy)]
struct Waypoint {
    pos: Vec2,
    time_real_ms: f64,
    object_index: usize,
    is_slider_head: bool,
    is_slider_tail: bool,
    reset_before: bool,
}

/// Extract contiguous valid movement sequences and retention statistics from one aligned score.
pub fn extract_segments(aligned: &AlignedScore, config: &FilterConfig) -> ExtractedScoreSegments {
    let waypoints = build_waypoints(&aligned.objects, &aligned.breaks, config);
    let cursor = CursorTrack::new(&aligned.frames);
    let mut stats = SegmentStats::default();
    let mut sequences = Vec::new();
    let mut current_samples: Vec<SegmentSample> = Vec::new();
    let mut current_first_obj: Option<usize> = None;

    let flush_seq = |samples: &mut Vec<SegmentSample>,
                     first_obj: &mut Option<usize>,
                     out: &mut Vec<ValidSequence>| {
        if !samples.is_empty() {
            out.push(ValidSequence {
                first_object_index: first_obj.unwrap_or(0),
                samples: std::mem::take(samples),
            });
            *first_obj = None;
        }
    };

    if waypoints.len() < 2 {
        return ExtractedScoreSegments { sequences, stats };
    }

    for k in 0..(waypoints.len() - 1) {
        let wp_a = waypoints[k];
        let wp_b = waypoints[k + 1];

        if cuts_sequence(wp_a, wp_b) {
            flush_seq(&mut current_samples, &mut current_first_obj, &mut sequences);
            continue;
        }

        let context = build_context_window(&waypoints, k);
        let delta_ab = context[2].delta;
        let dt_ab = context[2].dt_real_ms;
        let map_dist = delta_ab.len();

        let dist_bucket = distance_bucket(map_dist, aligned.circle_radius);
        let rhythm_bucket = rhythm_bucket(dt_ab);
        let angle_bucket = turn_angle_bucket(context[1], context[2]);

        stats.total_candidate_segments += 1;

        let start_is_slider = wp_a.is_slider_tail;
        let end_is_slider = wp_b.is_slider_head;

        match evaluate_candidate(
            aligned,
            &cursor,
            wp_a,
            wp_b,
            &context,
            start_is_slider,
            end_is_slider,
            config,
        ) {
            Ok(sample) => {
                stats.kept_segments += 1;
                if start_is_slider {
                    stats.slider_exit_kept += 1;
                }
                if end_is_slider {
                    stats.slider_entry_kept += 1;
                }
                match sample.aim_grade {
                    AimGrade::High => stats.aim_grade_high += 1,
                    AimGrade::Normal => stats.aim_grade_normal += 1,
                    AimGrade::Low => stats.aim_grade_low += 1,
                }
                if sample.is_sparse {
                    stats.sparse_frame_segments_kept += 1;
                }
                stats
                    .retention_by_distance
                    .entry(dist_bucket.to_string())
                    .or_default()
                    .record(true);
                stats
                    .retention_by_rhythm_ms
                    .entry(rhythm_bucket.to_string())
                    .or_default()
                    .record(true);
                stats
                    .retention_by_turn_angle
                    .entry(angle_bucket.to_string())
                    .or_default()
                    .record(true);

                if current_first_obj.is_none() {
                    current_first_obj = Some(sample.object_index);
                }
                current_samples.push(sample);
            }
            Err(reason) => {
                stats.dropped_segments += 1;
                *stats
                    .rejection_reasons
                    .entry(reason.to_string())
                    .or_insert(0) += 1;
                stats
                    .retention_by_distance
                    .entry(dist_bucket.to_string())
                    .or_default()
                    .record(false);
                stats
                    .retention_by_rhythm_ms
                    .entry(rhythm_bucket.to_string())
                    .or_default()
                    .record(false);
                stats
                    .retention_by_turn_angle
                    .entry(angle_bucket.to_string())
                    .or_default()
                    .record(false);

                // Cut sequence on any rejected segment so non-adjacent moves are never spliced.
                flush_seq(&mut current_samples, &mut current_first_obj, &mut sequences);
            }
        }
    }

    flush_seq(&mut current_samples, &mut current_first_obj, &mut sequences);
    stats.finalize_rates();

    ExtractedScoreSegments { sequences, stats }
}

#[derive(Serialize)]
pub struct InferenceSegment {
    start_ms: f64,
    end_ms: f64,
    start: [f64; 2],
    end: [f64; 2],
    features: [f32; INPUT_DIM],
    reset: bool,
}

pub fn inference_segments(map: &AlignedMap, config: &FilterConfig) -> Vec<InferenceSegment> {
    let waypoints = build_waypoints(&map.objects, &map.breaks, config);
    let mut segments = Vec::new();
    let mut last_end = f64::NEG_INFINITY;
    let mut next_index = None;
    for (k, pair) in waypoints.windows(2).enumerate() {
        let (a, b) = (pair[0], pair[1]);
        if cuts_sequence(a, b) || a.time_real_ms < last_end || check_geometry(a, b, config).is_err() {
            continue;
        }
        let Some(features) = build_input_features(
            &build_context_window(&waypoints, k),
            map.circle_radius,
            map.preempt_real_ms,
            a.is_slider_tail,
            b.is_slider_head,
        ) else {
            continue;
        };
        segments.push(InferenceSegment {
            start_ms: a.time_real_ms,
            end_ms: b.time_real_ms,
            start: [a.pos.x, a.pos.y],
            end: [b.pos.x, b.pos.y],
            features,
            reset: next_index != Some(k),
        });
        next_index = Some(k + 1);
        last_end = b.time_real_ms;
    }
    segments
}

fn cuts_sequence(a: Waypoint, b: Waypoint) -> bool {
    b.reset_before || (a.is_slider_head && b.is_slider_tail && a.object_index == b.object_index)
}

fn build_waypoints(objects: &[AlignedObject], breaks: &[BreakSpanReal], config: &FilterConfig) -> Vec<Waypoint> {
    let mut waypoints = Vec::with_capacity(objects.len() * 2);
    let mut last_end: Option<f64> = None;
    let mut pending_reset = true;

    for obj in objects {
        if obj.kind == AlignedObjectKind::Spinner {
            pending_reset = true;
            last_end = Some(last_end.map_or(obj.end_time_real_ms, |p| p.max(obj.end_time_real_ms)));
            continue;
        }

        let mut reset_before = pending_reset;
        if let Some(prev_end) = last_end {
            if obj.start_time_real_ms - prev_end >= config.max_dt_ms {
                reset_before = true;
            }
            if breaks.iter().any(|brk| {
                brk.end_real_ms <= obj.start_time_real_ms && brk.end_real_ms > prev_end
                    || (brk.start_real_ms <= obj.start_time_real_ms && brk.end_real_ms >= prev_end)
            }) {
                reset_before = true;
            }
        }

        match obj.kind {
            AlignedObjectKind::Circle => {
                waypoints.push(Waypoint {
                    pos: obj.start_pos,
                    time_real_ms: obj.start_time_real_ms,
                    object_index: obj.object_index,
                    is_slider_head: false,
                    is_slider_tail: false,
                    reset_before,
                });
            }
            AlignedObjectKind::Slider => {
                waypoints.push(Waypoint {
                    pos: obj.start_pos,
                    time_real_ms: obj.start_time_real_ms,
                    object_index: obj.object_index,
                    is_slider_head: true,
                    is_slider_tail: false,
                    reset_before,
                });
                waypoints.push(Waypoint {
                    pos: obj.end_pos,
                    time_real_ms: obj.end_time_real_ms,
                    object_index: obj.object_index,
                    is_slider_head: false,
                    is_slider_tail: true,
                    reset_before: false,
                });
            }
            AlignedObjectKind::Spinner => unreachable!(),
        }

        pending_reset = false;
        last_end = Some(last_end.map_or(obj.end_time_real_ms, |p| p.max(obj.end_time_real_ms)));
    }

    waypoints
}

fn make_edge(a: Waypoint, b: Waypoint) -> ContextEdge {
    let dt = b.time_real_ms - a.time_real_ms;
    let delta = b.pos.sub(a.pos);
    let valid = !b.reset_before && dt.is_finite() && dt > 0.0 && delta.is_finite();
    ContextEdge {
        delta,
        dt_real_ms: dt,
        valid,
    }
}

/// Build the 5-segment context window `[P-2->P-1, P-1->A, A->B, B->P+1, P+1->P+2]` around `W[k] -> W[k+1]`.
/// Continuity is propagated outward from `A -> B` so no context leaks across breaks, spinners, or rests.
fn build_context_window(waypoints: &[Waypoint], k: usize) -> [ContextEdge; 5] {
    let mut ctx = [ContextEdge::default(); 5];
    ctx[2] = make_edge(waypoints[k], waypoints[k + 1]);

    if k >= 1 {
        let e1 = make_edge(waypoints[k - 1], waypoints[k]);
        if e1.valid {
            ctx[1] = e1;
            if k >= 2 {
                let e0 = make_edge(waypoints[k - 2], waypoints[k - 1]);
                if e0.valid {
                    ctx[0] = e0;
                }
            }
        }
    }

    if k + 2 < waypoints.len() {
        let e3 = make_edge(waypoints[k + 1], waypoints[k + 2]);
        if e3.valid {
            ctx[3] = e3;
            if k + 3 < waypoints.len() {
                let e4 = make_edge(waypoints[k + 2], waypoints[k + 3]);
                if e4.valid {
                    ctx[4] = e4;
                }
            }
        }
    }

    ctx
}

fn check_geometry(wp_a: Waypoint, wp_b: Waypoint, config: &FilterConfig) -> Result<(), &'static str> {
    let dt_ab = wp_b.time_real_ms - wp_a.time_real_ms;
    if wp_a.is_slider_tail {
        if !config.include_slider_exits {
            return Err("slider_exit_disabled");
        }
        if dt_ab < config.min_slider_exit_gap_ms {
            return Err("slider_exit_too_tight");
        }
    }

    if !dt_ab.is_finite() || dt_ab <= 0.0 {
        return Err("non_positive_dt");
    }
    if dt_ab < config.min_dt_ms {
        return Err("dt_too_short");
    }
    if dt_ab > config.max_dt_ms {
        return Err("dt_too_long");
    }

    let map_dist = wp_b.pos.dist(wp_a.pos);
    if !map_dist.is_finite() || map_dist < config.min_map_distance_px {
        return Err("map_distance_too_small");
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn evaluate_candidate(
    aligned: &AlignedScore,
    cursor: &CursorTrack<'_>,
    wp_a: Waypoint,
    wp_b: Waypoint,
    context: &[ContextEdge; 5],
    start_is_slider: bool,
    end_is_slider: bool,
    config: &FilterConfig,
) -> Result<SegmentSample, &'static str> {
    check_geometry(wp_a, wp_b, config)?;
    let t_a = wp_a.time_real_ms;
    let t_b = wp_b.time_real_ms;
    let dt_ab = t_b - t_a;

    // Cut segments overlapping recorded lazer pauses.
    if aligned
        .pauses_real_ms
        .iter()
        .any(|&pt| pt >= t_a - config.pause_margin_ms && pt <= t_b + config.pause_margin_ms)
    {
        return Err("pause_in_segment");
    }

    // Inspect raw replay frame coverage across [t_a, t_b].
    let interval = cursor
        .inspect_interval(t_a, t_b, config)
        .ok_or("outside_replay_coverage")?;

    if interval.max_gap_ms > config.max_frame_gap_ms {
        return Err("large_frame_gap");
    }
    if interval.has_out_of_bounds {
        return Err("cursor_out_of_bounds");
    }
    if interval.has_teleport {
        return Err("teleport_detected");
    }
    if interval.raw_frames_in_interval < config.min_raw_frames {
        return Err("too_few_frames");
    }

    // Per-endpoint aim quality check for A and B; take the worse grade.
    let prev_dt = context[1].valid.then_some(context[1].dt_real_ms);
    let next_dt = context[3].valid.then_some(context[3].dt_real_ms);

    let grade_a = evaluate_endpoint(
        cursor,
        wp_a.pos,
        t_a,
        prev_dt,
        Some(dt_ab),
        aligned.circle_radius,
        config,
    )?;
    let grade_b = evaluate_endpoint(
        cursor,
        wp_b.pos,
        t_b,
        Some(dt_ab),
        next_dt,
        aligned.circle_radius,
        config,
    )?;
    let aim_grade = grade_a.max(grade_b);

    // Sample 16 equal-time points along [t_a, t_b].
    let mut sampled = [Vec2::default(); SAMPLE_POINTS];
    for (i, slot) in sampled.iter_mut().enumerate() {
        let frac = i as f64 / (SAMPLE_POINTS - 1) as f64;
        let t = t_a + frac * dt_ab;
        let (pos, gap) = cursor.interpolate_at(t).ok_or("outside_replay_coverage")?;
        if gap > config.max_frame_gap_ms {
            return Err("large_frame_gap");
        }
        *slot = pos;
    }

    let targets =
        normalize_target_points(&sampled, config.min_cursor_distance_px, config.max_norm_coord)
            .map_err(|reason| match reason {
                TargetRejectReason::CursorDistanceTooSmall => "cursor_distance_too_small",
                TargetRejectReason::NonFiniteTarget => "non_finite_target",
                TargetRejectReason::RunawayNormalizedCoord => "runaway_trajectory",
            })?;

    let features = build_input_features(
        context,
        aligned.circle_radius,
        aligned.preempt_real_ms,
        start_is_slider,
        end_is_slider,
    )
    .ok_or("invalid_input_features")?;

    let aim_weight = match aim_grade {
        AimGrade::High | AimGrade::Normal => 1.0_f32,
        AimGrade::Low => config.low_aim_weight,
    };
    let is_sparse = interval.raw_frames_in_interval < config.dense_raw_frames;
    let density_weight = if is_sparse {
        (interval.raw_frames_in_interval as f32 / config.dense_raw_frames.max(1) as f32)
            .clamp(config.min_density_weight, 1.0)
    } else {
        1.0
    };
    let weight = aim_weight * density_weight;

    Ok(SegmentSample {
        object_index: wp_a.object_index,
        features,
        targets,
        weight,
        aim_grade,
        is_sparse,
        raw_frame_count: interval.raw_frames_in_interval,
        max_frame_gap_ms: interval.max_gap_ms,
    })
}

fn evaluate_endpoint(
    cursor: &CursorTrack<'_>,
    target_pos: Vec2,
    target_time: f64,
    prev_dt: Option<f64>,
    next_dt: Option<f64>,
    radius: f64,
    config: &FilterConfig,
) -> Result<AimGrade, &'static str> {
    let (pos_at_target, bracket_gap) = cursor
        .interpolate_at(target_time)
        .ok_or("outside_replay_coverage")?;
    if bracket_gap > config.max_frame_gap_ms {
        return Err("large_frame_gap");
    }

    if config.require_in_circle_at_target && pos_at_target.dist(target_pos) > radius {
        return Err("endpoint_outside_circle_at_target");
    }

    let win_left = prev_dt.map_or(config.max_aim_window_ms, |dt| {
        (dt * config.aim_window_dt_ratio).min(config.max_aim_window_ms)
    });
    let win_right = next_dt.map_or(config.max_aim_window_ms, |dt| {
        (dt * config.aim_window_dt_ratio).min(config.max_aim_window_ms)
    });

    let t_start = target_time - win_left.max(0.0);
    let t_end = target_time + win_right.max(0.0);

    let min_dist = cursor
        .min_distance_in_window(target_pos, t_start, t_end)
        .unwrap_or_else(|| pos_at_target.dist(target_pos));

    let aim_error = min_dist / radius;
    if !aim_error.is_finite() || aim_error > config.aim_low_max {
        Err("aim_error_too_large")
    } else if aim_error <= config.aim_high_max {
        Ok(AimGrade::High)
    } else if aim_error <= config.aim_normal_max {
        Ok(AimGrade::Normal)
    } else {
        Ok(AimGrade::Low)
    }
}

struct IntervalFrameStats {
    raw_frames_in_interval: usize,
    max_gap_ms: f64,
    has_out_of_bounds: bool,
    has_teleport: bool,
}

struct CursorTrack<'a> {
    frames: &'a [CursorFrameReal],
}

impl<'a> CursorTrack<'a> {
    fn new(frames: &'a [CursorFrameReal]) -> Self {
        Self { frames }
    }

    /// Linearly interpolate cursor position at `time`, returning `(pos, bracketing_frame_gap_ms)`.
    /// Returns `None` if `time` is outside the replay's covered time range.
    fn interpolate_at(&self, time: f64) -> Option<(Vec2, f64)> {
        let first = self.frames.first()?;
        let last = self.frames.last()?;
        if time < first.time_real_ms || time > last.time_real_ms {
            return None;
        }

        let next_idx = self.frames.partition_point(|f| f.time_real_ms <= time);
        if next_idx == 0 {
            return Some((first.pos, 0.0));
        }

        let before = self.frames[next_idx - 1];
        if let Some(&after) = self.frames.get(next_idx) {
            let span = after.time_real_ms - before.time_real_ms;
            if span <= 0.0 {
                return Some((before.pos, 0.0));
            }
            let alpha = ((time - before.time_real_ms) / span).clamp(0.0, 1.0);
            let pos = Vec2::new(
                before.pos.x + (after.pos.x - before.pos.x) * alpha,
                before.pos.y + (after.pos.y - before.pos.y) * alpha,
            );
            Some((pos, span))
        } else {
            // `time == last.time_real_ms`
            let gap = if self.frames.len() >= 2 {
                (last.time_real_ms - self.frames[self.frames.len() - 2].time_real_ms).max(0.0)
            } else {
                0.0
            };
            Some((before.pos, gap))
        }
    }

    /// Inspect all raw replay frames spanning `[t_a, t_b]` for density, gaps, bounds, and teleports.
    fn inspect_interval(
        &self,
        t_a: f64,
        t_b: f64,
        config: &FilterConfig,
    ) -> Option<IntervalFrameStats> {
        let first = self.frames.first()?;
        let last = self.frames.last()?;
        if t_a < first.time_real_ms || t_b > last.time_real_ms {
            return None;
        }

        let idx_after_a = self.frames.partition_point(|f| f.time_real_ms <= t_a);
        let start_idx = idx_after_a.saturating_sub(1);
        let idx_after_b = self.frames.partition_point(|f| f.time_real_ms < t_b);
        let end_idx = idx_after_b.min(self.frames.len() - 1);

        let mut raw_frames_in_interval = 0usize;
        let mut max_gap_ms = 0.0_f64;
        let mut has_out_of_bounds = false;
        let mut has_teleport = false;

        for idx in start_idx..=end_idx {
            let cur = self.frames[idx];
            if cur.time_real_ms >= t_a && cur.time_real_ms <= t_b {
                raw_frames_in_interval += 1;
            }
            if is_out_of_playfield_bounds(cur.pos) {
                has_out_of_bounds = true;
            }
            if idx > start_idx {
                let prev = self.frames[idx - 1];
                let dt = cur.time_real_ms - prev.time_real_ms;
                if dt > max_gap_ms {
                    max_gap_ms = dt;
                }
                let jump = cur.pos.dist(prev.pos);
                if dt > 0.0 {
                    if jump / dt > config.max_instant_speed_px_per_ms {
                        has_teleport = true;
                    }
                    if dt <= config.teleport_max_dt_ms && jump > config.teleport_jump_px {
                        has_teleport = true;
                    }
                } else if jump > config.teleport_jump_px {
                    has_teleport = true;
                }
            }
        }

        Some(IntervalFrameStats {
            raw_frames_in_interval,
            max_gap_ms,
            has_out_of_bounds,
            has_teleport,
        })
    }

    /// Exact minimum Euclidean distance from `target` to the piecewise-linear cursor path over `[t_start, t_end]`.
    fn min_distance_in_window(&self, target: Vec2, t_start: f64, t_end: f64) -> Option<f64> {
        let first = self.frames.first()?;
        let last = self.frames.last()?;
        let clamped_start = t_start.max(first.time_real_ms);
        let clamped_end = t_end.min(last.time_real_ms);
        if clamped_start > clamped_end {
            return None;
        }

        let (mut prev_pos, _) = self.interpolate_at(clamped_start)?;
        let mut min_dist = prev_pos.dist(target);

        let first_inner = self
            .frames
            .partition_point(|f| f.time_real_ms <= clamped_start);
        let end_inner = self.frames.partition_point(|f| f.time_real_ms < clamped_end);

        for frame in &self.frames[first_inner..end_inner] {
            min_dist = min_dist.min(point_to_segment_dist(target, prev_pos, frame.pos));
            prev_pos = frame.pos;
        }

        if let Some((end_pos, _)) = self.interpolate_at(clamped_end) {
            min_dist = min_dist.min(point_to_segment_dist(target, prev_pos, end_pos));
        }

        Some(min_dist)
    }
}

fn is_out_of_playfield_bounds(p: Vec2) -> bool {
    !p.is_finite()
        || p.x < -256.0
        || p.x > PLAYFIELD_WIDTH + 256.0
        || p.y < -256.0
        || p.y > PLAYFIELD_HEIGHT + 256.0
}

fn point_to_segment_dist(p: Vec2, a: Vec2, b: Vec2) -> f64 {
    let ab = b.sub(a);
    let ab_sq = ab.len_sq();
    if ab_sq <= 1e-12 {
        return p.dist(a);
    }
    let t = (p.sub(a).dot(ab) / ab_sq).clamp(0.0, 1.0);
    let proj = a.add(ab.scale(t));
    p.dist(proj)
}

fn distance_bucket(dist_px: f64, radius: f64) -> &'static str {
    let r_units = if radius > 0.0 { dist_px / radius } else { 0.0 };
    if r_units < 1.0 {
        "01_<1R"
    } else if r_units < 2.0 {
        "02_1-2R"
    } else if r_units < 4.0 {
        "03_2-4R"
    } else if r_units < 6.0 {
        "04_4-6R"
    } else {
        "05_>=6R"
    }
}

fn rhythm_bucket(dt_real_ms: f64) -> &'static str {
    if dt_real_ms < 80.0 {
        "01_<80ms"
    } else if dt_real_ms < 140.0 {
        "02_80-140ms"
    } else if dt_real_ms < 220.0 {
        "03_140-220ms"
    } else if dt_real_ms < 400.0 {
        "04_220-400ms"
    } else {
        "05_>=400ms"
    }
}

/// Interior turn angle in `[0, 180]` degrees between `P_prev - A` and `B - A`
/// (`0 deg` = exact fold-back reversal, `180 deg` = straight continuation).
fn turn_angle_bucket(prev_edge: ContextEdge, cur_edge: ContextEdge) -> &'static str {
    if !prev_edge.valid || !cur_edge.valid {
        return "00_no_prev";
    }
    let len_prev = prev_edge.delta.len();
    let len_cur = cur_edge.delta.len();
    if len_prev <= 1e-6 || len_cur <= 1e-6 {
        return "00_no_prev";
    }
    // u = P_prev - A = -prev_edge.delta, v = B - A = cur_edge.delta
    let u = prev_edge.delta.scale(-1.0);
    let v = cur_edge.delta;
    let cos_theta = (u.dot(v) / (len_prev * len_cur)).clamp(-1.0, 1.0);
    let deg = cos_theta.acos().to_degrees();
    if deg < 20.0 {
        "01_<20deg_reversal"
    } else if deg < 60.0 {
        "02_20-60deg"
    } else if deg < 120.0 {
        "03_60-120deg"
    } else if deg < 160.0 {
        "04_120-160deg"
    } else {
        "05_160-180deg_straight"
    }
}
