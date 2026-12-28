//! Mod validation, HR coordinate flip, osu!standard stacking, and unified real-time alignment.

use std::collections::{BTreeMap, HashSet};

use rosu_map::section::hit_objects::{Curve, CurveBuffers, HitObjectKind};
use rosu_replay::{Mod as LegacyMod, Replay};

use crate::decode::{DecodedScorePair, ManifestMod, ScoreFailure};

pub const PLAYFIELD_WIDTH: f64 = 512.0;
pub const PLAYFIELD_HEIGHT: f64 = 384.0;
const OBJECT_RADIUS: f64 = 64.0;
const BROKEN_GAMEFIELD_ROUNDING_ALLOWANCE: f32 = 1.00041;
const STACK_DISTANCE_SQ: f32 = 9.0; // 3.0 * 3.0

/// 2D vector in osu! playfield coordinates (512 x 384).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Vec2 {
    pub x: f64,
    pub y: f64,
}

impl Vec2 {
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite()
    }

    pub fn add(self, other: Self) -> Self {
        Self::new(self.x + other.x, self.y + other.y)
    }

    pub fn sub(self, other: Self) -> Self {
        Self::new(self.x - other.x, self.y - other.y)
    }

    pub fn scale(self, s: f64) -> Self {
        Self::new(self.x * s, self.y * s)
    }

    pub fn dot(self, other: Self) -> f64 {
        self.x * other.x + self.y * other.y
    }

    pub fn len_sq(self) -> f64 {
        self.dot(self)
    }

    pub fn len(self) -> f64 {
        self.x.hypot(self.y)
    }

    pub fn dist(self, other: Self) -> f64 {
        self.sub(other).len()
    }

    /// 90-degree rotated local Y axis `(-y, x)`.
    pub fn perp(self) -> Self {
        Self::new(-self.y, self.x)
    }
}

/// Validated v1 Standard mod configuration.
#[derive(Debug, Clone)]
pub struct ModConfig {
    pub canonical_label: String,
    pub hard_rock: bool,
    pub hidden: bool,
    pub clock_rate: f64,
    pub is_custom_rate: bool,
}

/// Explicit provenance flags preventing double-flip or double-clock-scaling bugs.
#[derive(Debug, Clone, Copy)]
#[allow(dead_code)]
pub struct TransformProvenance {
    pub beatmap_y_flipped: bool,
    pub replay_y_already_flipped: bool,
    pub beatmap_time_scaled_to_real_ms: bool,
    pub replay_time_scaled_to_real_ms: bool,
}

/// Type of aligned osu!standard hit object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlignedObjectKind {
    Circle,
    Slider,
    Spinner,
}

/// Single hit object after HR flip, slider endpoint evaluation, osu!standard stacking, and clock scaling.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct AlignedObject {
    pub object_index: usize,
    pub kind: AlignedObjectKind,
    pub start_pos: Vec2,
    pub end_pos: Vec2,
    pub start_time_real_ms: f64,
    pub end_time_real_ms: f64,
    pub stack_height: i32,
    pub slider: Option<(i32, Curve)>,
}

/// Break period on the unified real-time millisecond axis.
#[derive(Debug, Clone, Copy)]
pub struct BreakSpanReal {
    pub start_real_ms: f64,
    pub end_real_ms: f64,
}

/// Replay cursor sample on the unified post-mod playfield & real-time millisecond axis.
#[derive(Debug, Clone, Copy)]
pub struct CursorFrameReal {
    pub time_real_ms: f64,
    pub pos: Vec2,
}

/// Fully aligned beatmap + replay ready for segmentation, quality filtering, and feature extraction.
#[allow(dead_code)]
pub struct AlignedScore {
    pub score_id: String,
    pub map_key: String,
    pub manifest_replay_format: String,
    pub detected_replay_format: &'static str,
    pub mods: ModConfig,
    pub provenance: TransformProvenance,
    pub effective_cs: f32,
    pub effective_ar: f32,
    pub circle_radius: f64,
    pub preempt_real_ms: f64,
    pub objects: Vec<AlignedObject>,
    pub breaks: Vec<BreakSpanReal>,
    pub pauses_real_ms: Vec<f64>,
    pub frames: Vec<CursorFrameReal>,
}

/// Validate mods and align beatmap geometry + replay cursor timeline into unified post-mod coordinates and real ms.
pub fn align_score(mut decoded: DecodedScorePair) -> Result<AlignedScore, ScoreFailure> {
    let score_id = decoded.record.score_id.clone();
    let manifest_fmt = if decoded.record.replay_format.is_empty() {
        "unknown".to_string()
    } else {
        decoded.record.replay_format.clone()
    };

    let make_err = |reason: String, detail: String| ScoreFailure {
        score_id: score_id.clone(),
        manifest_replay_format: manifest_fmt.clone(),
        stage: "alignment",
        reason,
        detail,
    };

    let mods = resolve_and_validate_mods(&decoded.record.mods, &decoded.replay)
        .map_err(|(reason, detail)| make_err(reason, detail))?;

    let Geometry { effective_cs, effective_ar, circle_radius, preempt_real_ms, objects, breaks } =
        align_beatmap(&mut decoded.beatmap, &mods, make_err)?;
    let inv_rate = 1.0 / mods.clock_rate;
    let pauses_real_ms: Vec<f64> = decoded
        .pauses_map_ms
        .iter()
        .map(|&t| (t as f64) * inv_rate)
        .collect();

    // Replay coordinates in osu! .osr (both stable and lazer) are recorded in post-mod playfield space
    // (already flipped for HR), while timestamps are in beatmap ms -> divide by clock_rate once.
    let frames: Vec<CursorFrameReal> = decoded
        .frames
        .iter()
        .map(|f| CursorFrameReal {
            time_real_ms: (f.time_map_ms as f64) * inv_rate,
            pos: Vec2::new(f64::from(f.x), f64::from(f.y)),
        })
        .collect();

    let provenance = TransformProvenance {
        beatmap_y_flipped: mods.hard_rock,
        replay_y_already_flipped: mods.hard_rock,
        beatmap_time_scaled_to_real_ms: true,
        replay_time_scaled_to_real_ms: true,
    };

    let map_key = decoded.record.map_key(&decoded.beatmap_md5_actual);

    Ok(AlignedScore {
        score_id,
        map_key,
        manifest_replay_format: manifest_fmt,
        detected_replay_format: decoded.detected_replay_format.as_str(),
        mods,
        provenance,
        effective_cs,
        effective_ar,
        circle_radius,
        preempt_real_ms,
        objects,
        breaks,
        pauses_real_ms,
        frames,
    })
}

pub struct Geometry {
    pub effective_cs: f32,
    pub effective_ar: f32,
    pub circle_radius: f64,
    pub preempt_real_ms: f64,
    pub objects: Vec<AlignedObject>,
    pub breaks: Vec<BreakSpanReal>,
}

pub fn align_beatmap<E>(
    beatmap: &mut rosu_map::Beatmap,
    mods: &ModConfig,
    make_err: impl Fn(String, String) -> E,
) -> Result<Geometry, E> {
    // Compute effective difficulty matching osu!lazer & osu-beatmap-preview.
    let mut effective_cs = beatmap.circle_size;
    let mut effective_ar = beatmap.approach_rate;
    if mods.hard_rock {
        effective_cs = (effective_cs * 1.3).min(10.0);
        effective_ar = (effective_ar * 1.4).min(10.0);
    }
    if !effective_cs.is_finite() || !effective_ar.is_finite() {
        return Err(make_err(
            "invalid_beatmap_difficulty".to_string(),
            format!("non-finite CS ({effective_cs}) or AR ({effective_ar})"),
        ));
    }

    let difficulty_range = (f64::from(effective_cs) - 5.0) / 5.0;
    let object_scale =
        ((1.0 - f64::from(0.7_f32) * difficulty_range) as f32 / 2.0 * BROKEN_GAMEFIELD_ROUNDING_ALLOWANCE)
            as f64;
    let circle_radius = OBJECT_RADIUS * object_scale;
    if !circle_radius.is_finite() || circle_radius <= 0.0 {
        return Err(make_err(
            "invalid_circle_radius".to_string(),
            format!("computed circle_radius={circle_radius} from CS={effective_cs}"),
        ));
    }

    let preempt_map_ms = calculate_preempt_map_ms(effective_ar);
    let preempt_real_ms = preempt_map_ms / mods.clock_rate;

    // Extract hit objects, applying HR vertical flip ONCE to beatmap objects before stacking.
    let mut bufs = CurveBuffers::default();
    let mut pre_stack = Vec::with_capacity(beatmap.hit_objects.len());

    for (object_index, obj) in beatmap.hit_objects.iter_mut().enumerate() {
        let start_time_map = obj.start_time;
        if !start_time_map.is_finite() || start_time_map.abs() > 86_400_000.0 {
            return Err(make_err(
                "invalid_object_time".to_string(),
                format!("object {object_index} has invalid start_time={start_time_map}"),
            ));
        }

        match &mut obj.kind {
            HitObjectKind::Circle(circle) => {
                let x = f64::from(circle.pos.x);
                let y = if mods.hard_rock {
                    PLAYFIELD_HEIGHT - f64::from(circle.pos.y)
                } else {
                    f64::from(circle.pos.y)
                };
                let pos = Vec2::new(x, y);
                if !pos.is_finite() {
                    return Err(make_err(
                        "invalid_object_coord".to_string(),
                        format!("circle {object_index} has non-finite position"),
                    ));
                }
                pre_stack.push(PreStackObject {
                    object_index,
                    kind: AlignedObjectKind::Circle,
                    start_pos: pos,
                    end_pos: pos,
                    start_time_map,
                    end_time_map: start_time_map,
                    stack_height: 0,
                    slider: None,
                });
            }
            HitObjectKind::Slider(slider) => {
                if mods.hard_rock {
                    slider.pos.y = PLAYFIELD_HEIGHT as f32 - slider.pos.y;
                    // `rosu-map` stores PathControlPoint positions relative to `slider.pos`.
                    for cp in slider.path.control_points_mut() {
                        cp.pos.y = -cp.pos.y;
                    }
                }

                let span_count = slider.span_count();
                if !(1..=10_000).contains(&span_count)
                    || !slider.velocity.is_finite()
                    || slider.velocity <= 0.0
                {
                    return Err(make_err(
                        "invalid_slider_geometry".to_string(),
                        format!(
                            "slider {object_index} has invalid span_count={span_count} or velocity={}",
                            slider.velocity
                        ),
                    ));
                }

                let duration_map = slider.duration_with_bufs(&mut bufs);
                if !duration_map.is_finite() || duration_map < 0.0 || duration_map > 86_400_000.0 {
                    return Err(make_err(
                        "invalid_slider_duration".to_string(),
                        format!("slider {object_index} has invalid duration={duration_map}"),
                    ));
                }

                let end_progress = if span_count % 2 == 1 { 1.0 } else { 0.0 };
                let curve = slider.path.borrowed_curve(&mut bufs);
                let end_rel = curve.position_at(end_progress);

                let start_pos = Vec2::new(f64::from(slider.pos.x), f64::from(slider.pos.y));
                let end_pos = Vec2::new(
                    f64::from(slider.pos.x + end_rel.x),
                    f64::from(slider.pos.y + end_rel.y),
                );
                if !start_pos.is_finite() || !end_pos.is_finite() {
                    return Err(make_err(
                        "invalid_slider_coord".to_string(),
                        format!("slider {object_index} has non-finite start/end coordinate"),
                    ));
                }

                pre_stack.push(PreStackObject {
                    object_index,
                    kind: AlignedObjectKind::Slider,
                    start_pos,
                    end_pos,
                    start_time_map,
                    end_time_map: start_time_map + duration_map,
                    stack_height: 0,
                    slider: Some((span_count, curve.to_owned_curve())),
                });
            }
            HitObjectKind::Spinner(spinner) => {
                let duration_map = if spinner.duration.is_finite() && spinner.duration >= 0.0 {
                    spinner.duration
                } else {
                    0.0
                };
                let center = Vec2::new(PLAYFIELD_WIDTH * 0.5, PLAYFIELD_HEIGHT * 0.5);
                pre_stack.push(PreStackObject {
                    object_index,
                    kind: AlignedObjectKind::Spinner,
                    start_pos: center,
                    end_pos: center,
                    start_time_map,
                    end_time_map: start_time_map + duration_map,
                    stack_height: 0,
                    slider: None,
                });
            }
            HitObjectKind::Hold(_) => {
                return Err(make_err(
                    "unsupported_hold_object".to_string(),
                    format!("object {object_index} is a mania Hold object in a standard beatmap"),
                ));
            }
        }
    }

    // Apply osu!standard stacking in beatmap-ms space, then shift coordinates by stack offset.
    let stack_leniency = if beatmap.stack_leniency.is_finite() {
        beatmap.stack_leniency
    } else {
        0.7
    };
    let stack_threshold = (preempt_map_ms as i64) as f32 * stack_leniency;
    apply_stacking(
        &mut pre_stack,
        beatmap.format_version,
        stack_threshold,
    );

    let inv_rate = 1.0 / mods.clock_rate;
    let objects: Vec<AlignedObject> = pre_stack
        .into_iter()
        .map(|obj| {
            let stack_offset = if obj.kind == AlignedObjectKind::Spinner {
                0.0
            } else {
                f64::from(obj.stack_height as f32 * object_scale as f32 * -6.4_f32)
            };
            AlignedObject {
                object_index: obj.object_index,
                kind: obj.kind,
                start_pos: Vec2::new(
                    obj.start_pos.x + stack_offset,
                    obj.start_pos.y + stack_offset,
                ),
                end_pos: Vec2::new(obj.end_pos.x + stack_offset, obj.end_pos.y + stack_offset),
                start_time_real_ms: obj.start_time_map * inv_rate,
                end_time_real_ms: obj.end_time_map * inv_rate,
                stack_height: obj.stack_height,
                slider: obj.slider,
            }
        })
        .collect();

    let breaks: Vec<BreakSpanReal> = beatmap
        .breaks
        .iter()
        .filter(|b| b.start_time.is_finite() && b.end_time.is_finite() && b.end_time > b.start_time)
        .map(|b| BreakSpanReal {
            start_real_ms: b.start_time * inv_rate,
            end_real_ms: b.end_time * inv_rate,
        })
        .collect();

    Ok(Geometry { effective_cs, effective_ar, circle_radius, preempt_real_ms, objects, breaks })
}

/// Standard osu! preempt formula in beatmap milliseconds (before clock rate scaling).
pub fn calculate_preempt_map_ms(approach_rate: f32) -> f64 {
    let ar = f64::from(approach_rate);
    if ar > 5.0 {
        1200.0 + (450.0 - 1200.0) * ((ar - 5.0) / 5.0)
    } else if ar < 5.0 {
        1200.0 + (1200.0 - 1800.0) * ((ar - 5.0) / 5.0)
    } else {
        1200.0
    }
}

/// Resolve v1 supported mods from manifest + replay header, rejecting unsupported or conflicting setups.
fn resolve_and_validate_mods(
    manifest_mods: &[ManifestMod],
    replay: &Replay,
) -> Result<ModConfig, (String, String)> {
    // 1. Always inspect replay header / lazer_score_info mods for cross-check.
    let replay_lazer_mods = extract_lazer_info_mods(replay)?;

    // Parse manifest mods (source of truth from Realm Score.Mods).
    let primary_mods = parse_mod_list(manifest_mods, "manifest")?;

    // Cross-check against replay header / lazer_score_info so silent mismatches never slip through.
    if let Some(ref lazer_mods) = replay_lazer_mods {
        let replay_parsed = parse_mod_list(lazer_mods, "replay_lazer_score_info")?;
        if primary_mods.hard_rock != replay_parsed.hard_rock
            || (primary_mods.clock_rate - replay_parsed.clock_rate).abs() > 1e-4
        {
            return Err((
                "mod_mismatch_manifest_vs_replay".to_string(),
                format!(
                    "manifest mods '{}' (HR={}, rate={:.4}) != replay lazer_score_info '{}' (HR={}, rate={:.4})",
                    primary_mods.canonical_label,
                    primary_mods.hard_rock,
                    primary_mods.clock_rate,
                    replay_parsed.canonical_label,
                    replay_parsed.hard_rock,
                    replay_parsed.clock_rate
                ),
            ));
        }
    } else {
        // Legacy .osr bitmask cross-check.
        check_legacy_mod_bits(replay.mods, &primary_mods)?;
    }

    Ok(primary_mods)
}

fn extract_lazer_info_mods(replay: &Replay) -> Result<Option<Vec<ManifestMod>>, (String, String)> {
    let Some(ref info) = replay.lazer_score_info else {
        return Ok(None);
    };
    let val = serde_json::to_value(&info.mods).map_err(|e| {
        (
            "replay_mod_serialize_error".to_string(),
            format!("failed inspecting lazer_score_info.mods: {e}"),
        )
    })?;
    let Some(arr) = val.as_array() else {
        return Err((
            "replay_mod_format_error".to_string(),
            "lazer_score_info.mods did not serialize to a JSON array".to_string(),
        ));
    };

    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        if let Some(acronym) = item.as_str() {
            out.push(ManifestMod {
                acronym: acronym.to_string(),
                settings: None,
            });
        } else if let Some(obj) = item.as_object() {
            let acronym = obj
                .get("acronym")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    (
                        "replay_mod_format_error".to_string(),
                        "lazer_score_info mod entry missing string 'acronym'".to_string(),
                    )
                })?
                .to_string();
            let settings = match obj.get("settings") {
                Some(serde_json::Value::Object(map)) if !map.is_empty() => Some(
                    map.iter()
                        .map(|(k, v)| (k.clone(), v.clone()))
                        .collect::<BTreeMap<_, _>>(),
                ),
                _ => None,
            };
            out.push(ManifestMod { acronym, settings });
        } else {
            return Err((
                "replay_mod_format_error".to_string(),
                format!("unexpected lazer_score_info mod JSON value: {item}"),
            ));
        }
    }
    Ok(Some(out))
}

fn parse_mod_list(mods: &[ManifestMod], source: &str) -> Result<ModConfig, (String, String)> {
    let mut hard_rock = false;
    let mut hidden = false;
    let mut speed_up_rate: Option<(f64, bool)> = None;
    let mut slow_down_rate: Option<(f64, bool)> = None;
    let mut seen = HashSet::new();

    for m in mods {
        let code = m.acronym.trim().to_ascii_uppercase();
        if code.is_empty() || code == "NM" {
            continue;
        }
        if !seen.insert(code.clone()) {
            return Err((
                "duplicate_mod".to_string(),
                format!("{source} contains duplicate mod '{code}'"),
            ));
        }

        match code.as_str() {
            // Auto / non-human cursor mods: explicitly excluded.
            "AT" | "CN" | "AP" | "RX" | "TD" => {
                return Err((
                    format!("auto_or_nonhuman_mod:{code}"),
                    format!("{source} contains non-human/auto cursor mod '{code}'"),
                ));
            }
            // Neutral mods that do not change playfield coordinates, CS, AR, or clock rate.
            "CL" | "NF" | "SD" | "PF" | "SV2" => {
                // Classic / fail-only mods do not alter geometry or time axis.
            }
            "HD" => {
                if let Some(settings) = &m.settings {
                    for key in settings.keys() {
                        if key != "only_fade_approach_circles" {
                            return Err((
                                format!("unsupported_mod_setting:HD.{key}"),
                                format!("{source}: unsupported HD setting '{key}'"),
                            ));
                        }
                    }
                }
                hidden = true;
            }
            "HR" => {
                if let Some(settings) = &m.settings
                    && !settings.is_empty()
                {
                    return Err((
                        "unsupported_mod_setting:HR".to_string(),
                        format!("{source}: unexpected HR settings {:?}", settings),
                    ));
                }
                hard_rock = true;
            }
            "DT" | "NC" => {
                if speed_up_rate.is_some() {
                    return Err((
                        "conflicting_speed_mods".to_string(),
                        format!("{source}: both DT and NC present"),
                    ));
                }
                let (rate, is_custom) = parse_rate_mod_settings(
                    &code,
                    m.settings.as_ref(),
                    1.5,
                    (1.0, 2.5),
                    source,
                )?;
                speed_up_rate = Some((rate, is_custom));
            }
            "HT" | "DC" => {
                if slow_down_rate.is_some() {
                    return Err((
                        "conflicting_speed_mods".to_string(),
                        format!("{source}: both HT and DC present"),
                    ));
                }
                let (rate, is_custom) = parse_rate_mod_settings(
                    &code,
                    m.settings.as_ref(),
                    0.75,
                    (0.25, 1.0),
                    source,
                )?;
                slow_down_rate = Some((rate, is_custom));
            }
            other => {
                return Err((
                    format!("unsupported_mod:{other}"),
                    format!("{source} contains unsupported v1 mod '{other}'"),
                ));
            }
        }
    }

    if speed_up_rate.is_some() && slow_down_rate.is_some() {
        return Err((
            "conflicting_speed_mods".to_string(),
            format!("{source}: cannot combine DT/NC with HT/DC"),
        ));
    }

    let (clock_rate, is_custom_rate, rate_tag) = if let Some((rate, custom)) = speed_up_rate {
        (rate, custom, Some(("DT", custom, rate)))
    } else if let Some((rate, custom)) = slow_down_rate {
        (rate, custom, Some(("HT", custom, rate)))
    } else {
        (1.0, false, None)
    };

    let mut label = String::new();
    if hidden {
        label.push_str("HD");
    }
    if hard_rock {
        label.push_str("HR");
    }
    if let Some((tag, custom, rate)) = rate_tag {
        label.push_str(tag);
        if custom {
            label.push_str(&format!("({rate:.2}x)"));
        }
    }
    if label.is_empty() {
        label.push_str("NM");
    }

    Ok(ModConfig {
        canonical_label: label,
        hard_rock,
        hidden,
        clock_rate,
        is_custom_rate,
    })
}

fn parse_rate_mod_settings(
    code: &str,
    settings: Option<&BTreeMap<String, serde_json::Value>>,
    default_rate: f64,
    (min_exclusive_or_inclusive, max_inclusive_or_exclusive): (f64, f64),
    source: &str,
) -> Result<(f64, bool), (String, String)> {
    let mut rate = default_rate;
    let mut is_custom = false;

    if let Some(map) = settings {
        for (key, val) in map {
            match key.as_str() {
                "speed_change" => {
                    let Some(v) = val.as_f64().filter(|v| v.is_finite()) else {
                        return Err((
                            format!("invalid_speed_change:{code}"),
                            format!("{source}: {code}.speed_change is not a finite number: {val}"),
                        ));
                    };
                    let in_range = if default_rate > 1.0 {
                        v > min_exclusive_or_inclusive && v <= max_inclusive_or_exclusive
                    } else {
                        v >= min_exclusive_or_inclusive && v < max_inclusive_or_exclusive
                    };
                    if !in_range {
                        return Err((
                            format!("out_of_range_speed_change:{code}"),
                            format!(
                                "{source}: {code}.speed_change={v} outside expected range ({min_exclusive_or_inclusive}, {max_inclusive_or_exclusive})"
                            ),
                        ));
                    }
                    rate = v;
                    is_custom = (v - default_rate).abs() > 1e-6;
                }
                "adjust_pitch" => {
                    if !val.is_boolean() {
                        return Err((
                            format!("invalid_mod_setting:{code}.adjust_pitch"),
                            format!("{source}: {code}.adjust_pitch is not a bool: {val}"),
                        ));
                    }
                }
                other => {
                    return Err((
                        format!("unsupported_mod_setting:{code}.{other}"),
                        format!("{source}: unsupported {code} setting '{other}'"),
                    ));
                }
            }
        }
    }

    Ok((rate, is_custom))
}

fn check_legacy_mod_bits(bits: LegacyMod, primary: &ModConfig) -> Result<(), (String, String)> {
    let raw = bits.value();

    // Forbidden auto / non-human cursor legacy bits.
    for (flag, name) in [
        (LegacyMod::AUTOPLAY, "AT"),
        (LegacyMod::CINEMA, "CN"),
        (LegacyMod::AUTOPILOT, "AP"),
        (LegacyMod::RELAX, "RX"),
        (LegacyMod::TOUCH_DEVICE, "TD"),
    ] {
        if bits.contains(flag) {
            return Err((
                format!("auto_or_nonhuman_mod:{name}"),
                format!("legacy .osr header mod bitmask 0x{raw:08x} includes {name}"),
            ));
        }
    }

    // Unsupported v1 legacy bits.
    for (flag, name) in [
        (LegacyMod::EASY, "EZ"),
        (LegacyMod::FLASHLIGHT, "FL"),
        (LegacyMod::SPUN_OUT, "SO"),
        (LegacyMod::RANDOM, "RD"),
        (LegacyMod::TARGET, "TP"),
        (LegacyMod::MIRROR, "MR"),
    ] {
        if bits.contains(flag) {
            return Err((
                format!("unsupported_mod:{name}"),
                format!("legacy .osr header mod bitmask 0x{raw:08x} includes unsupported mod {name}"),
            ));
        }
    }

    let legacy_hr = bits.contains(LegacyMod::HARD_ROCK);
    let legacy_dt = bits.contains(LegacyMod::DOUBLE_TIME) || bits.contains(LegacyMod::NIGHTCORE);
    let legacy_ht = bits.contains(LegacyMod::HALF_TIME);

    let manifest_dt = primary.clock_rate > 1.0 + 1e-6;
    let manifest_ht = primary.clock_rate < 1.0 - 1e-6;

    if legacy_hr != primary.hard_rock || legacy_dt != manifest_dt || legacy_ht != manifest_ht {
        return Err((
            "mod_mismatch_manifest_vs_replay".to_string(),
            format!(
                "manifest mods '{}' (HR={}, DT={}, HT={}) != legacy .osr bitmask 0x{raw:08x} (HR={legacy_hr}, DT={legacy_dt}, HT={legacy_ht})",
                primary.canonical_label, primary.hard_rock, manifest_dt, manifest_ht
            ),
        ));
    }

    Ok(())
}

struct PreStackObject {
    slider: Option<(i32, Curve)>,
    object_index: usize,
    kind: AlignedObjectKind,
    start_pos: Vec2,
    end_pos: Vec2,
    start_time_map: f64,
    end_time_map: f64,
    stack_height: i32,
}

fn positions_overlap(a: Vec2, b: Vec2) -> bool {
    let dx = a.x as f32 - b.x as f32;
    let dy = a.y as f32 - b.y as f32;
    dx * dx + dy * dy < STACK_DISTANCE_SQ
}

/// osu!standard stacking algorithm (ported from `OsuBeatmapProcessor` / `osu-beatmap-preview`).
fn apply_stacking(objects: &mut [PreStackObject], format_version: i32, stack_threshold: f32) {
    if objects.len() < 2 {
        return;
    }
    if format_version >= 6 {
        apply_stacking_modern(objects, stack_threshold);
    } else {
        apply_stacking_old(objects, stack_threshold);
    }
}

fn apply_stacking_modern(objects: &mut [PreStackObject], stack_threshold: f32) {
    for i in (1..objects.len()).rev() {
        if objects[i].stack_height != 0 || objects[i].kind == AlignedObjectKind::Spinner {
            continue;
        }

        let mut object_i = i;
        if objects[i].kind == AlignedObjectKind::Circle {
            let mut n = i;
            while n > 0 {
                n -= 1;
                if objects[n].kind == AlignedObjectKind::Spinner {
                    continue;
                }

                if (objects[object_i].start_time_map - objects[n].end_time_map) as f32
                    > stack_threshold
                {
                    break;
                }

                if objects[n].kind == AlignedObjectKind::Slider
                    && positions_overlap(objects[n].end_pos, objects[object_i].start_pos)
                {
                    let offset = objects[object_i].stack_height - objects[n].stack_height + 1;
                    let slider_end = objects[n].end_pos;
                    for obj_j in objects.iter_mut().take(i + 1).skip(n + 1) {
                        if positions_overlap(slider_end, obj_j.start_pos) {
                            obj_j.stack_height -= offset;
                        }
                    }
                    break;
                }

                if positions_overlap(objects[n].start_pos, objects[object_i].start_pos) {
                    objects[n].stack_height = objects[object_i].stack_height + 1;
                    object_i = n;
                }
            }
        } else if objects[i].kind == AlignedObjectKind::Slider {
            let mut n = i;
            while n > 0 {
                n -= 1;
                if objects[n].kind == AlignedObjectKind::Spinner {
                    continue;
                }

                if (objects[object_i].start_time_map - objects[n].start_time_map) as f32
                    > stack_threshold
                {
                    break;
                }

                if positions_overlap(objects[n].end_pos, objects[object_i].start_pos) {
                    objects[n].stack_height = objects[object_i].stack_height + 1;
                    object_i = n;
                }
            }
        }
    }
}

fn apply_stacking_old(objects: &mut [PreStackObject], stack_threshold: f32) {
    for i in 0..objects.len() {
        if objects[i].stack_height != 0 && objects[i].kind != AlignedObjectKind::Slider {
            continue;
        }

        let mut start_time = objects[i].end_time_map;
        let mut slider_stack = 0;
        let pos_i = objects[i].start_pos;
        let pos_2 = if objects[i].kind == AlignedObjectKind::Slider {
            objects[i].end_pos
        } else {
            pos_i
        };

        for j in (i + 1)..objects.len() {
            if objects[j].start_time_map - f64::from(stack_threshold) > start_time {
                break;
            }

            if positions_overlap(objects[j].start_pos, pos_i) {
                objects[i].stack_height += 1;
                start_time = objects[j].start_time_map;
            } else if positions_overlap(objects[j].start_pos, pos_2) {
                slider_stack += 1;
                objects[j].stack_height -= slider_stack;
                start_time = objects[j].start_time_map;
            }
        }
    }
}
