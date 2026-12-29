//! Offline, normal-speed osu!standard movement preview. No source replay is read.
use crate::{
    alignment::{AlignedObjectKind, Geometry, ModConfig, Vec2, align_beatmap},
    decode::load_manifest,
    inference::Model,
    trajectory::{self, INITIAL},
};
use md5::{Digest, Md5};
use rosu_map::{Beatmap, section::general::GameMode as MapMode};
use rosu_replay::{GameMode, Key, Mod, Replay, ReplayEvent, ReplayEventOsu};
use std::{fs, path::Path};

fn read(path: &Path) -> Result<Vec<u8>, String> {
    fs::read(path).map_err(|e| format!("{}: {e}", path.display()))
}

pub fn run(run_dir: &Path, id: i32) -> Result<(), String> {
    if id <= 0 {
        return Err("expected a positive beatmap ID".into());
    }
    let catalog = load_manifest(Path::new("data/catalog/manifest.jsonl"), None)?;
    let record = catalog
        .records
        .iter()
        .find(|r| r.beatmap_id == Some(id))
        .ok_or_else(|| format!("beatmap {id} missing from catalog; refresh with just catalog"))?;
    render(run_dir, Path::new(&record.beatmap_path), &id.to_string(), Some(&record.beatmap_md5))
}

pub fn run_osu(run_dir: &Path, path: &Path) -> Result<(), String> {
    let stem = path.file_stem().ok_or("expected a .osu file path")?;
    render(run_dir, path, &stem.to_string_lossy(), None)
}

fn render(run_dir: &Path, path: &Path, stem: &str, expected_md5: Option<&str>) -> Result<(), String> {
    let data = read(path)?;
    let hash = format!("{:x}", Md5::digest(&data));
    if expected_md5.is_some_and(|expected| !hash.eq_ignore_ascii_case(expected)) {
        return Err("beatmap MD5 mismatch; refresh catalog".into());
    }
    let dir = run_dir.join("previews");
    let bytes = read(&dir.join("model/model.bin"))?;
    let mut model = Model::from_bytes(&bytes)?;
    let meta: serde_json::Value = serde_json::from_slice(&read(&dir.join("model/model_meta.json"))?)
        .map_err(|e| e.to_string())?;
    if let Some(options) = meta.get("sampling") {
        if let Some(value) = options.get("mode_strength") {
            model.mode_strength = value.as_f64().ok_or("invalid mode_strength")? as f32;
            if !model.mode_strength.is_finite() || model.mode_strength < 0. {
                return Err("invalid mode_strength".into());
            }
        }
        if let Some(value) = options.get("landing_temperature") {
            let temp = value.as_f64().ok_or("invalid landing_temperature")? as f32;
            if !temp.is_finite() || temp < 0. {
                return Err("invalid landing_temperature".into());
            }
            model.landing_temperature = Some(temp);
        }
        if let Some(value) = options.get("landing_strength") {
            model.landing_strength = value.as_f64().ok_or("invalid landing_strength")? as f32;
            if !model.landing_strength.is_finite() || model.landing_strength < 0. {
                return Err("invalid landing_strength".into());
            }
        }
        model.temperature = options["temperature"].as_f64().ok_or("invalid temperature")? as f32;
        model.noise_ms = options["noise_ms"].as_f64().ok_or("invalid noise_ms")? as f32;
        if !model.temperature.is_finite() || model.temperature < 0.
            || !model.noise_ms.is_finite() || model.noise_ms <= 0.
        {
            return Err("invalid sampling parameters".into());
        }
    }
    let mut map = Beatmap::from_bytes(&data).map_err(|e| e.to_string())?;
    if map.mode != MapMode::Osu || map.hit_objects.is_empty() {
        return Err("expected a nonempty osu!standard map".into());
    }
    let mods = ModConfig {
        canonical_label: "NF".into(),
        hard_rock: false,
        hidden: false,
        clock_rate: 1.,
        is_custom_rate: false,
    };
    let geometry = align_beatmap(&mut map, &mods, |_, detail| detail)?;
    let (timeline, paths) = generate(&geometry, &mut model)?;
    let moves = paths.len();
    let trajectory_path = dir.join(format!("{stem}.trajectory.json"));
    let json = serde_json::to_vec(&serde_json::json!({"segments": paths})).map_err(|e| e.to_string())?;
    fs::write(&trajectory_path, json).map_err(|e| format!("{}: {e}", trajectory_path.display()))?;
    println!("Web: {}", trajectory_path.display());
    let name = run_dir.file_name().unwrap_or_default().to_string_lossy();
    // Distinguish different trajectories even when run name and weights are unchanged.
    let mut digest = Md5::new();
    digest.update(hash.as_bytes());
    digest.update(name.as_bytes());
    for event in &timeline.events {
        if let ReplayEvent::Osu(frame) = event {
            digest.update(frame.time_delta.to_le_bytes());
            digest.update(frame.x.to_le_bytes());
            digest.update(frame.y.to_le_bytes());
            digest.update(frame.keys.value().to_le_bytes());
        }
    }
    let replay = Replay {
        mode: GameMode::Std,
        game_version: 20240101,
        replay_hash: format!("{:x}", digest.finalize()),
        beatmap_hash: hash,
        username: format!("CursorPreview-{name}"),
        count_300: 0,
        count_100: 0,
        count_50: 0,
        count_geki: 0,
        count_katu: 0,
        count_miss: geometry
            .objects
            .len()
            .try_into()
            .map_err(|_| "too many objects for legacy replay")?,
        score: 0,
        max_combo: 0,
        perfect: false,
        mods: Mod::NO_FAIL,
        life_bar_graph: None,
        timestamp: chrono::Utc::now(),
        replay_data: timeline.events,
        replay_id: 0,
        rng_seed: Some(42),
        lazer_score_info: None,
    };
    let output = dir.join(format!("{stem}.osr"));
    let packed = replay.pack().map_err(|e| e.to_string())?;
    fs::write(&output, packed).map_err(|e| format!("{}: {e}", output.display()))?;
    println!(
        "{} [{}] | {} objects, {moves} neural steps, {} frames | NF, alternating keys\n{}",
        map.title,
        map.version,
        geometry.objects.len(),
        replay.replay_data.len(),
        output.display()
    );
    Ok(())
}

#[derive(Default)]
struct Timeline {
    time: i32,
    events: Vec<ReplayEvent>,
    changes: std::collections::VecDeque<(i32, u32, bool)>,
    keys: u32,
    position: Option<Vec2>,
}

impl Timeline {
    // Legacy standard keyboard frames also carry the corresponding mouse bit.
    fn with_keys(objects: &[(i32, Option<i32>)]) -> Self {
        let buttons = [
            Key::K1.value() | Key::M1.value(),
            Key::K2.value() | Key::M2.value(),
        ];
        let mut changes = Vec::with_capacity(objects.len() * 2);
        for (i, &(start, tail)) in objects.iter().enumerate() {
            let button = buttons[i % 2];
            // Hold through the tail. Leave an up frame before reusing this key.
            let mut release = tail.map_or(start + 36, |end| end + 1);
            if let Some(&(next, _)) = objects.get(i + 2) {
                release = release.min(next - 1);
            }
            changes.push((start, button, true));
            changes.push((release.max(start + 1), button, false));
        }
        changes.sort_by_key(|&(t, _, down)| (t, down));
        Self { changes: changes.into(), ..Self::default() }
    }

    fn push(&mut self, t: i32, p: Vec2) -> Result<(), String> {
        if !p.is_finite() {
            return Err(format!("invalid cursor at {t}ms"));
        }
        if !self.events.is_empty() && t <= self.time {
            return Ok(());
        }
        // Split movement intervals at input edges, including those between 4 ms frames.
        let start = self.time;
        let from = self.position.unwrap_or(p);
        while let Some(&(at, _, _)) = self.changes.front() {
            if at > t {
                break;
            }
            while let Some(&(time, button, down)) = self.changes.front() {
                if time != at {
                    break;
                }
                self.changes.pop_front();
                if down {
                    self.keys |= button;
                } else {
                    self.keys &= !button;
                }
            }
            if at < t && at > start && self.position.is_some() {
                let u = f64::from(at - start) / f64::from(t - start);
                self.emit(at, from.add(p.sub(from).scale(u)));
            }
        }
        self.emit(t, p);
        Ok(())
    }

    fn emit(&mut self, t: i32, p: Vec2) {
        self.events.push(ReplayEvent::Osu(ReplayEventOsu {
            time_delta: t - self.time,
            x: p.x as f32,
            y: p.y as f32,
            keys: Key(self.keys),
        }));
        self.time = t;
        self.position = Some(p);
    }

    // Include the exact rounded endpoint even when the duration isn't a multiple of 4 ms.
    fn span(&mut self, start: i32, end: i32, at: impl Fn(f64) -> Vec2) -> Result<(), String> {
        if end <= start {
            return Ok(());
        }
        for t in (start + 4..end).step_by(4).chain(std::iter::once(end)) {
            self.push(t, at(f64::from(t - start) / f64::from(end - start)))?;
        }
        Ok(())
    }
}

type WebSegment = (i32, i32, [[f64; 2]; 16]);

fn generate(g: &Geometry, model: &mut Model) -> Result<(Timeline, Vec<WebSegment>), String> {
    let clock = trajectory::timeline(&g.objects, &g.breaks, g.preempt_real_ms, g.circle_radius, model.step_ms);
    let steps = &clock.steps;
    let objects: Vec<_> = g.objects.iter().map(|o| {
        let tail = (o.kind != AlignedObjectKind::Circle)
            .then(|| o.end_time_real_ms.ceil() as i32);
        (o.start_time_real_ms.round() as i32, tail)
    }).collect();
    let mut track = Timeline::with_keys(&objects);
    let mut from = INITIAL;
    let mut time = steps.first().ok_or("empty preview timeline")?.start.round() as i32;
    track.push(time, from)?;
    // These intervals are excluded when constructing the training sequences.
    let spinners: Vec<_> = g
        .objects
        .iter()
        .filter(|o| o.kind == AlignedObjectKind::Spinner)
        .collect();
    let blocked = |s: &trajectory::Step| {
        let end = s.points[3].time;
        let spin = spinners
            .iter()
            .copied()
            .find(|o| s.start < o.end_time_real_ms && end > o.start_time_real_ms);
        let pause = g
            .breaks
            .iter()
            .any(|b| s.start < b.end_real_ms && end > b.start_real_ms);
        (spin, pause)
    };
    let mut i = 0;
    let mut paths = Vec::new();
    while i < steps.len() {
        let (spin, pause) = blocked(&steps[i]);
        if spin.is_some() || pause {
            let end = steps[i].points[3].time.round() as i32;
            if let Some(o) = spin {
                let pos = |u: f64| {
                    let t = f64::from(time) + u * f64::from(end - time);
                    let dt = t - o.start_time_real_ms;
                    let angle = dt * std::f64::consts::TAU / 200.;
                    let r = 70. * (dt.min(o.end_time_real_ms - t) / 100.).clamp(0., 1.);
                    o.start_pos
                        .add(Vec2::new(angle.cos(), angle.sin()).scale(r))
                };
                let offset = from.sub(pos(0.));
                track.span(time, end, |u| pos(u).add(offset.scale(1. - u)))?;
                from = pos(1.);
            } else {
                track.push(end, from)?;
            }
            time = end;
            i += 1;
            continue;
        }
        let first = i;
        while i < steps.len() && matches!(blocked(&steps[i]), (None, false)) {
            i += 1;
        }
        let segment = &steps[first..i];
        let notes: Vec<_> = g.objects.iter()
            .filter(|o| o.kind != AlignedObjectKind::Spinner)
            .map(|o| o.start_time_real_ms)
            .filter(|&t| t > segment[0].start && t <= segment.last().unwrap().points[3].time + 0.01)
            .collect();
        let labels = model.predict(segment, g.circle_radius, g.preempt_real_ms, &notes);
        // The model restarts without the previous segment's cursor. Ease in
        // from the actual last position, fully releasing before the first hit.
        let entry = from;
        let t0 = segment[0].start;
        let first_hit = notes.first().copied().unwrap_or(segment.last().unwrap().points[3].time);
        let warm_ms = (first_hit - t0).min(160.);
        for (step, residual) in segment.iter().zip(labels) {
            let start = time;
            let mut knots = vec![(time, from)];
            for mut frame in step.restore(residual, g.circle_radius) {
                let u = (frame.time_real_ms - t0) / warm_ms;
                if u < 1. {
                    frame.pos = entry.add(frame.pos.sub(entry).scale(u * u * (3. - 2. * u)));
                }
                let end = frame.time_real_ms.round() as i32;
                if end <= time {
                    continue;
                }
                let delta = frame.pos.sub(from);
                track.span(time, end, |u| from.add(delta.scale(u)))?;
                from = frame.pos;
                time = end;
                knots.push((time, from));
            }
            if time > start {
                // Resample only the Web view; keep replay frame timing unchanged.
                let points = std::array::from_fn(|i| {
                    let t = f64::from(start) + f64::from(time - start) * i as f64 / 15.;
                    let j = knots.partition_point(|&(ms, _)| f64::from(ms) < t).max(1);
                    let (a, p) = knots[j - 1];
                    let (b, q) = knots[j];
                    let point = p.add(q.sub(p).scale((t - f64::from(a)) / f64::from(b - a)));
                    [point.x, point.y]
                });
                paths.push((start, time, points));
            }
        }
    }
    track.push(time + 1000, from)?;
    Ok((track, paths))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn alternating_edges_split_motion_and_hold_through_tails() {
        let mut track = Timeline::with_keys(&[(3, None), (13, Some(50)), (33, Some(70))]);
        track.push(0, Vec2::default()).unwrap();
        track.span(0, 80, |u| Vec2::new(80. * u, 0.)).unwrap();
        let (mut t, mut keys) = (0, 0);
        let mut edges = vec![];
        for event in track.events {
            let ReplayEvent::Osu(f) = event else { panic!() };
            t += f.time_delta;
            assert_eq!(f.x, t as f32);
            if keys != f.keys.value() {
                keys = f.keys.value();
                edges.push((t, keys));
            }
        }
        assert_eq!(edges, [(3, 5), (13, 15), (32, 10), (33, 15), (51, 5), (71, 0)]);
    }

    #[test]
    fn timeline_keeps_endpoints_and_no_keys() {
        let mut track = Timeline::default();
        track.push(-20, Vec2::default()).unwrap();
        track.span(-20, 3, |u| Vec2::new(100. * u, 0.)).unwrap();
        track.push(3, Vec2::default()).unwrap();
        let mut time = 0;
        for (i, event) in track.events.iter().enumerate() {
            let ReplayEvent::Osu(f) = event else { panic!() };
            assert!(i == 0 || (1..=4).contains(&f.time_delta));
            assert_eq!(f.keys.value(), 0);
            time += f.time_delta;
            if time == 3 {
                assert_eq!(f.x, 100.);
            }
        }
        assert_eq!(time, 3);
    }
}
