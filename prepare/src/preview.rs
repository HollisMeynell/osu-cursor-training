//! Offline, normal-speed osu!standard movement preview. No source replay is read.
use crate::{
    alignment::{Geometry, ModConfig, Vec2, align_beatmap},
    decode::load_manifest,
    features::{SAMPLE_POINTS, reconstruct_target_points},
    inference::Model,
    segments::preview_features,
};
use md5::{Digest, Md5};
use rosu_map::{
    Beatmap,
    section::{
        general::GameMode as MapMode,
        hit_objects::{CurveBuffers, HitObjectKind},
    },
};
use rosu_replay::{GameMode, Key, Mod, Replay, ReplayEvent, ReplayEventOsu};
use std::{fs, path::Path};

fn read(path: &Path) -> Result<Vec<u8>, String> {
    fs::read(path).map_err(|e| format!("{}: {e}", path.display()))
}

pub fn run(run_dir: &Path, id: i32) -> Result<(), String> {
    if id <= 0 {
        return Err("expected a positive beatmap ID".into());
    }
    let dir = run_dir.join("previews");
    let bytes = read(&dir.join("model/model.bin"))?;
    let mut model = Model::from_bytes(&bytes)?;
    let catalog = load_manifest(Path::new("data/catalog/manifest.jsonl"), None)?;
    let record = catalog
        .records
        .iter()
        .find(|r| r.beatmap_id == Some(id))
        .ok_or_else(|| format!("beatmap {id} missing from catalog; refresh with just catalog"))?;
    let data = read(Path::new(&record.beatmap_path))?;
    let hash = format!("{:x}", Md5::digest(&data));
    if !hash.eq_ignore_ascii_case(&record.beatmap_md5) {
        return Err("beatmap MD5 mismatch; refresh catalog".into());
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
    let (timeline, moves) = generate(&mut map, &geometry, &mut model)?;
    let name = run_dir.file_name().unwrap_or_default().to_string_lossy();
    let replay = Replay {
        mode: GameMode::Std,
        game_version: 20240101,
        replay_hash: format!(
            "{:x}",
            Md5::digest(format!("{hash}-{name}-{:x}", Md5::digest(&bytes)))
        ),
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
    let output = dir.join(format!("{id}.osr"));
    let packed = replay.pack().map_err(|e| e.to_string())?;
    fs::write(&output, packed).map_err(|e| format!("{}: {e}", output.display()))?;
    println!(
        "{} [{}] | {} objects, {moves} neural moves, {} frames | NF, no keys\n{}",
        record.title,
        record.difficulty,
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
}

impl Timeline {
    fn push(&mut self, t: i32, p: Vec2) -> Result<(), String> {
        if !p.is_finite() {
            return Err(format!("invalid cursor at {t}ms"));
        }
        if !self.events.is_empty() && t <= self.time {
            return Ok(());
        }
        self.events.push(ReplayEvent::Osu(ReplayEventOsu {
            time_delta: t - self.time,
            x: p.x as f32,
            y: p.y as f32,
            keys: Key(0),
        }));
        self.time = t;
        Ok(())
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

fn interpolate(points: &[Vec2; SAMPLE_POINTS], u: f64) -> Vec2 {
    let f = u * (SAMPLE_POINTS - 1) as f64;
    let i = (f as usize).min(SAMPLE_POINTS - 2);
    points[i].add(points[i + 1].sub(points[i]).scale(f - i as f64))
}

fn generate(
    map: &mut Beatmap,
    g: &Geometry,
    model: &mut Model,
) -> Result<(Timeline, usize), String> {
    let features = preview_features(g);
    let mut track = Timeline::default();
    let mut bufs = CurveBuffers::default();
    let mut moves = 0;
    let mut from = Vec2::new(256., 192.);
    let mut last = g.objects[0].start_time_real_ms.round() as i32 - 600;
    track.push(last, from)?;
    for (obj, input) in g.objects.iter().zip(features) {
        let start = obj.start_time_real_ms.round() as i32;
        let end = obj.end_time_real_ms.round() as i32;
        let dest = obj.start_pos;
        if let Some(x) = input {
            let points = reconstruct_target_points(from, dest, &model.predict(&x)?);
            track.span(last, start, |u| interpolate(&points, u))?;
            moves += 1;
        } else {
            model.reset();
            let depart = last.max(start - 450);
            track.push(depart, from)?;
            track.span(depart, start, |u| {
                from.add(dest.sub(from).scale(u * u * (3. - 2. * u)))
            })?;
        }
        match &mut map.hit_objects[obj.object_index].kind {
            HitObjectKind::Slider(slider) => {
                model.reset();
                let spans = slider.span_count() as f64;
                let curve = slider.path.borrowed_curve(&mut bufs);
                track.span(start, end, |u| {
                    let progress = 1. - ((u * spans) % 2. - 1.).abs();
                    let p = curve.position_at(progress);
                    dest.add(Vec2::new(p.x as f64, p.y as f64))
                })?;
            }
            HitObjectKind::Spinner(_) => {
                track.span(start, end, |u| {
                    let duration = f64::from(end - start);
                    let angle = u * duration * std::f64::consts::TAU / 200.;
                    let radius = 70. * (u.min(1. - u) * duration / 100.).min(1.);
                    dest.add(Vec2::new(angle.cos(), angle.sin()).scale(radius))
                })?;
            }
            _ => {}
        }
        from = obj.end_pos;
        last = end;
    }
    track.push(track.time + 1000, from)?;
    Ok((track, moves))
}

#[cfg(test)]
mod tests {
    use super::*;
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
