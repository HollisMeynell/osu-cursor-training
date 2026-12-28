//! Development-set inventory. These windows describe coverage, not action labels.
use crate::alignment::{AlignedObjectKind as Kind, AlignedScore};
use crate::trajectory::{crosses_pause, velocity};
use std::{collections::BTreeMap, io::Write};

pub fn write(
    w: &mut impl Write,
    s: &AlignedScore,
    md5: &str,
    manifest: &str,
) -> Result<(), String> {
    let frames = &s.frames;
    let mut scenes = BTreeMap::new();
    let mut mark = |name: &str, a: f64, b: f64| {
        if b <= a
            || crosses_pause(&s.pauses_real_ms, a, b)
            || s.breaks
                .iter()
                .any(|br| a < br.end_real_ms && b > br.start_real_ms)
        {
            return;
        }
        let l = frames.partition_point(|f| f.time_real_ms <= a);
        let r = frames.partition_point(|f| f.time_real_ms < b);
        if l == 0
            || r >= frames.len()
            || frames[l - 1..=r]
                .windows(2)
                .any(|p| p[1].time_real_ms - p[0].time_real_ms > 64.)
        {
            return;
        }
        let entry = scenes.entry(name.to_owned()).or_insert((0, a, b));
        entry.0 += 1;
    };
    for (i, o) in s.objects.iter().enumerate() {
        let a = o.start_time_real_ms;
        let b = o.end_time_real_ms;
        if let Some((n, curve)) = &o.slider {
            if *n == 1
                && b - a <= 180.
                && let Some(next) = s.objects.get(i + 1)
                && next.kind != Kind::Spinner
                && next.start_time_real_ms > b
            {
                mark("short", a, next.start_time_real_ms);
                if next.start_pos.dist(o.end_pos) >= 180. {
                    mark("short_far", a, next.start_time_real_ms);
                }
            }
            if *n > 1 {
                mark(if n % 2 == 0 { "even" } else { "odd" }, a, b);
                let mut lo = (0f32, 0f32);
                let mut hi = lo;
                for p in curve.path() {
                    lo = (lo.0.min(p.x), lo.1.min(p.y));
                    hi = (hi.0.max(p.x), hi.1.max(p.y));
                }
                if f64::from((hi.0 - lo.0).hypot(hi.1 - lo.1)) <= 2. * s.circle_radius
                    && b - a <= 180.
                {
                    mark("compact", a, b);
                }
            }
            if curve.dist() > 1.1 * o.start_pos.dist(o.end_pos) && *n == 1 {
                mark("bend", a, b);
            }
        }
    }
    for triple in s.objects.windows(3) {
        if triple.iter().all(|o| o.kind == Kind::Circle)
            && triple.windows(2).all(|p| {
                let dt = p[1].start_time_real_ms - p[0].start_time_real_ms;
                dt > 0. && dt <= 200. && p[0].start_pos.dist(p[1].start_pos) >= 180.
            })
        {
            mark(
                "jumps",
                triple[0].start_time_real_ms,
                triple[2].start_time_real_ms,
            );
        }
    }
    let first = s.objects[0].start_time_real_ms;
    let last = s.objects.last().unwrap().end_time_real_ms;
    for p in frames.windows(3) {
        let a = p[0].time_real_ms;
        let b = p[2].time_real_ms;
        if a < first || b > last {
            continue;
        }
        let v = velocity(p[0], p[1]).unwrap().len();
        let u = velocity(p[1], p[2]).unwrap().len();
        if v >= 1. && u <= 0.2 {
            mark("stop", a, b);
        }
        if v == 0. && u == 0. {
            mark("still", a, b);
        }
        if b - a >= 80. {
            mark("sparse", a, b);
        }
    }
    if let Some(&t) = s.pauses_real_ms.first() {
        scenes.insert("pause".into(), (s.pauses_real_ms.len(), t - 250., t + 250.));
    }
    writeln!(w,"{}",serde_json::json!({"source":manifest,"score_id":s.score_id,"map_key":s.map_key,"md5":md5,"rate":s.mods.clock_rate,"hr":s.mods.hard_rock,"mods":s.mods.canonical_label,"duration_ms":last-first,"scenes":scenes})).map_err(|e|e.to_string())
}
