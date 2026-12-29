//! Map-only V2 clock and replay-independent geometry, shared by encoding and playback.
use crate::alignment::{
    AlignedObject, AlignedObjectKind as Kind, AlignedScore, BreakSpanReal, CursorFrameReal, Vec2,
    align_score,
};
use crate::decode::{DecodedScorePair, RawCursorFrame};

/// Retain the unmerged frame sequence alongside the two aligned streams.
pub struct Input {
    pub score: AlignedScore,
    pub edges: Vec<Edge>,
    pub raw: Vec<RawCursorFrame>,
}

pub fn align_input(mut decoded: DecodedScorePair) -> Result<Input, String> {
    if decoded.dropped_backwards_frames + decoded.dropped_nonfinite_frames > 0 {
        return Err("nonfinite_or_backward".into());
    }
    let raw = std::mem::take(&mut decoded.frames);
    let mut score = align_score(decoded).map_err(|e| e.reason)?;
    let (frames, edges) = align_frames(&raw, score.mods.clock_rate);
    score.frames = frames;
    Ok(Input { score, edges, raw })
}

#[derive(Debug, PartialEq, Clone, Copy)]
pub enum Event {
    Approach,
    Circle(usize),
    Head(usize),
    Repeat(usize, i32),
    Tail(usize),
    SpinnerStart(usize),
    SpinnerEnd(usize),
    BreakStart,
    BreakEnd,
}

#[derive(Debug)]
pub struct Knot {
    pub time: f64,
    pub events: Vec<Event>,
}

#[derive(Debug, Clone, Copy)]
pub struct Edge {
    pub time: f64,
    pub pressed: u32,
    pub released: u32,
}

/// Only convert back to integer map milliseconds at the replay boundary.
pub fn replay_timestamp(time_real_ms: f64, rate: f64) -> i64 {
    (time_real_ms * rate).round() as i64
}

pub fn align_frames(raw: &[RawCursorFrame], rate: f64) -> (Vec<CursorFrameReal>, Vec<Edge>) {
    let mut edges = Vec::new();
    let mut positions: Vec<CursorFrameReal> = Vec::with_capacity(raw.len());
    let mut keys = 0;
    for f in raw {
        let time = f.time_map_ms as f64 / rate;
        debug_assert_eq!(replay_timestamp(time, rate), f.time_map_ms);
        if keys != f.keys {
            edges.push(Edge {
                time,
                pressed: f.keys & !keys,
                released: keys & !f.keys,
            });
            keys = f.keys;
        }
        let pos = Vec2::new(f.x.into(), f.y.into());
        if let Some(last) = positions.last_mut()
            && last.time_real_ms == time
        {
            last.pos = pos;
        } else {
            positions.push(CursorFrameReal {
                time_real_ms: time,
                pos,
            });
        }
    }
    (positions, edges)
}

pub fn crosses_pause(pauses: &[f64], a: f64, b: f64) -> bool {
    pauses.iter().any(|&t| a < t && t <= b)
}

fn lerp(a: Vec2, b: Vec2, u: f64) -> Vec2 {
    a.add(b.sub(a).scale(u))
}
/// Non-uniform S-curve easing for jumps: linear on fast streams (<=80ms),
/// smoothly transitioning to quintic smootherstep (pause-flick-pause) by 250ms.
fn jump_ease(u: f64, dt_ms: f64) -> f64 {
    let u = u.clamp(0., 1.);
    let alpha = ((dt_ms - 80.) / 170.).clamp(0., 1.);
    let s5 = u * u * u * (u * (6. * u - 15.) + 10.);
    u + alpha * (s5 - u)
}
fn direction(a: Vec2, b: Vec2) -> Vec2 {
    let d = b.sub(a);
    if d.len_sq() == 0. {
        Vec2::default()
    } else {
        d.scale(1. / d.len())
    }
}

pub const INITIAL: Vec2 = Vec2::new(256., 192.);
pub const POINTS: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Reference {
    pub time: f64,
    pub q: Vec2,
    pub incoming: Vec2,
    pub outgoing: Vec2,
}

#[derive(Debug)]
pub struct Step {
    pub start: f64,
    pub slider: [f32; 24],
    pub context: [f32; 12],
    pub points: [Reference; POINTS],
    pub warmup: bool,
}

// One full forward traversal, independent of replay data. The time fields
// describe this step within the entire object, including reverse spans.
fn slider_features(o: &AlignedObject, a: f64, b: f64) -> [f32; 24] {
    let mut x = [0.; 24];
    let Some((n, curve)) = &o.slider else { return x };
    let duration = o.end_time_real_ms - o.start_time_real_ms;
    if duration <= 0. || *n <= 0 { return x; }
    let u = (a - o.start_time_real_ms) / duration;
    let v = (b - o.start_time_real_ms) / duration;
    let phase = (u + v) * 0.5 * f64::from(*n);
    x[..7].copy_from_slice(&[1., (duration / 1000.) as f32, *n as f32,
        u as f32, v as f32, phase.fract() as f32,
        if phase.floor() as i32 % 2 == 0 { 1. } else { -1. }]);
    let mut prev = Vec2::default();
    for i in 1..=8 {
        let p = curve.position_at(i as f64 / 8.);
        let pos = Vec2::new(p.x.into(), p.y.into());
        x[7] += (pos.dist(prev) / 192.) as f32;
        x[6 + i * 2] = (pos.x / 192.) as f32;
        x[7 + i * 2] = (pos.y / 192.) as f32;
        prev = pos;
    }
    x
}

fn smooth_reference(o: &AlignedObject, t: f64) -> Vec2 {
    let Some((n, _)) = &o.slider else { return ball(o, t) };
    let span = (o.end_time_real_ms - o.start_time_real_ms) / f64::from(*n);
    if span <= 0. || t >= o.end_time_real_ms { return ball(o, t); }
    let phase = (t - o.start_time_real_ms).rem_euclid(span);
    // Symmetric low-pass reference, pinned at heads, reversals and tails.
    let h = phase.min(span - phase).min(60.) / 2.;
    ball(o, t).scale(6.)
        .add(ball(o, t - h).add(ball(o, t + h)).scale(4.))
        .add(ball(o, t - 2. * h)).add(ball(o, t + 2. * h)).scale(1. / 16.)
}

pub struct Timeline {
    pub knots: Vec<Knot>,
    pub steps: Vec<Step>,
}

pub(crate) fn ball(o: &AlignedObject, t: f64) -> Vec2 {
    if t >= o.end_time_real_ms {
        return o.end_pos;
    }
    let Some((n, curve)) = &o.slider else {
        return o.start_pos;
    };
    let span =
        (t - o.start_time_real_ms) / (o.end_time_real_ms - o.start_time_real_ms) * f64::from(*n);
    let p = curve.position_at(1. - (span.rem_euclid(2.) - 1.).abs());
    o.start_pos.add(Vec2::new(p.x.into(), p.y.into()))
}

/// Sweep in chronological order. A simultaneous head wins at its instant.
/// Between events the most recently started active slider wins, then the
/// last completed object supplies the origin for the next jump.
struct Sweep<'a> {
    objects: &'a [&'a AlignedObject],
    next: usize,
    active: Vec<&'a AlignedObject>,
    last: Option<&'a AlignedObject>,
}

impl Sweep<'_> {
    fn at(&mut self, time: f64) -> Reference {
        while let Some(o) = self.objects.get(self.next)
            && o.start_time_real_ms <= time
        {
            self.active.push(*o);
            self.next += 1;
        }
        self.active.retain(|o| {
            if o.end_time_real_ms >= time {
                return true;
            }
            if self
                .last
                .is_none_or(|prev| prev.end_time_real_ms <= o.end_time_real_ms)
            {
                self.last = Some(o)
            }
            false
        });
        let prev = self.last.map_or(INITIAL, |o| o.end_pos);
        let next = self.objects.get(self.next);
        let q = if let Some(o) = self.active.last() {
            smooth_reference(o, time)
        } else if let (Some(a), Some(b)) = (self.last, next) {
            let dt = b.start_time_real_ms - a.end_time_real_ms;
            let u = if dt > 0. {
                jump_ease((time - a.end_time_real_ms) / dt, dt)
            } else {
                1.
            };
            lerp(prev, b.start_pos, u)
        } else {
            next.map_or(prev, |o| o.start_pos)
        };
        let origin = self.active.last().map_or(q, |o| o.start_pos);
        let end = self.active.last().map_or(q, |o| o.end_pos);
        Reference {
            time,
            q,
            incoming: direction(prev, origin),
            outgoing: next.map_or(Vec2::default(), |o| direction(end, o.start_pos)),
        }
    }
}

fn slider_extent(o: &AlignedObject) -> f64 {
    let Some((_, curve)) = &o.slider else { return 0. };
    let mut lo = Vec2::new(f64::INFINITY, f64::INFINITY);
    let mut hi = Vec2::new(f64::NEG_INFINITY, f64::NEG_INFINITY);
    for p in curve.path() {
        let (x, y) = (f64::from(p.x), f64::from(p.y));
        lo = Vec2::new(lo.x.min(x), lo.y.min(y));
        hi = Vec2::new(hi.x.max(x), hi.y.max(y));
    }
    if lo.x.is_finite() { lo.dist(hi) } else { 0. }
}

pub fn timeline(
    objects: &[AlignedObject],
    breaks: &[BreakSpanReal],
    preempt: f64,
    radius: f64,
    max_ms: f64,
) -> Timeline {
    assert!(max_ms.is_finite() && max_ms > 0.);
    let radius = radius.max(1.);
    if objects.is_empty() {
        return Timeline {
            knots: vec![],
            steps: vec![],
        };
    }
    let mut sorted: Vec<_> = objects.iter().collect();
    sorted.sort_by(|a, b| a.start_time_real_ms.total_cmp(&b.start_time_real_ms));
    let mut events = Vec::new();
    for o in &sorted {
        let i = o.object_index;
        let (a, b) = (o.start_time_real_ms, o.end_time_real_ms);
        match o.kind {
            Kind::Circle => events.push((a, Event::Circle(i))),
            Kind::Spinner => {
                events.push((a, Event::SpinnerStart(i)));
                events.push((b, Event::SpinnerEnd(i)));
            }
            Kind::Slider => {
                events.push((a, Event::Head(i)));
                let n = o.slider.as_ref().unwrap().0;
                for k in 1..n {
                    events.push((
                        a + (b - a) * f64::from(k) / f64::from(n),
                        Event::Repeat(i, k),
                    ));
                }
                events.push((b, Event::Tail(i)));
            }
        }
    }
    for b in breaks {
        events.extend([
            (b.start_real_ms, Event::BreakStart),
            (b.end_real_ms, Event::BreakEnd),
        ]);
    }
    let approach = sorted[0].start_time_real_ms - preempt.max(2. * max_ms);
    events.push((approach, Event::Approach));
    events.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut knots: Vec<Knot> = Vec::new();
    for (time, event) in events {
        if let Some(k) = knots.last_mut()
            && (k.time - time).abs() < 1e-7
        {
            k.time = time;
            k.events.push(event)
        } else {
            knots.push(Knot {
                time,
                events: vec![event],
            });
        }
    }
    let mut sweep = Sweep {
        objects: &sorted,
        next: 0,
        active: vec![],
        last: None,
    };
    let mut steps = Vec::new();
    for pair in knots.windows(2) {
        let (a, b) = (pair[0].time, pair[1].time);
        let count = ((b - a) / max_ms).ceil() as usize;
        let mut start = a;
        for k in 1..=count {
            let end = if k == count {
                b
            } else {
                a + (b - a) * k as f64 / count as f64
            };
            let points = std::array::from_fn(|j| {
                sweep.at(if j + 1 == POINTS {
                    end
                } else {
                    start + (end - start) * (j + 1) as f64 / POINTS as f64
                })
            });
            let active_slider = sweep.active.iter().rev()
                .find(|o| o.start_time_real_ms <= start && o.slider.is_some())
                .copied();
            let slider = active_slider.map_or([0.; 24], |o| slider_features(o, start, end));
            let mut context = [0f32; 12];
            if k == count {
                for ev in &pair[1].events {
                    match ev {
                        Event::Circle(_) => context[0] = 1.,
                        Event::Head(_) => context[1] = 1.,
                        Event::Repeat(_, _) => context[2] = 1.,
                        Event::Tail(_) => context[3] = 1.,
                        _ => {}
                    }
                }
            }
            let (time_since_prev, time_to_next, jump_progress, jump_dist_r, jump_speed, ball_range_r, slider_speed) =
                if let Some(sl) = active_slider {
                    let next_idx = sorted.partition_point(|x| x.start_time_real_ms <= sl.start_time_real_ms);
                    let next = sorted.get(next_idx).copied();
                    let since = (end - sl.start_time_real_ms).max(0.);
                    let to_next = next.map_or(2000., |n| (n.start_time_real_ms - end).max(0.));
                    let j_dist = next.map_or(0., |n| sl.end_pos.dist(n.start_pos) / radius);
                    let j_dt = next.map_or(1000., |n| (n.start_time_real_ms - sl.end_time_real_ms).max(1.));
                    let j_spd = j_dist / (j_dt / 100.);
                    let (n_spans, curve) = sl.slider.as_ref().unwrap();
                    let dur = (sl.end_time_real_ms - sl.start_time_real_ms).max(1.);
                    let s_spd = (curve.dist() * f64::from(*n_spans) / radius) / (dur / 100.);
                    let b_range = slider_extent(sl) / radius;
                    (since, to_next, 0., j_dist, j_spd, b_range, s_spd)
                } else {
                    let prev_obj = sweep.last;
                    let next_idx = sorted.partition_point(|x| x.start_time_real_ms < end);
                    let next = sorted.get(next_idx).copied();
                    let t_prev = prev_obj.map_or(approach, |p| p.end_time_real_ms);
                    let pos_prev = prev_obj.map_or(INITIAL, |p| p.end_pos);
                    let since = (end - t_prev).max(0.);
                    let to_next = next.map_or(2000., |n| (n.start_time_real_ms - end).max(0.));
                    let total_dt = next.map_or(0., |n| (n.start_time_real_ms - t_prev).max(0.));
                    let prog = if total_dt > 0. { ((end - t_prev) / total_dt).clamp(0., 1.) } else { 0. };
                    let j_dist = next.map_or(0., |n| pos_prev.dist(n.start_pos) / radius);
                    let j_spd = if total_dt > 0. { j_dist / (total_dt.max(1.) / 100.) } else { 0. };
                    (since, to_next, prog, j_dist, j_spd, 0., 0.)
                };
            context[4] = (time_since_prev / 500.).clamp(0., 4.) as f32;
            context[5] = (time_to_next / 500.).clamp(0., 4.) as f32;
            context[6] = jump_progress as f32;
            context[7] = jump_dist_r.clamp(0., 20.) as f32;
            context[8] = jump_speed.clamp(0., 20.) as f32;
            context[9] = points[3].incoming.dot(points[3].outgoing).clamp(-1., 1.) as f32;
            context[10] = ball_range_r.clamp(0., 20.) as f32;
            context[11] = slider_speed.clamp(0., 20.) as f32;
            steps.push(Step {
                slider,
                context,
                start,
                points,
                warmup: start <= approach,
            });
            start = end;
        }
    }
    Timeline { knots, steps }
}

pub type Labels = [[f32; 2]; POINTS];
pub(crate) fn interrupted(s: &AlignedScore, a: f64, b: f64) -> bool {
    crosses_pause(&s.pauses_real_ms, a, b)
        || s.breaks
            .iter()
            .any(|br| a < br.end_real_ms && br.start_real_ms < b)
}

impl Step {
    /// Monotone cursor over the chosen source frames. Missing steps split playback.
    pub fn sample(
        &self,
        s: &AlignedScore,
        frames: &[CursorFrameReal],
        idx: &mut usize,
    ) -> Option<[Vec2; POINTS]> {
        let end = self.points[POINTS - 1].time;
        let mut p = [INITIAL; POINTS];
        if self.warmup {
            // Deterministic history only. The caller masks these points from every loss.
            return Some(p);
        }
        if interrupted(s, self.start, end) {
            return None;
        }
        for (i, r) in self.points.iter().enumerate() {
            while *idx < frames.len() && frames[*idx].time_real_ms < r.time {
                *idx += 1;
            }
            if *idx == frames.len() {
                return None;
            }
            if frames[*idx].time_real_ms == r.time {
                p[i] = frames[*idx].pos;
            } else if *idx > 0
                && frames[*idx].time_real_ms - frames[*idx - 1].time_real_ms <= 64.
                && !interrupted(s, frames[*idx - 1].time_real_ms, frames[*idx].time_real_ms)
            {
                p[i] = interpolate(frames[*idx - 1], frames[*idx], r.time).unwrap();
            } else {
                return None;
            }
        }
        Some(p)
    }

    pub fn encode(&self, p: [Vec2; POINTS], radius: f64) -> Labels {
        std::array::from_fn(|i| {
            let r = p[i].sub(self.points[i].q).scale(1. / radius);
            [r.x as f32, r.y as f32]
        })
    }
    pub fn restore(&self, r: Labels, radius: f64) -> [CursorFrameReal; POINTS] {
        std::array::from_fn(|i| {
            let [x, y] = r[i];
            CursorFrameReal {
                time_real_ms: self.points[i].time,
                pos: self.points[i]
                    .q
                    .add(Vec2::new(x.into(), y.into()).scale(radius)),
            }
        })
    }
}

pub fn velocity(a: CursorFrameReal, b: CursorFrameReal) -> Option<Vec2> {
    let dt = b.time_real_ms - a.time_real_ms;
    (dt > 0.).then(|| b.pos.sub(a.pos).scale(1. / dt))
}

/// Used for both sampling and playback. Never interpolate residuals or extrapolate.
pub fn interpolate(a: CursorFrameReal, b: CursorFrameReal, t: f64) -> Option<Vec2> {
    if t == a.time_real_ms {
        return Some(a.pos);
    }
    if t == b.time_real_ms {
        return Some(b.pos);
    }
    (a.time_real_ms < t && t < b.time_real_ms).then(|| {
        lerp(
            a.pos,
            b.pos,
            (t - a.time_real_ms) / (b.time_real_ms - a.time_real_ms),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alignment::{Geometry, ModConfig, align_beatmap};

    fn geometry(rate: f64, hr: bool) -> Geometry {
        let mut map = rosu_map::Beatmap::from_bytes(
            b"osu file format v14
[Difficulty]
CircleSize:4
SliderMultiplier:1
[TimingPoints]
0,100,4,2,1,100,1,0
[HitObjects]
100,100,900,2,0,L|200:100,2,100
300,200,1000,1,0
300,200,1200,1,0
300,200,1400,1,0
",
        )
        .unwrap();
        let mods = ModConfig {
            canonical_label: String::new(),
            hard_rock: hr,
            hidden: false,
            clock_rate: rate,
            is_custom_rate: false,
        };
        align_beatmap(&mut map, &mods, |_, e| e).unwrap()
    }

    #[test]
    fn overlap_repeat_break_and_rate() {
        let g = geometry(1.5, true);
        let slider = &g.objects[0];
        assert_eq!(slider.start_pos, Vec2::new(100., 284.));
        assert_eq!(slider.start_time_real_ms, 600.);
        assert_eq!(slider.start_pos, slider.end_pos);
        assert!((ball(slider, 1000. / 1.5).x - 200.).abs() < 0.001);
        assert!((ball(slider, 1050. / 1.5).x - 150.).abs() < 0.001);
        let breaks = [BreakSpanReal {
            start_real_ms: 1000. / 1.5,
            end_real_ms: 700.,
        }];
        let clock = timeline(&g.objects, &breaks, g.preempt_real_ms, g.circle_radius, 64.);
        let k = clock
            .knots
            .iter()
            .find(|k| k.events.contains(&Event::Repeat(0, 1)))
            .unwrap();
        assert!(k.events.contains(&Event::Circle(1)) && k.events.contains(&Event::BreakStart));
        let mut last = clock.steps[0].start;
        assert!(clock.steps[0].warmup && last < 600.);
        for step in clock.steps {
            assert_eq!(last, step.start);
            for r in step.points {
                assert!(r.time > last && r.time - last <= 16.000001);
                last = r.time;
            }
        }
    }

    #[test]
    fn stationary_cursor_survives_reversal_and_unbounded_residuals() {
        let g = geometry(0.75, false);
        let clock = timeline(&g.objects, &[], g.preempt_real_ms, g.circle_radius, 64.);
        let mut reversed = g.objects.clone();
        reversed.reverse();
        let inference = timeline(&reversed, &[], g.preempt_real_ms, g.circle_radius, 64.);
        assert_eq!(clock.steps.len(), inference.steps.len());
        let pos = Vec2::new(490., 340.);
        let mut prev = None;
        for (step, other) in clock.steps.iter().zip(inference.steps) {
            assert_eq!(step.points, other.points);
            let labels = step.encode([pos; POINTS], g.circle_radius);
            for f in other.restore(labels, g.circle_radius) {
                assert!(pos.dist(f.pos) < 0.0001);
                if let Some(a) = prev {
                    let middle = interpolate(a, f, (a.time_real_ms + f.time_real_ms) / 2.).unwrap();
                    assert!(middle.dist(pos) < 0.0001);
                }
                prev = Some(f);
            }
        }
    }

    #[test]
    fn pauses_cut_only_the_crossing_interval() {
        assert!(crosses_pause(&[25.5], 20., 25.5));
        assert!(!crosses_pause(&[25.5], 25.5, 30.));
        assert!(crosses_pause(&[25.5], 20., 30.));
    }

    #[test]
    fn key_transitions_are_independent_of_positions() {
        let raw = [1, 0, 5, 0].map(|keys| RawCursorFrame {
            time_map_ms: 101,
            x: keys as f32,
            y: 77.,
            keys,
        });
        let (p, e) = align_frames(&raw, 1.5);
        assert_eq!(p.len(), 1);
        assert_eq!(p[0].pos, Vec2::new(0., 77.));
        assert_eq!(
            e.iter()
                .map(|x| (x.pressed, x.released))
                .collect::<Vec<_>>(),
            [(1, 0), (0, 1), (5, 0), (0, 5)]
        );
        assert_eq!(e[0].time, 101. / 1.5);
        assert_eq!(replay_timestamp(e[0].time, 1.5), 101);
        assert!(velocity(p[0], p[0]).is_none());
        let b = CursorFrameReal {
            time_real_ms: p[0].time_real_ms + 2.,
            pos: Vec2::new(4., 77.),
        };
        assert_eq!(velocity(p[0], b), Some(Vec2::new(2., 0.)));
    }

    #[test]
    fn coincident_circles_have_zero_jump_direction() {
        let g = geometry(1., false);
        let mut objects = g.objects[1..].to_vec();
        for o in &mut objects {
            o.start_pos = INITIAL;
            o.end_pos = INITIAL;
        }
        let clock = timeline(&objects, &[], g.preempt_real_ms, g.circle_radius, 32.);
        for step in clock.steps {
            assert_eq!(
                step.encode([INITIAL; POINTS], g.circle_radius),
                [[0.; 2]; POINTS]
            );
            for r in step.points {
                assert_eq!((r.incoming, r.outgoing), (Vec2::default(), Vec2::default()));
            }
        }
    }
}
