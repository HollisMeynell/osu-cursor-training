use crate::alignment::{AlignedObjectKind as Kind, AlignedScore, CursorFrameReal as Frame, Vec2};
use crate::trajectory::{Input, ball, interpolate, interrupted, velocity};
use serde_json::{Value, json};

pub fn exclusion(s: &AlignedScore, a: f64, b: f64) -> Option<&'static str> {
    if interrupted(s, a, b) {
        return Some("pause_or_break");
    }
    let f = &s.frames;
    let l = f.partition_point(|p| p.time_real_ms <= a);
    let h = f.partition_point(|p| p.time_real_ms < b);
    if l == 0 || h >= f.len() {
        return Some("outside");
    }
    for pair in f[l - 1..=h].windows(2) {
        let (x, y) = (pair[0], pair[1]);
        let dt = y.time_real_ms - x.time_real_ms;
        if dt > 64. || interrupted(s, x.time_real_ms, y.time_real_ms) {
            return Some("gap");
        }
        if dt <= 2. && x.pos.dist(y.pos) > 256. {
            return Some("teleport");
        }
    }
    None
}

fn window(s: &AlignedScore, a: f64, b: f64) -> Option<Vec<Frame>> {
    if b <= a || exclusion(s, a, b).is_some() {
        return None;
    }
    let f = &s.frames;
    let l = f.partition_point(|p| p.time_real_ms <= a);
    let h = f.partition_point(|p| p.time_real_ms < b);
    let mut v = vec![Frame {
        time_real_ms: a,
        pos: interpolate(f[l - 1], f[l], a)?,
    }];
    v.extend_from_slice(&f[l..h]);
    v.push(Frame {
        time_real_ms: b,
        pos: interpolate(f[h - 1], f[h], b)?,
    });
    Some(v)
}

fn extent(points: impl Iterator<Item = Vec2>) -> f64 {
    let mut lo = Vec2::new(f64::INFINITY, f64::INFINITY);
    let mut hi = lo.scale(-1.);
    for p in points {
        lo = Vec2::new(lo.x.min(p.x), lo.y.min(p.y));
        hi = Vec2::new(hi.x.max(p.x), hi.y.max(p.y));
    }
    lo.dist(hi)
}

fn slider(input: &Input, i: usize) -> Option<Value> {
    let s = &input.score;
    let o = &s.objects[i];
    let (n, curve) = o.slider.as_ref()?;
    let (a, b, r) = (o.start_time_real_ms, o.end_time_real_ms, s.circle_radius);
    let f = window(s, a, b)?;
    let length: f64 = f.windows(2).map(|w| w[0].pos.dist(w[1].pos)).sum();
    let travel = curve.dist() * f64::from(*n);
    let last = f
        .iter()
        .rev()
        .find(|p| p.pos.dist(o.end_pos) <= r)
        .map(|p| p.time_real_ms - b);
    let next = s
        .objects
        .get(i + 1)
        .filter(|x| x.kind != Kind::Spinner && x.start_time_real_ms > b);
    let depart = next.and_then(|next| {
        let mut start = b;
        for w in f.windows(2).rev() {
            if w[0].pos.dist(next.start_pos) <= w[1].pos.dist(next.start_pos) {
                break;
            }
            start = w[0].time_real_ms;
        }
        (b - start >= 24.).then_some(start - b)
    });
    let repeats: Vec<_> = (1..*n)
        .filter_map(|j| {
            let t = a + (b - a) * f64::from(j) / f64::from(*n);
            let k = f.partition_point(|p| p.time_real_ms < t);
            Some(interpolate(f[k - 1], f[k], t)?.dist(ball(o, t)) / r)
        })
        .collect();
    let edges = &input.edges;
    let mut held = 0.;
    let mut time = a;
    let first = input
        .raw
        .partition_point(|f| f.time_map_ms as f64 / s.mods.clock_rate <= a);
    let mut keys = input.raw[first - 1].keys;
    for e in &edges[edges.partition_point(|e| e.time <= a)..edges.partition_point(|e| e.time <= b)]
    {
        if keys & 15 != 0 {
            held += e.time.max(a) - time
        }
        keys = (keys | e.pressed) & !e.released;
        time = e.time.max(a);
    }
    if keys & 15 != 0 {
        held += b - time
    }
    let cover = extent(
        curve
            .path()
            .iter()
            .map(|p| Vec2::new(p.x.into(), p.y.into())),
    ) / r;
    let range = extent(f.iter().map(|p| p.pos)) / r;
    Some(
        json!({"spans":n,"duration":b-a,"ball_range":cover,"cursor_range":range,
        "travel":length/r,"ratio":(travel>0.).then(||length/travel),
        "compact":*n>1 && b-a<=180. && cover<=2.,"still":range<=0.5,
        "tail_error":f.last()?.pos.dist(o.end_pos)/r,"last_close":last,"depart":depart,
        "early":next.map(|_|last.is_some() && depart.is_some() && f.last().unwrap().pos.dist(o.end_pos)>r),
        "repeat_error":repeats,"held":edges.iter().any(|e|e.pressed&15!=0).then_some(held/(b-a))}),
    )
}

pub fn event(input: &Input, i: usize) -> Value {
    let s = &input.score;
    let o = &s.objects[i];
    let (t, c, r) = (o.start_time_real_ms, o.start_pos, s.circle_radius);
    let prev = i.checked_sub(1).map(|k| &s.objects[k]);
    let next = s.objects.get(i + 1);
    let a = prev.map_or(t - 50., |p| (t - 50.).max((t + p.start_time_real_ms) / 2.));
    let b = next.map_or(t + 50., |p| (t + 50.).min((t + p.start_time_real_ms) / 2.));
    let mut v = json!({"score_id":s.score_id,"object":o.object_index,"time":t,"kind":format!("{:?}",o.kind),
        "slider":slider(input,i),"arrival":null,"press":null,"motion":null,"valid":false});
    if prev.is_some_and(|p| p.kind == Kind::Spinner && p.end_time_real_ms > a)
        || next.is_some_and(|n| n.kind == Kind::Spinner && n.start_time_real_ms < b)
    {
        return v;
    }
    let Some(f) = window(s, a, b) else { return v };
    if a >= t || b <= t {
        return v;
    }
    let k = f.partition_point(|p| p.time_real_ms < t);
    let at = interpolate(f[k - 1], f[k], t).unwrap().sub(c).scale(1. / r);
    let d = |p: &Frame| p.pos.dist(c) / r;
    let j = (0..f.len())
        .min_by(|&x, &y| d(&f[x]).total_cmp(&d(&f[y])))
        .unwrap();
    let near = f[j];
    let boundary = j == 0 || j + 1 == f.len();
    let flat = f.iter().any(|p| {
        (p.time_real_ms - near.time_real_ms).abs() >= 16. && p.pos.dist(near.pos) < 0.05 * r
    });
    let crossings = f
        .windows(2)
        .filter(|p| d(&p[0]) > 1. && d(&p[1]) <= 1.)
        .count()
        + usize::from(d(&f[0]) <= 1.);
    let multi = crossings > 1
        || f.windows(3)
            .filter(|w| d(&w[1]) < d(&w[0]) && d(&w[1]) <= d(&w[2]) && d(&w[1]) <= d(&near) + 0.05)
            .count()
            > 1;
    let repeated = prev
        .into_iter()
        .chain(next)
        .any(|p| p.start_pos.dist(c) < 0.1 * r);
    let valid = !boundary && !flat && !multi && !repeated && d(&near) <= 1.;
    let edges = &input.edges;
    let presses: Vec<_> = edges
        [edges.partition_point(|e| e.time < a)..edges.partition_point(|e| e.time < b)]
        .iter()
        .filter(|e| e.pressed & 15 != 0)
        .collect();
    let slow = f
        .windows(2)
        .min_by(|x, y| {
            velocity(x[0], x[1])
                .unwrap()
                .len()
                .total_cmp(&velocity(y[0], y[1]).unwrap().len())
        })
        .unwrap();
    let offset = near.pos.sub(c).scale(1. / r);
    v.as_object_mut().unwrap().extend(json!({"valid":valid,"at":[at.x,at.y],"near":[offset.x,offset.y],
        "boundary":boundary,"flat":flat,"multi":multi,"repeated":repeated,"inside":d(&near)<=1.,
        "arrival":valid.then_some(near.time_real_ms-t),"slow":slow[1].time_real_ms-t,
        "enter":(!multi && d(&f[0])>1.).then(||f.iter().find(|p|d(p)<=1.).map(|p|p.time_real_ms-t)),
        "exit":(!multi && d(f.last().unwrap())>1.).then(||f.iter().rev().find(|p|d(p)<=1.).map(|p|p.time_real_ms-t)),
        "press":(presses.len()==1 && presses[0].pressed&3!=3 && presses[0].pressed&12!=12).then(||presses[0].time-t)
    }).as_object().unwrap().clone());
    if let Some(p) = prev.filter(|p| {
        p.kind != Kind::Spinner && p.end_time_real_ms < t && p.end_pos.dist(c) >= 0.1 * r
    }) {
        let delta = c.sub(p.end_pos);
        let e = delta.scale(1. / delta.len());
        let proj = |p: Vec2| [p.dot(e), p.dot(e.perp())];
        let axis = |p: &Frame| p.pos.sub(c).dot(e) / r;
        let peak = f
            .iter()
            .enumerate()
            .max_by(|x, y| axis(x.1).total_cmp(&axis(y.1)))
            .unwrap();
        let low = f[peak.0..]
            .iter()
            .min_by(|x, y| axis(x).total_cmp(&axis(y)))
            .unwrap();
        let back = axis(peak.1) - axis(low);
        let side = offset.dot(e.perp()).abs() > 1.;
        let class = if side {
            "lateral"
        } else if axis(peak.1) <= 0. {
            "short"
        } else if back >= 0.1 && peak.0 > 0 && axis(&f[0]) < axis(peak.1) {
            "pullback"
        } else if next.is_some_and(|n| n.start_pos.sub(c).dot(e) > 0.) {
            "forward"
        } else {
            "other"
        };
        v["motion"] = json!({"at":proj(at),"near":proj(offset),"peak":axis(peak.1),"back":back,"duration":low.time_real_ms-peak.1.time_real_ms,"class":class,"incoming_px":delta.len(),"incoming_ms":t-p.end_time_real_ms,"cs":s.effective_cs,"turn_cos":next.and_then(|n|{let u=n.start_pos.sub(c);(u.len()>0.).then(||u.dot(e)/u.len())})});
    }
    v
}
