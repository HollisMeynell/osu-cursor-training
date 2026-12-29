//! Anonymous input coverage and held-out reconstruction diagnostics.
use crate::{
    alignment::{AlignedScore, CursorFrameReal},
    decode::{decode_pair, load_manifest},
    trajectory::*,
};
use serde::Serialize;
use std::{collections::BTreeMap, path::PathBuf};

#[derive(clap::Args)]
pub struct Args {
    #[arg(long, default_value = "data/catalog/manifest.jsonl")]
    manifest: PathBuf,
    #[arg(long)]
    files_dir: Option<PathBuf>,
    #[arg(long)]
    limit: Option<usize>,
    /// Number of aligned replays to reconstruct, in manifest order.
    #[arg(long, default_value_t = 128)]
    reconstruct: usize,
    /// Local per-score scene index for the V2 split builder.
    #[arg(long)]
    inventory: Option<PathBuf>,
}

#[derive(Default, Serialize)]
struct Coverage {
    total: u64,
    decoded: u64,
    decode_rate: f64,
    aligned: u64,
    failures: BTreeMap<String, u64>,
    positions: u64,
    presses: u64,
    releases: u64,
    same_time_edges: u64,
    pauses: u64,
    gaps_le_8_16_32_64_over_ms: [u64; 5],
    density_lt_30_60_120_ge_hz: [u64; 4],
}

#[derive(Default, Serialize)]
struct Errors {
    frames: u64,
    mean_px: f64,
    max_px: f64,
}
impl Errors {
    fn add(&mut self, x: f64) {
        self.frames += 1;
        self.mean_px += (x - self.mean_px) / self.frames as f64;
        self.max_px = self.max_px.max(x);
    }
}

#[derive(Default, Serialize)]
pub struct Report {
    peaks_retained: u64,
    scores: u64,
    knots: u64,
    steps: u64,
    pub valid_steps: u64,
    label_bytes: u64,
    roundtrip: Errors,
    held_out: Errors,
    peak_projection_loss: Errors,
    short_repeats: Errors,
    stops: Errors,
    overshoot_peaks: Errors,
}

pub fn run(args: Args) -> Result<(), String> {
    let manifest = load_manifest(&args.manifest, args.limit)?;
    let mut inventory = args
        .inventory
        .map(|path| std::fs::File::create_new(path).map(std::io::BufWriter::new))
        .transpose()
        .map_err(|e| e.to_string())?;
    let mut groups: BTreeMap<String, Coverage> = BTreeMap::new();
    let mut reports = [Report::default(), Report::default()];
    for record in manifest.records {
        let mut mods = record
            .mods
            .iter()
            .map(|m| m.acronym.clone())
            .collect::<Vec<_>>();
        mods.sort();
        let label = if mods.is_empty() {
            "NM".into()
        } else {
            mods.join("+")
        };
        let mut version = 0;
        let format = record.replay_format.clone();
        let md5 = record.beatmap_md5.clone();
        let result = decode_pair(record, args.files_dir.as_deref(), Some(&mut version));
        let group = groups
            .entry(format!("{format}/{version}/{label}"))
            .or_default();
        group.total += 1;
        let decoded = match result {
            Ok(d) => d,
            Err(e) => {
                *group.failures.entry(e.reason).or_default() += 1;
                continue;
            }
        };
        group.decoded += 1;
        let input = match align_input(decoded) {
            Ok(input) => input,
            Err(reason) => {
                *group.failures.entry(reason).or_default() += 1;
                continue;
            }
        };
        let score = &input.score;
        let edges = &input.edges;
        debug_assert!(input.raw.len() >= score.frames.len());
        if let Some(writer) = inventory.as_mut() {
            crate::inventory::write(writer, score, &md5, &manifest.manifest_sha256)?;
        }
        group.aligned += 1;
        group.positions += score.frames.len() as u64;
        group.pauses += score.pauses_real_ms.len() as u64;
        for edge in edges {
            group.presses += u64::from(edge.pressed.count_ones());
            group.releases += u64::from(edge.released.count_ones());
        }
        group.same_time_edges += edges.windows(2).filter(|p| p[0].time == p[1].time).count() as u64;
        let mut duration = 0.;
        for w in score.frames.windows(2) {
            let gap = w[1].time_real_ms - w[0].time_real_ms;
            duration += gap;
            group.gaps_le_8_16_32_64_over_ms[[8., 16., 32., 64.].partition_point(|&x| x < gap)] +=
                1;
        }
        if duration > 0. {
            let hz = 1000. * (score.frames.len() - 1) as f64 / duration;
            group.density_lt_30_60_120_ge_hz[[30., 60., 120.].partition_point(|&x| x <= hz)] += 1;
        }
        if reports[0].scores < args.reconstruct as u64 {
            for (report, ms) in reports.iter_mut().zip([32., 64.]) {
                compare(score, ms, report, false, true);
            }
        }
    }
    if let Some(mut writer) = inventory {
        std::io::Write::flush(&mut writer).map_err(|e| e.to_string())?;
    }
    for c in groups.values_mut() {
        c.decode_rate = c.decoded as f64 / c.total as f64;
    }
    println!(
        "{}",
        serde_json::json!({"manifest_sha256":manifest.manifest_sha256,"manifest_errors":manifest.parse_failures.len(),"coverage":groups,"ms32":reports[0],"ms64":reports[1]})
    );
    Ok(())
}

pub fn compare(s: &AlignedScore, ms: f64, out: &mut Report, nearest: bool, hold: bool) {
    // Same probes for both clocks. Full support isolates layout loss.
    let support: Vec<_> = s
        .frames
        .iter()
        .enumerate()
        .filter_map(|(i, f)| (!hold || i % 5 != 2).then_some(*f))
        .collect();
    let frames = &support;
    let clock = timeline(&s.objects, &s.breaks, s.preempt_real_ms, s.circle_radius, ms);
    out.scores += 1;
    out.knots += clock.knots.len() as u64;
    out.steps += clock.steps.len() as u64;

    let mut restored: Vec<CursorFrameReal> = Vec::new();
    let mut spans = Vec::new();
    let mut begin = 0;
    let mut idx = 0;
    for step in clock.steps {
        let Some(p) = step.sample(s, frames, &mut idx) else {
            if restored.len() > begin {
                spans.push(begin..restored.len());
                begin = restored.len();
            }
            continue;
        };
        if step.warmup {
            continue;
        }
        let labels = step.encode(p, s.circle_radius);
        out.label_bytes += std::mem::size_of_val(&labels) as u64;
        out.valid_steps += 1;
        for (sample, actual) in step.restore(labels, s.circle_radius).into_iter().zip(p) {
            out.roundtrip.add(sample.pos.dist(actual));
            restored.push(sample);
        }
    }
    spans.push(begin..restored.len());
    let frames = &s.frames;
    let mut j = 1;
    for span in spans {
        for pair in restored[span].windows(2) {
            let (a, b) = (pair[0], pair[1]);
            while j + 1 < frames.len() && frames[j].time_real_ms <= b.time_real_ms {
                let i = j;
                j += 1;
                let f = frames[i];
                let t = f.time_real_ms;
                if i % 5 != 2 || t < a.time_real_ms {
                    continue;
                }
                let prediction = if nearest {
                    if t - a.time_real_ms <= b.time_real_ms - t {
                        a.pos
                    } else {
                        b.pos
                    }
                } else {
                    interpolate(a, b, t).unwrap()
                };
                let err = prediction.dist(f.pos);
                out.held_out.add(err);
                let k = s.objects.partition_point(|o| o.start_time_real_ms <= t);
                if k > 0 {
                    let o = &s.objects[k - 1];
                    if o.slider.as_ref().is_some_and(|(n, _)| *n > 1)
                        && t <= o.end_time_real_ms
                        && o.end_time_real_ms - o.start_time_real_ms <= 180.
                    {
                        out.short_repeats.add(err);
                    }
                }
                let vin = velocity(frames[i - 1], f).unwrap();
                let vout = velocity(f, frames[i + 1]).unwrap();
                if vin.len() >= 1. && vout.len() <= 0.2 {
                    out.stops.add(err);
                }
                for k in [k.checked_sub(1), Some(k)].into_iter().flatten() {
                    if k == 0 || k >= s.objects.len() {
                        continue;
                    }
                    let o = &s.objects[k];
                    let d = o.start_pos.sub(s.objects[k - 1].end_pos);
                    if (t - o.start_time_real_ms).abs() <= 50.
                        && d.len() >= 180.
                        && f.pos.sub(o.start_pos).dot(d) > 0.
                        && vin.dot(d) > 0.
                        && vout.dot(d) < 0.
                    {
                        out.overshoot_peaks.add(err);
                        if prediction.sub(o.start_pos).dot(d) >= 0.8 * f.pos.sub(o.start_pos).dot(d)
                        {
                            out.peaks_retained += 1;
                        }
                        out.peak_projection_loss
                            .add((f.pos.sub(prediction).dot(d) / d.len()).max(0.));
                        break;
                    }
                }
            }
        }
    }
}
