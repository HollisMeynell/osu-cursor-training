use crate::{
    alignment::AlignedObjectKind as Kind,
    audit,
    decode::{decode_pair, load_manifest},
    labels,
    trajectory::*,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(clap::Args)]
pub struct Args {
    #[arg(long, default_value = "data/catalog/manifest.jsonl")]
    manifest: PathBuf,
    #[arg(long, default_value = "data/dataset_v2/frozen")]
    frozen: PathBuf,
    #[arg(long)]
    files_dir: Option<PathBuf>,
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value_t = 1)]
    threads: usize,
    #[arg(long, default_value_t = 32)]
    step: u32,
    #[arg(long)]
    benchmark: bool,
    #[arg(long)]
    validation: bool,
    #[arg(long)]
    limit: Option<usize>,
    /// Use the entire frozen partition, excluding holdout.
    #[arg(long, conflicts_with = "limit")]
    full: bool,
}

type ResultV<T> = Result<T, Box<dyn std::error::Error>>;
fn hash(path: &Path) -> ResultV<String> {
    let mut h = Sha256::new();
    std::io::copy(&mut fs::File::open(path)?, &mut h)?;
    Ok(format!("{:x}", h.finalize()))
}

#[derive(Default)]
struct Batch {
    bytes: Vec<u8>,
    sequences: Vec<Value>,
    events: Vec<Value>,
    rejected: Vec<Value>,
    valid: usize,
    speed: usize,
}

fn encode(input: &Input, ms: f64) -> Batch {
    let s = &input.score;
    let mut out = Batch::default();
    let clock = timeline(&s.objects, &s.breaks, s.preempt_real_ms, s.circle_radius, ms);
    let mut blocked = Vec::new();
    for (i, o) in s.objects.iter().enumerate() {
        if o.kind == Kind::Spinner {
            blocked.push((o.start_time_real_ms, o.end_time_real_ms));
            out.rejected.push(json!({"score_id":s.score_id,"reason":"spinner","start":o.start_time_real_ms,"end":o.end_time_real_ms}));
        } else {
            out.events.push(labels::event(input, i));
        }
    }
    let mut idx = 0;
    let mut reason = "start";
    let mut row = 0;
    let mut last_sparse = true;
    for step in clock.steps {
        let a = step.start;
        let b = step.points[3].time;
        let skip = if blocked.iter().any(|&(x, y)| a < y && b > x) {
            Some("spinner")
        } else {
            labels::exclusion(s, a, b)
        };
        let sample = if skip.is_none() {
            step.sample(s, &s.frames, &mut idx)
        } else {
            None
        };
        let Some(p) = sample else {
            reason = skip.unwrap_or("missing");
            if reason != "spinner" {
                out.rejected
                    .push(json!({"score_id":s.score_id,"reason":reason,"start":a,"end":b}));
            }
            continue;
        };
        let warm = !reason.is_empty() || step.warmup;
        if warm {
            out.sequences.push(json!({"score_id":s.score_id,"map_key":s.map_key,"start":a,"first":row,"reason":reason,
                "object_first":s.objects.partition_point(|o|o.start_time_real_ms<a)}));
            reason = "";
        }
        let seq = out.sequences.last_mut().unwrap();
        seq["end"] = json!(b);
        seq["stop"] = json!(row + 1);
        seq["object_stop"] = json!(s.objects.partition_point(|o| o.start_time_real_ms <= b));
        let f = &s.frames;
        let l = f.partition_point(|x| x.time_real_ms <= a) - 1;
        let h = f.partition_point(|x| x.time_real_ms < b);
        let sparse = f[l..=h]
            .windows(2)
            .any(|w| w[1].time_real_ms - w[0].time_real_ms > 32.);
        let speed = !warm && !last_sparse && !sparse;
        last_sparse = warm || sparse;
        out.valid += usize::from(!warm);
        out.speed += usize::from(speed);
        let mut put = |x: f64| out.bytes.extend_from_slice(&(x as f32).to_le_bytes());
        for x in [
            b - a,
            s.circle_radius,
            s.preempt_real_ms,
            if warm {
                0.
            } else if sparse {
                0.5
            } else {
                1.
            },
            if speed { 1. } else { 0. },
        ] {
            put(x)
        }
        for x in step.points {
            for v in [x.q, x.incoming, x.outgoing] {
                put(v.x);
                put(v.y)
            }
        }
        for pair in step.encode(if warm { [INITIAL; 4] } else { p }, s.circle_radius) {
            for x in pair {
                put(x.into())
            }
        }
        for x in step.slider {
            put(x.into());
        }
        for x in step.context {
            put(x.into());
        }
        row += 1;
    }
    out
}

pub fn run(args: Args) -> ResultV<()> {
    if !(1..=64).contains(&args.threads)
        || !matches!(args.step, 32 | 64)
        || (args.validation && args.benchmark)
    {
        return Err("expected 1..64 threads, 32 or 64 ms, training-only benchmark".into());
    }
    let manifest = load_manifest(&args.manifest, None)?;
    let summary: Value = serde_json::from_slice(&fs::read(args.frozen.join("summary.json"))?)?;
    if summary["manifest_sha256"] != manifest.manifest_sha256 || !manifest.parse_failures.is_empty()
    {
        return Err("manifest mismatch".into());
    }
    let read = |name: &str| -> ResultV<Vec<Value>> {
        let data = fs::read(args.frozen.join(name))?;
        if summary["sha256"][name] != format!("{:x}", Sha256::digest(&data)) {
            return Err(format!("hash mismatch: {name}").into());
        }
        Ok(serde_json::from_slice(&data)?)
    };
    let split = if args.validation {
        "validation"
    } else {
        "train"
    };
    let mut owners = HashMap::new();
    let mut scores = HashMap::new();
    for part in ["train", "validation", "holdout"] {
        for r in read(&format!("{part}.json"))? {
            for key in ["group", "map_key", "md5"] {
                let value = r[key].as_str().ok_or("invalid map")?.to_owned();
                if owners
                    .insert((key, value), part)
                    .is_some_and(|old| old != part)
                {
                    return Err("map leakage".into());
                }
            }
            let id = r["score_id"].as_str().ok_or("invalid id")?.to_owned();
            if scores.insert(id, (part, r)).is_some() {
                return Err("duplicate score".into());
            }
        }
    }
    let mut records: HashMap<_, _> = manifest
        .records
        .into_iter()
        .map(|r| (r.score_id.clone(), r))
        .collect();
    let mut jobs = Vec::new();

    let ids = if args.full {
        read(&format!("{split}.json"))?.into_iter().map(|r| r["score_id"].clone()).collect()
    } else {
        read(&format!("{split}_pilot.json"))?
    };
    for id in ids {
        let id = id.as_str().ok_or("invalid pilot")?;
        let (owner, r) = scores.get(id).ok_or("unknown score")?;
        let record = records
            .remove(id)
            .ok_or("missing or duplicate pilot score")?;
        if *owner != split
            || r["md5"] != record.beatmap_md5.to_lowercase()
            || r["map_key"] != record.map_key(&record.beatmap_md5)
        {
            return Err("pilot mismatch".into());
        }
        jobs.push(record);
    }
    jobs.truncate(args.limit.unwrap_or(jobs.len()));
    if jobs.is_empty() {
        return Err("empty pilot".into());
    }
    fs::create_dir(&args.out)?;
    let writer = |name: &str| fs::File::create_new(args.out.join(name)).map(BufWriter::new);
    let mut bin = writer("steps.bin")?;
    let mut seq = writer("sequences.jsonl")?;
    let mut events = writer("events.jsonl")?;
    let mut rejected = writer("rejected.jsonl")?;
    let (mut rows, mut valid, mut speed, mut count, mut arrivals, mut presses) =
        (0usize, 0, 0, 0, 0, 0);
    let mut reports: [audit::Report; 8] = Default::default();
    let mut seconds = [0.; 8];
    let files = args.files_dir.as_deref();
    let step_ms = f64::from(args.step);
    for (index, chunk) in jobs.chunks(args.threads).enumerate() {
        if index % 10 == 0 {
            eprintln!("{split}: {}/{} replays", index * args.threads, jobs.len());
        }
        let results = std::thread::scope(|scope| {
            let handles: Vec<_> = chunk
                .iter()
                .cloned()
                .map(|record| {
                    scope.spawn(move || {
                        let mut version = 0;
                        let input = decode_pair(record, files, Some(&mut version))
                            .map_err(|e| e.reason)
                            .and_then(align_input)?;
                        let batch = encode(&input, step_ms);
                        Ok::<_, String>((batch, input))
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect::<Vec<_>>()
        });
        for (record, result) in chunk.iter().zip(results) {
            let (batch, input) = match result {
                Ok(pair) => pair,
                Err(reason) => {
                    writeln!(
                        rejected,
                        "{}",
                        json!({"score_id":record.score_id,"reason":reason})
                    )?;
                    continue;
                }
            };
            if args.benchmark {
                for (k, report) in reports.iter_mut().enumerate() {
                    let start = Instant::now();
                    audit::compare(
                        &input.score,
                        if k & 1 == 0 { 32. } else { 64. },
                        report,
                        k & 2 != 0,
                        k & 4 != 0,
                    );
                    seconds[k] += start.elapsed().as_secs_f64();
                }
            }
            for mut x in batch.sequences {
                for field in ["first", "stop"] {
                    x[field] = json!(rows + x[field].as_u64().unwrap() as usize)
                }
                x["md5"] = json!(record.beatmap_md5.to_lowercase());
                writeln!(seq, "{x}")?;
            }
            for x in batch.events {
                count += 1;
                arrivals += usize::from(!x["arrival"].is_null());
                presses += usize::from(!x["press"].is_null());
                writeln!(events, "{x}")?;
            }
            for x in batch.rejected {
                writeln!(rejected, "{x}")?
            }
            bin.write_all(&batch.bytes)?;
            rows += batch.bytes.len() / 292;
            valid += batch.valid;
            speed += batch.speed;
        }
    }
    bin.flush()?;
    seq.flush()?;
    events.flush()?;
    rejected.flush()?;
    let mut hashes = json!({});
    for name in [
        "steps.bin",
        "events.jsonl",
        "sequences.jsonl",
        "rejected.jsonl",
    ] {
        hashes[name] = json!(hash(&args.out.join(name))?);
    }
    if args.benchmark {
        let table:Vec<_>=reports.iter().enumerate().map(|(k,r)|json!({"ms":if k&1==0{32}else{64},"interpolation":if k&2==0{"linear"}else{"nearest"},"held_out":k&4!=0,"steps_per_second":r.valid_steps as f64/seconds[k],"report":r})).collect();
        fs::write(
            args.out.join("benchmark.json"),
            serde_json::to_vec_pretty(&table)?,
        )?;
    }
    let meta = json!({"schema":"cursor-v2.3","split":split,"scores":jobs.len(),"manifest":manifest.manifest_sha256,"frozen":summary["sha256"],"sha256":hashes,"step_ms":args.step,"stride":292,"rows":rows,"positions":valid,"velocities":speed,"events":count,"arrivals":arrivals,"presses":presses,"thresholds":{"gap_ms":64,"sparse_ms":32,"window_ms":50,"pullback_r":0.1,"still_r":0.5,"departure_ms":24}});
    let mut meta = meta;
    if args.full {
        meta["full"] = json!(true);
    }
    fs::write(
        args.out.join("meta.json"),
        serde_json::to_vec_pretty(&meta)?,
    )?;
    println!("{meta}");
    Ok(())
}
