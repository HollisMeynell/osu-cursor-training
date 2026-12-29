//! Offline osu!standard replay and beatmap dataset builder (`prepare`, stages B1-B4).

mod alignment;
mod dataset;
mod decode;
mod features;
mod segments;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Args, Parser, Subcommand};

use crate::alignment::align_score;
use crate::dataset::{DatasetWriter, ScorePipelineStats, source_manifest_meta};
use crate::decode::{ROSU_MAP_VERSION, ROSU_REPLAY_VERSION, ScoreFailure, decode_score_pair, load_manifest};
use crate::segments::{FilterConfig, SegmentStats, extract_segments};

#[derive(Parser)]
#[command(
    name = "prepare",
    version,
    about = "Offline osu!standard replay/beatmap decoder, aligner, and dataset builder (B1-B4)"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Inspect a manifest, verify beatmap/replay decoding (B1) and mod/time alignment (B2) without writing binaries.
    Inspect(InspectArgs),
    /// Run the full B1-B4 pipeline and write samples.bin, weights.bin, sequences.jsonl, rejected_scores.jsonl, and meta.json.
    Build(BuildArgs),
    /// Export raw NoMod inference features for a local Standard beatmap.
    Features {
        #[arg(long)]
        osu_file: PathBuf,
        /// Write JSON here instead of stdout.
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

#[derive(Args)]
struct InspectArgs {
    /// Path to manifest.jsonl exported by `catalog`.
    #[arg(long, default_value = "data/catalog/manifest.jsonl")]
    manifest: PathBuf,
    /// Optional osu!lazer `files/` (or root data) directory fallback when manifest paths are from another machine.
    #[arg(long)]
    files_dir: Option<PathBuf>,
    /// Maximum number of manifest entries to inspect.
    #[arg(long)]
    limit: Option<usize>,
    /// Print individual failure details (up to --max-failures).
    #[arg(long)]
    show_failures: bool,
    /// Maximum failure lines printed when --show-failures is set.
    #[arg(long, default_value_t = 30)]
    max_failures: usize,
    /// Print sample aligned score summaries (up to N).
    #[arg(long, default_value_t = 5)]
    show_samples: usize,
}

#[derive(Args)]
struct BuildArgs {
    /// Path to manifest.jsonl exported by `catalog`.
    #[arg(long, default_value = "data/catalog/manifest.jsonl")]
    manifest: PathBuf,
    /// Output directory for samples.bin, weights.bin, sequences.jsonl, rejected_scores.jsonl, and meta.json.
    #[arg(long, default_value = "data/dataset")]
    out: PathBuf,
    /// Optional osu!lazer `files/` (or root data) directory fallback when manifest paths are from another machine.
    #[arg(long)]
    files_dir: Option<PathBuf>,
    /// Optional maximum number of manifest entries to process.
    #[arg(long)]
    limit: Option<usize>,
    /// Disable slider-exit segments (`SliderEnd -> NextHead`), keeping only circle departures.
    #[arg(long)]
    no_slider_exits: bool,
    /// Minimum beatmap target distance |B - A| in osu! playfield units.
    #[arg(long)]
    min_map_distance: Option<f64>,
    /// Minimum real cursor endpoint distance |B' - A'| in osu! playfield units.
    #[arg(long)]
    min_cursor_distance: Option<f64>,
    /// Maximum allowed replay frame gap covering a segment (real ms).
    #[arg(long)]
    max_frame_gap_ms: Option<f64>,
    /// Minimum real-time segment duration (ms).
    #[arg(long)]
    min_dt_ms: Option<f64>,
    /// Maximum real-time segment duration before breaking continuity (ms).
    #[arg(long)]
    max_dt_ms: Option<f64>,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let res = match cli.command {
        Command::Inspect(args) => run_inspect(args),
        Command::Build(args) => run_build(args),
        Command::Features { osu_file, out } => run_features(osu_file, out),
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}

fn run_features(osu_file: PathBuf, out: Option<PathBuf>) -> Result<(), String> {
    let bytes = std::fs::read(&osu_file).map_err(|e| format!("{}: {e}", osu_file.display()))?;
    let mut beatmap = rosu_map::Beatmap::from_bytes(&bytes).map_err(|e| e.to_string())?;
    if beatmap.mode != rosu_map::section::general::GameMode::Osu || beatmap.hit_objects.is_empty() {
        return Err("expected a non-empty osu!standard beatmap".into());
    }
    let mods = alignment::ModConfig {
        canonical_label: "NM".into(),
        hard_rock: false,
        hidden: false,
        clock_rate: 1.0,
        is_custom_rate: false,
    };
    let map = alignment::align_map(&mut beatmap, &mods)
        .map_err(|(reason, detail)| format!("{reason}: {detail}"))?;
    #[derive(serde::Serialize)]
    struct Output {
        segments: Vec<segments::InferenceSegment>,
    }
    let output = Output { segments: segments::inference_segments(&map, &FilterConfig::default()) };
    let json = serde_json::to_vec(&output).map_err(|e| e.to_string())?;
    match out {
        Some(path) => std::fs::write(path, json),
        None => std::io::Write::write_all(&mut std::io::stdout().lock(), &json),
    }.map_err(|e| e.to_string())
}

fn run_inspect(args: InspectArgs) -> Result<(), String> {
    let loaded = load_manifest(&args.manifest, args.limit)?;
    let mut stats = ScorePipelineStats {
        manifest_lines: loaded.total_non_empty_lines,
        manifest_records_loaded: loaded.records.len(),
        ..ScorePipelineStats::default()
    };

    let mut failures: Vec<ScoreFailure> = Vec::new();
    for fail in loaded.parse_failures {
        record_failure(&mut stats, &fail);
        failures.push(fail);
    }

    let mut shown_samples = 0usize;
    let mut format_detected_counts: BTreeMap<&'static str, usize> = BTreeMap::new();

    for record in loaded.records {
        let decoded = match decode_score_pair(record, args.files_dir.as_deref()) {
            Ok(d) => d,
            Err(fail) => {
                record_failure(&mut stats, &fail);
                failures.push(fail);
                continue;
            }
        };

        stats.decoded_ok += 1;
        let fmt_key = decoded.record.replay_format.clone();
        stats
            .by_replay_format
            .entry(if fmt_key.is_empty() {
                "unknown".to_string()
            } else {
                fmt_key
            })
            .or_default()
            .decoded_ok += 1;
        *format_detected_counts
            .entry(decoded.detected_replay_format.as_str())
            .or_insert(0) += 1;

        let frames_count = decoded.frames.len();
        let dropped_backwards = decoded.dropped_backwards_frames;
        let dropped_nonfinite = decoded.dropped_nonfinite_frames;
        let title = decoded.record.title.clone();
        let difficulty = decoded.record.difficulty.clone();

        match align_score(decoded) {
            Ok(aligned) => {
                stats.aligned_ok += 1;
                *stats
                    .aligned_by_mod_combo
                    .entry(aligned.mods.canonical_label.clone())
                    .or_insert(0) += 1;

                if shown_samples < args.show_samples {
                    shown_samples += 1;
                    let t_first = aligned.frames.first().map_or(0.0, |f| f.time_real_ms);
                    let t_last = aligned.frames.last().map_or(0.0, |f| f.time_real_ms);
                    println!(
                        "[sample {shown_samples}] score={} fmt={} mods={} (rate={:.2}x custom={}, HD={}, HR={} [map_flip={}, replay_preflipped={}]) objects={} frames={} (drop_back={dropped_backwards}, drop_nan={dropped_nonfinite}) span={:.0}..{:.0}ms CS={:.2}(R={:.2}) AR={:.2}(preempt={:.0}ms) | {} [{}]",
                        aligned.score_id,
                        aligned.detected_replay_format,
                        aligned.mods.canonical_label,
                        aligned.mods.clock_rate,
                        aligned.mods.is_custom_rate,
                        aligned.mods.hidden,
                        aligned.mods.hard_rock,
                        aligned.provenance.beatmap_y_flipped,
                        aligned.provenance.replay_y_already_flipped,
                        aligned.objects.len(),
                        frames_count,
                        t_first,
                        t_last,
                        aligned.effective_cs,
                        aligned.circle_radius,
                        aligned.effective_ar,
                        aligned.preempt_real_ms,
                        title,
                        difficulty
                    );
                }
            }
            Err(fail) => {
                record_failure(&mut stats, &fail);
                failures.push(fail);
            }
        }
    }

    println!("\n=== prepare inspect summary (rosu-map {ROSU_MAP_VERSION}, rosu-replay {ROSU_REPLAY_VERSION}) ===");
    println!("Manifest: {} (sha256: {})", args.manifest.display(), loaded.manifest_sha256);
    println!(
        "Lines: {}, Loaded: {}, Decoded OK: {}, Aligned OK: {}, Failures: {}",
        stats.manifest_lines,
        stats.manifest_records_loaded,
        stats.decoded_ok,
        stats.aligned_ok,
        stats.total_score_failures
    );

    println!("\nBy manifest replay_format:");
    for (fmt, breakdown) in &stats.by_replay_format {
        println!(
            "  {fmt}: decoded_ok={}, failed={}",
            breakdown.decoded_ok, breakdown.failed
        );
        for (reason, count) in &breakdown.failure_reasons {
            println!("    - {reason}: {count}");
        }
    }

    if !format_detected_counts.is_empty() {
        println!("\nDetected header formats (decoded OK):");
        for (fmt, count) in &format_detected_counts {
            println!("  {fmt}: {count}");
        }
    }

    if !stats.aligned_by_mod_combo.is_empty() {
        println!("\nAligned OK by canonical mod combo:");
        for (combo, count) in &stats.aligned_by_mod_combo {
            println!("  {combo}: {count}");
        }
    }

    if !stats.score_failure_reasons.is_empty() {
        println!("\nAll score-level failure reasons:");
        for (reason, count) in &stats.score_failure_reasons {
            println!("  {reason}: {count}");
        }
    }

    if args.show_failures && !failures.is_empty() {
        println!(
            "\nFailure details (showing up to {} of {}):",
            args.max_failures,
            failures.len()
        );
        for fail in failures.iter().take(args.max_failures) {
            println!(
                "  [{}][{}][fmt={}] {} -> {}",
                fail.stage, fail.score_id, fail.manifest_replay_format, fail.reason, fail.detail
            );
        }
    }

    Ok(())
}

fn run_build(args: BuildArgs) -> Result<(), String> {
    let mut filter_config = FilterConfig::default();
    if args.no_slider_exits {
        filter_config.include_slider_exits = false;
    }
    if let Some(v) = args.min_map_distance {
        filter_config.min_map_distance_px = v;
    }
    if let Some(v) = args.min_cursor_distance {
        filter_config.min_cursor_distance_px = v;
    }
    if let Some(v) = args.max_frame_gap_ms {
        filter_config.max_frame_gap_ms = v;
    }
    if let Some(v) = args.min_dt_ms {
        filter_config.min_dt_ms = v;
    }
    if let Some(v) = args.max_dt_ms {
        filter_config.max_dt_ms = v;
    }

    let loaded = load_manifest(&args.manifest, args.limit)?;
    let source_meta = source_manifest_meta(
        &args.manifest,
        loaded.manifest_sha256,
        loaded.total_non_empty_lines,
    );

    let mut writer = DatasetWriter::create(&args.out)
        .map_err(|e| format!("failed to initialize dataset writer in '{}': {e}", args.out.display()))?;

    let mut score_stats = ScorePipelineStats {
        manifest_lines: loaded.total_non_empty_lines,
        manifest_records_loaded: loaded.records.len(),
        ..ScorePipelineStats::default()
    };
    let mut segment_stats = SegmentStats::default();

    for fail in loaded.parse_failures {
        record_failure(&mut score_stats, &fail);
        writer
            .write_rejected_score(&fail)
            .map_err(|e| format!("failed writing rejected_scores.jsonl: {e}"))?;
    }

    for record in loaded.records {
        let decoded = match decode_score_pair(record, args.files_dir.as_deref()) {
            Ok(d) => d,
            Err(fail) => {
                record_failure(&mut score_stats, &fail);
                writer
                    .write_rejected_score(&fail)
                    .map_err(|e| format!("failed writing rejected_scores.jsonl: {e}"))?;
                continue;
            }
        };

        score_stats.decoded_ok += 1;
        let fmt_key = if decoded.record.replay_format.is_empty() {
            "unknown".to_string()
        } else {
            decoded.record.replay_format.clone()
        };
        score_stats
            .by_replay_format
            .entry(fmt_key)
            .or_default()
            .decoded_ok += 1;

        let aligned = match align_score(decoded) {
            Ok(a) => a,
            Err(fail) => {
                record_failure(&mut score_stats, &fail);
                writer
                    .write_rejected_score(&fail)
                    .map_err(|e| format!("failed writing rejected_scores.jsonl: {e}"))?;
                continue;
            }
        };

        score_stats.aligned_ok += 1;
        *score_stats
            .aligned_by_mod_combo
            .entry(aligned.mods.canonical_label.clone())
            .or_insert(0) += 1;

        let extracted = extract_segments(&aligned, &filter_config);
        segment_stats.merge_from(&extracted.stats);

        let score_kept: usize = extracted.sequences.iter().map(|s| s.samples.len()).sum();
        if score_kept > 0 {
            score_stats.scores_with_samples += 1;
            for seq in &extracted.sequences {
                writer
                    .write_sequence(&aligned.score_id, &aligned.map_key, seq)
                    .map_err(|e| format!("failed writing dataset sequence: {e}"))?;
            }
        } else {
            score_stats.scores_with_zero_samples += 1;
        }
    }

    let meta = writer
        .finish(source_meta, filter_config, score_stats, segment_stats)
        .map_err(|e| format!("failed finalizing dataset in '{}': {e}", args.out.display()))?;

    println!("=== prepare build complete ({}) ===", args.out.display());
    println!(
        "Scores: loaded={}, decoded={}, aligned={}, with_samples={}, zero_samples={}, failed={}",
        meta.score_stats.manifest_records_loaded,
        meta.score_stats.decoded_ok,
        meta.score_stats.aligned_ok,
        meta.score_stats.scores_with_samples,
        meta.score_stats.scores_with_zero_samples,
        meta.score_stats.total_score_failures
    );
    println!(
        "Dataset: samples={} ({} bytes), weights={} bytes, sequences={} (min={}, median={}, p90={}, max={}, mean={:.1}), unique_scores={}, unique_maps={}",
        meta.sample_count,
        meta.layout.samples_bytes,
        meta.layout.weights_bytes,
        meta.sequence_count,
        meta.sequence_lengths.min,
        meta.sequence_lengths.median,
        meta.sequence_lengths.p90,
        meta.sequence_lengths.max,
        meta.sequence_lengths.mean,
        meta.unique_scores,
        meta.unique_maps
    );
    println!(
        "Segments: candidates={}, kept={} ({:.1}%), dropped={}, grades(high={}, normal={}, low={}), sparse={}, slider(entry={}, exit={})",
        meta.segment_stats.total_candidate_segments,
        meta.segment_stats.kept_segments,
        if meta.segment_stats.total_candidate_segments > 0 {
            100.0 * meta.segment_stats.kept_segments as f64
                / meta.segment_stats.total_candidate_segments as f64
        } else {
            0.0
        },
        meta.segment_stats.dropped_segments,
        meta.segment_stats.aim_grade_high,
        meta.segment_stats.aim_grade_normal,
        meta.segment_stats.aim_grade_low,
        meta.segment_stats.sparse_frame_segments_kept,
        meta.segment_stats.slider_entry_kept,
        meta.segment_stats.slider_exit_kept
    );

    println!("\nRetention by distance (R units):");
    for (bucket, b) in &meta.segment_stats.retention_by_distance {
        println!(
            "  {bucket:<12} {:>7}/{:<7} ({:>5.1}%)",
            b.kept,
            b.candidates,
            b.retention_rate * 100.0
        );
    }
    println!("\nRetention by rhythm (real ms):");
    for (bucket, b) in &meta.segment_stats.retention_by_rhythm_ms {
        println!(
            "  {bucket:<12} {:>7}/{:<7} ({:>5.1}%)",
            b.kept,
            b.candidates,
            b.retention_rate * 100.0
        );
    }
    println!("\nRetention by interior turn angle:");
    for (bucket, b) in &meta.segment_stats.retention_by_turn_angle {
        println!(
            "  {bucket:<22} {:>7}/{:<7} ({:>5.1}%)",
            b.kept,
            b.candidates,
            b.retention_rate * 100.0
        );
    }

    Ok(())
}

fn record_failure(stats: &mut ScorePipelineStats, fail: &ScoreFailure) {
    stats.total_score_failures += 1;
    let key = format!("{}:{}", fail.stage, fail.reason);
    *stats.score_failure_reasons.entry(key.clone()).or_insert(0) += 1;
    let fmt = stats
        .by_replay_format
        .entry(fail.manifest_replay_format.clone())
        .or_default();
    fmt.failed += 1;
    *fmt.failure_reasons.entry(key).or_insert(0) += 1;
}
