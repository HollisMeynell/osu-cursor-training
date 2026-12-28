//! Binary dataset writers (`samples.bin`, `weights.bin`), `sequences.jsonl`,
//! `rejected_scores.jsonl`, and `meta.json` quality report (format v1).

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

use serde::Serialize;

use crate::decode::{
    EXPECTED_MANIFEST_SCHEMA_VERSION, ROSU_MAP_VERSION, ROSU_REPLAY_VERSION, ScoreFailure,
};
use crate::features::{
    FEATURE_VERSION, FeatureFieldSpec, INPUT_DIM, ROW_FLOATS, TARGET_DIM, input_field_specs,
};
use crate::segments::{FilterConfig, SegmentStats, ValidSequence};

pub const DATASET_FORMAT_VERSION: &str = "v1";
pub const BYTES_PER_SAMPLE: usize = ROW_FLOATS * 4; // 60 * 4 = 240 bytes
pub const BYTES_PER_WEIGHT: usize = 4;

#[derive(Debug, Serialize)]
struct SequenceRecord<'a> {
    score_id: &'a str,
    map_key: &'a str,
    start_row: usize,
    length: usize,
    first_object_index: usize,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct FormatBreakdown {
    pub decoded_ok: usize,
    pub failed: usize,
    pub failure_reasons: BTreeMap<String, usize>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct ScorePipelineStats {
    pub manifest_lines: usize,
    pub manifest_records_loaded: usize,
    pub decoded_ok: usize,
    pub aligned_ok: usize,
    pub scores_with_samples: usize,
    pub scores_with_zero_samples: usize,
    pub total_score_failures: usize,
    pub by_replay_format: BTreeMap<String, FormatBreakdown>,
    pub aligned_by_mod_combo: BTreeMap<String, usize>,
    pub score_failure_reasons: BTreeMap<String, usize>,
}

#[derive(Debug, Serialize)]
pub struct SequenceLengthSummary {
    pub count: usize,
    pub min: usize,
    pub median: usize,
    pub p90: usize,
    pub max: usize,
    pub mean: f64,
}

#[derive(Debug, Serialize)]
pub struct SourceManifestMeta {
    pub path: String,
    pub sha256: String,
    pub schema_version: &'static str,
    pub non_empty_lines: usize,
}

#[derive(Debug, Serialize)]
pub struct ParserVersionsMeta {
    pub prepare: &'static str,
    pub rosu_map: &'static str,
    pub rosu_replay: &'static str,
}

#[derive(Debug, Serialize)]
pub struct StorageLayoutMeta {
    pub dtype: &'static str,
    pub endianness: &'static str,
    pub input_dim: usize,
    pub target_dim: usize,
    pub row_floats: usize,
    pub bytes_per_sample: usize,
    pub bytes_per_weight: usize,
    pub samples_file: &'static str,
    pub samples_bytes: u64,
    pub weights_file: &'static str,
    pub weights_bytes: u64,
    pub sequences_file: &'static str,
    pub rejected_scores_file: &'static str,
}

#[derive(Debug, Serialize)]
pub struct TargetSpecMeta {
    pub sample_points_total: usize,
    pub interior_points_saved: usize,
    pub layout: &'static str,
    pub normalization: &'static str,
    pub unit: &'static str,
}

#[derive(Debug, Serialize)]
pub struct DatasetMeta {
    pub dataset_format_version: &'static str,
    pub feature_version: &'static str,
    pub sample_count: usize,
    pub sequence_count: usize,
    pub unique_scores: usize,
    pub unique_maps: usize,
    pub layout: StorageLayoutMeta,
    pub input_fields: Vec<FeatureFieldSpec>,
    pub target_spec: TargetSpecMeta,
    pub filter_config: FilterConfig,
    pub source_manifest: SourceManifestMeta,
    pub parser_versions: ParserVersionsMeta,
    pub score_stats: ScorePipelineStats,
    pub segment_stats: SegmentStats,
    pub sequence_lengths: SequenceLengthSummary,
}

/// Streaming writer for `data/dataset/` artifacts with final byte-size verification.
pub struct DatasetWriter {
    out_dir: PathBuf,
    samples_path: PathBuf,
    weights_path: PathBuf,
    sequences_path: PathBuf,
    rejected_path: PathBuf,
    meta_path: PathBuf,
    samples_writer: BufWriter<File>,
    weights_writer: BufWriter<File>,
    sequences_writer: BufWriter<File>,
    rejected_writer: BufWriter<File>,
    total_rows: usize,
    sequence_lengths: Vec<usize>,
    unique_scores: HashSet<String>,
    unique_maps: HashSet<String>,
}

impl DatasetWriter {
    pub fn create(out_dir: &Path) -> io::Result<Self> {
        fs::create_dir_all(out_dir)?;

        let samples_path = out_dir.join("samples.bin");
        let weights_path = out_dir.join("weights.bin");
        let sequences_path = out_dir.join("sequences.jsonl");
        let rejected_path = out_dir.join("rejected_scores.jsonl");
        let meta_path = out_dir.join("meta.json");

        Ok(Self {
            out_dir: out_dir.to_path_buf(),
            samples_writer: BufWriter::new(File::create(&samples_path)?),
            weights_writer: BufWriter::new(File::create(&weights_path)?),
            sequences_writer: BufWriter::new(File::create(&sequences_path)?),
            rejected_writer: BufWriter::new(File::create(&rejected_path)?),
            samples_path,
            weights_path,
            sequences_path,
            rejected_path,
            meta_path,
            total_rows: 0,
            sequence_lengths: Vec::new(),
            unique_scores: HashSet::new(),
            unique_maps: HashSet::new(),
        })
    }

    pub fn write_sequence(
        &mut self,
        score_id: &str,
        map_key: &str,
        seq: &ValidSequence,
    ) -> io::Result<()> {
        if seq.samples.is_empty() {
            return Ok(());
        }

        let start_row = self.total_rows;
        let length = seq.samples.len();

        for sample in &seq.samples {
            for &val in &sample.features {
                self.samples_writer.write_all(&val.to_le_bytes())?;
            }
            for &val in &sample.targets {
                self.samples_writer.write_all(&val.to_le_bytes())?;
            }
            self.weights_writer
                .write_all(&sample.weight.to_le_bytes())?;
        }

        let rec = SequenceRecord {
            score_id,
            map_key,
            start_row,
            length,
            first_object_index: seq.first_object_index,
        };
        serde_json::to_writer(&mut self.sequences_writer, &rec).map_err(io::Error::other)?;
        self.sequences_writer.write_all(b"\n")?;

        self.total_rows += length;
        self.sequence_lengths.push(length);
        self.unique_scores.insert(score_id.to_string());
        self.unique_maps.insert(map_key.to_string());

        Ok(())
    }

    pub fn write_rejected_score(&mut self, failure: &ScoreFailure) -> io::Result<()> {
        serde_json::to_writer(&mut self.rejected_writer, failure).map_err(io::Error::other)?;
        self.rejected_writer.write_all(b"\n")
    }

    pub fn finish(
        mut self,
        source_manifest: SourceManifestMeta,
        filter_config: FilterConfig,
        score_stats: ScorePipelineStats,
        mut segment_stats: SegmentStats,
    ) -> io::Result<DatasetMeta> {
        self.samples_writer.flush()?;
        self.weights_writer.flush()?;
        self.sequences_writer.flush()?;
        self.rejected_writer.flush()?;

        // Drop buffered writers before checking final file lengths on disk.
        drop(self.samples_writer);
        drop(self.weights_writer);
        drop(self.sequences_writer);
        drop(self.rejected_writer);

        let samples_bytes = fs::metadata(&self.samples_path)?.len();
        let weights_bytes = fs::metadata(&self.weights_path)?.len();
        let expected_samples_bytes = (self.total_rows as u64) * (BYTES_PER_SAMPLE as u64);
        let expected_weights_bytes = (self.total_rows as u64) * (BYTES_PER_WEIGHT as u64);

        if samples_bytes != expected_samples_bytes {
            return Err(io::Error::other(format!(
                "samples.bin byte-size mismatch: actual {samples_bytes} != expected {expected_samples_bytes} (240 * {})",
                self.total_rows
            )));
        }
        if weights_bytes != expected_weights_bytes {
            return Err(io::Error::other(format!(
                "weights.bin byte-size mismatch: actual {weights_bytes} != expected {expected_weights_bytes} (4 * {})",
                self.total_rows
            )));
        }

        segment_stats.finalize_rates();

        let sequence_lengths = summarize_sequence_lengths(&mut self.sequence_lengths);

        let meta = DatasetMeta {
            dataset_format_version: DATASET_FORMAT_VERSION,
            feature_version: FEATURE_VERSION,
            sample_count: self.total_rows,
            sequence_count: sequence_lengths.count,
            unique_scores: self.unique_scores.len(),
            unique_maps: self.unique_maps.len(),
            layout: StorageLayoutMeta {
                dtype: "f32",
                endianness: "little",
                input_dim: INPUT_DIM,
                target_dim: TARGET_DIM,
                row_floats: ROW_FLOATS,
                bytes_per_sample: BYTES_PER_SAMPLE,
                bytes_per_weight: BYTES_PER_WEIGHT,
                samples_file: "samples.bin",
                samples_bytes,
                weights_file: "weights.bin",
                weights_bytes,
                sequences_file: "sequences.jsonl",
                rejected_scores_file: "rejected_scores.jsonl",
            },
            input_fields: input_field_specs(),
            target_spec: TargetSpecMeta {
                sample_points_total: 16,
                interior_points_saved: 14,
                layout: "[x1, y1, x2, y2, ..., x14, y14]",
                normalization: "actual cursor endpoints A'=cursor(t_A), B'=cursor(t_B); x=dot(p-A',d)/dot(d,d), y=dot(p-A',perp(d))/dot(d,d); unclamped",
                unit: "cursor_endpoint_span",
            },
            filter_config,
            source_manifest,
            parser_versions: ParserVersionsMeta {
                prepare: env!("CARGO_PKG_VERSION"),
                rosu_map: ROSU_MAP_VERSION,
                rosu_replay: ROSU_REPLAY_VERSION,
            },
            score_stats,
            segment_stats,
            sequence_lengths,
        };

        let meta_json = serde_json::to_string_pretty(&meta).map_err(io::Error::other)?;
        fs::write(&self.meta_path, format!("{meta_json}\n"))?;

        let _ = (&self.out_dir, &self.sequences_path, &self.rejected_path);

        Ok(meta)
    }
}

pub fn source_manifest_meta(
    path: &Path,
    sha256: String,
    non_empty_lines: usize,
) -> SourceManifestMeta {
    SourceManifestMeta {
        path: path.display().to_string(),
        sha256,
        schema_version: EXPECTED_MANIFEST_SCHEMA_VERSION,
        non_empty_lines,
    }
}

fn summarize_sequence_lengths(lengths: &mut [usize]) -> SequenceLengthSummary {
    if lengths.is_empty() {
        return SequenceLengthSummary {
            count: 0,
            min: 0,
            median: 0,
            p90: 0,
            max: 0,
            mean: 0.0,
        };
    }

    lengths.sort_unstable();
    let count = lengths.len();
    let sum: usize = lengths.iter().sum();
    let min = lengths[0];
    let max = lengths[count - 1];
    let median = lengths[count / 2];
    let p90_idx = ((count as f64) * 0.90).ceil() as usize;
    let p90 = lengths[p90_idx.saturating_sub(1).min(count - 1)];
    let mean = sum as f64 / count as f64;

    SequenceLengthSummary {
        count,
        min,
        median,
        p90,
        max,
        mean,
    }
}
