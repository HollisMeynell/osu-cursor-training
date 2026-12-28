//! Manifest loading, beatmap/replay decoding, MD5/format verification, and replay frame normalization.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use md5::{Digest as _, Md5};
use rosu_map::Beatmap;
use rosu_map::section::general::GameMode as MapGameMode;
use rosu_replay::{GameMode as ReplayGameMode, Replay, ReplayError, ReplayEvent};
use serde::{Deserialize, Serialize};
use sha2::Sha256;

pub const EXPECTED_MANIFEST_SCHEMA_VERSION: &str = "v1";
pub const ROSU_MAP_VERSION: &str = "0.2.2";
pub const ROSU_REPLAY_VERSION: &str = "0.3.0";

/// Single mod entry from `manifest.jsonl`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ManifestMod {
    pub acronym: String,
    #[serde(default)]
    pub settings: Option<BTreeMap<String, serde_json::Value>>,
}

/// One line of `manifest.jsonl` produced by `catalog` (`ManifestWriter.cs`, v1).
#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
pub struct ManifestRecord {
    pub schema_version: String,
    pub lazer_version: String,
    pub score_id: String,
    pub player: String,
    pub played_at: String,
    pub ruleset: String,
    pub accuracy: f64,
    pub miss: i32,
    pub combo: i32,
    #[serde(default)]
    pub mods: Vec<ManifestMod>,
    pub beatmap_id: Option<i32>,
    pub beatmapset_id: Option<i32>,
    pub beatmap_md5: String,
    pub title: String,
    pub difficulty: String,
    pub stars: Option<f64>,
    pub stars_source: Option<String>,
    pub cs: Option<f64>,
    pub ar: Option<f64>,
    pub od: Option<f64>,
    pub hp: Option<f64>,
    pub bpm: Option<f64>,
    pub length_ms: Option<f64>,
    pub beatmap_path: String,
    pub beatmap_hash: String,
    pub replay_path: String,
    pub replay_hash: String,
    pub replay_format: String,
}

impl ManifestRecord {
    /// Stable beatmap grouping key for train/validation splits.
    /// Prefers valid positive online `beatmap_id`, falling back to lowercase content MD5.
    pub fn map_key(&self, verified_md5: &str) -> String {
        if let Some(id) = self.beatmap_id.filter(|&id| id > 0) {
            format!("beatmap_id:{id}")
        } else {
            let md5 = if !verified_md5.is_empty() {
                verified_md5
            } else {
                self.beatmap_md5.as_str()
            };
            format!("md5:{}", md5.to_ascii_lowercase())
        }
    }
}

/// Result of reading `manifest.jsonl`.
pub struct ManifestLoadResult {
    pub records: Vec<ManifestRecord>,
    pub total_non_empty_lines: usize,
    pub manifest_sha256: String,
    pub parse_failures: Vec<ScoreFailure>,
}

/// Replay container format verified from binary header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplayFormatKind {
    LazerOsr,
    LegacyOsr,
}

impl ReplayFormatKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LazerOsr => "lazer_osr",
            Self::LegacyOsr => "legacy_osr",
        }
    }
}

/// Normalized replay cursor frame in beatmap milliseconds (pre-clock-rate scaling).
#[derive(Debug, Clone, Copy)]
pub struct RawCursorFrame {
    pub time_map_ms: i64,
    pub x: f32,
    pub y: f32,
    #[allow(dead_code)]
    pub keys: u32,
}

/// Score-level rejection record emitted to `rejected_scores.jsonl` and aggregated in `meta.json`.
#[derive(Debug, Clone, Serialize)]
pub struct ScoreFailure {
    pub score_id: String,
    pub manifest_replay_format: String,
    pub stage: &'static str,
    pub reason: String,
    pub detail: String,
}

/// Successfully decoded and verified `(beatmap, replay)` pair ready for mod & time alignment.
pub struct DecodedScorePair {
    pub record: ManifestRecord,
    pub beatmap: Beatmap,
    pub beatmap_md5_actual: String,
    pub replay: Replay,
    pub detected_replay_format: ReplayFormatKind,
    pub frames: Vec<RawCursorFrame>,
    pub dropped_backwards_frames: usize,
    pub dropped_nonfinite_frames: usize,
    pub pauses_map_ms: Vec<i64>,
}

/// Load `manifest.jsonl`, computing its SHA-256 and recording line-level JSON/schema errors.
pub fn load_manifest(path: &Path, limit: Option<usize>) -> Result<ManifestLoadResult, String> {
    let raw_bytes =
        fs::read(path).map_err(|e| format!("failed to read manifest '{}': {e}", path.display()))?;
    let manifest_sha256 = hex_lower(&Sha256::digest(&raw_bytes));

    let file = File::open(path)
        .map_err(|e| format!("failed to open manifest '{}': {e}", path.display()))?;
    let reader = BufReader::new(file);

    let mut records = Vec::new();
    let mut parse_failures = Vec::new();
    let mut total_non_empty_lines = 0usize;

    for (line_idx, line_res) in reader.lines().enumerate() {
        let line_no = line_idx + 1;
        let line = line_res
            .map_err(|e| format!("failed reading line {line_no} of '{}': {e}", path.display()))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        total_non_empty_lines += 1;

        match serde_json::from_str::<ManifestRecord>(trimmed) {
            Ok(rec) => {
                if rec.schema_version != EXPECTED_MANIFEST_SCHEMA_VERSION {
                    parse_failures.push(ScoreFailure {
                        score_id: rec.score_id,
                        manifest_replay_format: rec.replay_format,
                        stage: "manifest",
                        reason: "unsupported_manifest_schema".to_string(),
                        detail: format!(
                            "line {line_no}: expected schema_version '{}', got '{}'",
                            EXPECTED_MANIFEST_SCHEMA_VERSION, rec.schema_version
                        ),
                    });
                    continue;
                }
                records.push(rec);
                if let Some(max_count) = limit
                    && records.len() >= max_count
                {
                    break;
                }
            }
            Err(err) => {
                parse_failures.push(ScoreFailure {
                    score_id: format!("line:{line_no}"),
                    manifest_replay_format: "unknown".to_string(),
                    stage: "manifest",
                    reason: "manifest_json_error".to_string(),
                    detail: format!("line {line_no}: {err}"),
                });
            }
        }
    }

    Ok(ManifestLoadResult {
        records,
        total_non_empty_lines,
        manifest_sha256,
        parse_failures,
    })
}

/// Decode and cross-check one manifest entry's `.osu` beatmap and `.osr` replay.
pub fn decode_score_pair(
    record: ManifestRecord,
    files_dir: Option<&Path>,
) -> Result<DecodedScorePair, ScoreFailure> {
    decode_pair(record, files_dir, None)
}

/// V2 captures the header even on parser failure and checks the frame stream strictly.
pub fn decode_pair(
    record: ManifestRecord,
    files_dir: Option<&Path>,
    version: Option<&mut u32>,
) -> Result<DecodedScorePair, ScoreFailure> {
    let manifest_fmt = if record.replay_format.is_empty() {
        "unknown".to_string()
    } else {
        record.replay_format.clone()
    };

    let make_err = |reason: &str, detail: String| ScoreFailure {
        score_id: record.score_id.clone(),
        manifest_replay_format: manifest_fmt.clone(),
        stage: "decode",
        reason: reason.to_string(),
        detail,
    };

    if !record.ruleset.eq_ignore_ascii_case("osu")
        && !record.ruleset.eq_ignore_ascii_case("standard")
    {
        return Err(make_err(
            "non_standard_ruleset",
            format!("manifest ruleset is '{}'", record.ruleset),
        ));
    }

    // 1. Resolve and read beatmap bytes.
    let beatmap_path = resolve_content_path(&record.beatmap_path, &record.beatmap_hash, files_dir)
        .ok_or_else(|| {
            make_err(
                "beatmap_file_not_found",
                format!(
                    "path '{}' (hash '{}') not found",
                    record.beatmap_path, record.beatmap_hash
                ),
            )
        })?;
    let beatmap_bytes = fs::read(&beatmap_path).map_err(|e| {
        make_err(
            "beatmap_read_error",
            format!("failed reading '{}': {e}", beatmap_path.display()),
        )
    })?;

    let beatmap_md5_actual = hex_lower(&Md5::digest(&beatmap_bytes));
    if !record.beatmap_md5.is_empty()
        && !record.beatmap_md5.eq_ignore_ascii_case(&beatmap_md5_actual)
    {
        return Err(make_err(
            "beatmap_md5_mismatch_manifest",
            format!(
                "manifest beatmap_md5 '{}' != actual .osu MD5 '{}'",
                record.beatmap_md5, beatmap_md5_actual
            ),
        ));
    }

    let beatmap = Beatmap::from_bytes(&beatmap_bytes).map_err(|e| {
        make_err(
            "beatmap_parse_error",
            format!("rosu-map failed on '{}': {e}", beatmap_path.display()),
        )
    })?;

    if beatmap.mode != MapGameMode::Osu {
        return Err(make_err(
            "beatmap_non_standard_mode",
            format!("beatmap mode is {:?}, expected Osu", beatmap.mode),
        ));
    }
    if beatmap.hit_objects.is_empty() {
        return Err(make_err(
            "beatmap_empty_hit_objects",
            "beatmap has zero hit objects".to_string(),
        ));
    }

    // 2. Resolve and read replay bytes.
    let replay_path = resolve_content_path(&record.replay_path, &record.replay_hash, files_dir)
        .ok_or_else(|| {
            make_err(
                "replay_file_not_found",
                format!(
                    "path '{}' (hash '{}') not found",
                    record.replay_path, record.replay_hash
                ),
            )
        })?;
    let replay_bytes = fs::read(&replay_path).map_err(|e| {
        make_err(
            "replay_read_error",
            format!("failed reading '{}': {e}", replay_path.display()),
        )
    })?;

    if replay_bytes.len() < 5 {
        return Err(make_err(
            "replay_too_short",
            format!(
                "replay '{}' is only {} bytes (< 5 byte header)",
                replay_path.display(),
                replay_bytes.len()
            ),
        ));
    }

    // Check raw .osr header mode byte before decoding so non-osr internal blobs are explicitly flagged.
    let raw_mode = replay_bytes[0];
    let raw_version = u32::from_le_bytes([
        replay_bytes[1],
        replay_bytes[2],
        replay_bytes[3],
        replay_bytes[4],
    ]);
    let strict = version.is_some();
    if let Some(v) = version {
        *v = raw_version;
    }
    if raw_mode > 3 {
        return Err(make_err(
            "unsupported_replay_format",
            format!(
                "invalid .osr mode byte 0x{raw_mode:02x} (manifest replay_format='{manifest_fmt}'); not a standard/lazer .osr container"
            ),
        ));
    }
    if raw_mode != 0 {
        return Err(make_err(
            "replay_non_standard_mode",
            format!("raw .osr header mode byte is {raw_mode}, expected 0 (osu!standard)"),
        ));
    }
    if raw_version < 20_070_000 {
        return Err(make_err(
            "unsupported_replay_format",
            format!(
                "implausible .osr game_version {raw_version} (manifest replay_format='{manifest_fmt}')"
            ),
        ));
    }

    if strict {
        check_frame_stream(&replay_bytes)
            .map_err(|e| make_err("invalid_frame_stream", e.to_string()))?;
    }
    let replay = Replay::from_bytes(&replay_bytes).map_err(|err| {
        let reason = if strict && matches!(&err, ReplayError::Parse(s) if s.starts_with("Invalid time:")) {
            "invalid_life_bar_time"
        } else { classify_replay_error(&err, &manifest_fmt) };
        make_err(
            reason,
            format!(
                "rosu-replay failed (manifest_format='{manifest_fmt}', header_version={raw_version}): {err}"
            ),
        )
    })?;

    if replay.mode != ReplayGameMode::Std {
        return Err(make_err(
            "replay_non_standard_mode",
            format!("replay mode is {:?}, expected Std", replay.mode),
        ));
    }

    let detected_replay_format = if replay.is_lazer() {
        ReplayFormatKind::LazerOsr
    } else {
        ReplayFormatKind::LegacyOsr
    };

    // Refuse silent format mismatches when manifest claimed a specific format.
    if matches!(manifest_fmt.as_str(), "lazer_osr" | "legacy_osr")
        && manifest_fmt != detected_replay_format.as_str()
    {
        return Err(make_err(
            "replay_format_mismatch",
            format!(
                "manifest replay_format '{manifest_fmt}' != detected '{}' (game_version={})",
                detected_replay_format.as_str(),
                replay.game_version
            ),
        ));
    }

    // Cross-check replay header beatmap MD5 against the actual .osu file.
    if !replay.beatmap_hash.is_empty()
        && !replay
            .beatmap_hash
            .eq_ignore_ascii_case(&beatmap_md5_actual)
    {
        return Err(make_err(
            "beatmap_md5_mismatch_replay",
            format!(
                "replay beatmap_hash '{}' != actual .osu MD5 '{}'",
                replay.beatmap_hash, beatmap_md5_actual
            ),
        ));
    }

    // 3. Extract and normalize osu!standard cursor frames.
    let (frames, dropped_backwards_frames, dropped_nonfinite_frames) =
        normalize_osu_frames(&replay.replay_data);
    if frames.is_empty() {
        return Err(make_err(
            "replay_no_cursor_frames",
            "replay contains zero valid osu!standard cursor frames after normalization".to_string(),
        ));
    }

    let pauses_map_ms = replay
        .lazer_score_info
        .as_ref()
        .and_then(|info| info.pauses.clone())
        .unwrap_or_default();

    Ok(DecodedScorePair {
        record,
        beatmap,
        beatmap_md5_actual,
        replay,
        detected_replay_format,
        frames,
        dropped_backwards_frames,
        dropped_nonfinite_frames,
        pauses_map_ms,
    })
}

/// Resolve a content path directly, or fall back to an osu!lazer `files/{h[0]}/{h[0..2]}/{h}` root.
pub fn resolve_content_path(
    recorded_path: &str,
    storage_hash: &str,
    files_dir: Option<&Path>,
) -> Option<PathBuf> {
    if !recorded_path.is_empty() {
        let direct = Path::new(recorded_path);
        if direct.is_file() {
            return Some(direct.to_path_buf());
        }
    }

    if let Some(root) = files_dir {
        let h = storage_hash.trim().to_ascii_lowercase();
        if h.len() >= 2 && h.is_ascii() {
            let candidate = root.join(&h[0..1]).join(&h[0..2]).join(&h);
            if candidate.is_file() {
                return Some(candidate);
            }
            let nested = root.join("files").join(&h[0..1]).join(&h[0..2]).join(&h);
            if nested.is_file() {
                return Some(nested);
            }
        }
    }

    None
}

fn classify_replay_error(err: &ReplayError, manifest_fmt: &str) -> &'static str {
    if manifest_fmt == "unknown" {
        return "unsupported_replay_format";
    }
    match err {
        ReplayError::Io(_) | ReplayError::UnexpectedEof => "replay_truncated_or_io_error",
        ReplayError::InvalidStringByte(_) => "replay_invalid_header_string",
        ReplayError::InvalidFormat(_) => "replay_invalid_format",
        ReplayError::Utf8(_) => "replay_invalid_utf8",
        ReplayError::Lzma(_) | ReplayError::LzmaCustom(_) => "replay_lzma_decompress_error",
        ReplayError::SerdeJson(_) => "replay_lazer_score_info_json_error",
        ReplayError::Parse(_) => "replay_frame_parse_error",
    }
}

/// Normalize raw `rosu-replay` events into monotonic beatmap-ms cursor frames.
///
/// Mirrors osu! `LegacyScoreDecoder` behavior:
/// 1. Accumulate `time_delta` into `i64` beatmap milliseconds (skipping `-12345` RNG seed markers).
/// 2. Repair historical start-marker timestamp inversions in the first 3 frames.
/// 3. Strip osu!stable intro-skip sentinel frames `[256.0, -500.0]` at indices 0..2.
/// 4. Drop any non-finite coordinates or frames that move backwards in time (without reordering).
fn normalize_osu_frames(events: &[ReplayEvent]) -> (Vec<RawCursorFrame>, usize, usize) {
    let mut raw = Vec::with_capacity(events.len());
    let mut elapsed: i64 = 0;
    let mut dropped_nonfinite = 0usize;

    for event in events {
        let ReplayEvent::Osu(ev) = event else {
            continue;
        };
        if ev.time_delta == -12345 {
            continue;
        }
        elapsed = elapsed.saturating_add(i64::from(ev.time_delta));
        if !ev.x.is_finite() || !ev.y.is_finite() {
            dropped_nonfinite += 1;
            continue;
        }
        raw.push(RawCursorFrame {
            time_map_ms: elapsed,
            x: ev.x,
            y: ev.y,
            keys: ev.keys.value(),
        });
    }

    if raw.len() >= 2 && raw[1].time_map_ms < raw[0].time_map_ms {
        raw[1].time_map_ms = raw[0].time_map_ms;
        raw[0].time_map_ms = 0;
    }
    if raw.len() >= 3 && raw[0].time_map_ms > raw[2].time_map_ms {
        raw[0].time_map_ms = raw[2].time_map_ms;
        raw[1].time_map_ms = raw[2].time_map_ms;
    }

    if raw
        .get(1)
        .is_some_and(|f| (f.x - 256.0).abs() < f32::EPSILON && (f.y + 500.0).abs() < f32::EPSILON)
    {
        raw.remove(1);
    }
    if raw
        .first()
        .is_some_and(|f| (f.x - 256.0).abs() < f32::EPSILON && (f.y + 500.0).abs() < f32::EPSILON)
    {
        raw.remove(0);
    }

    let mut dropped_backwards = 0usize;
    let mut previous_time: Option<i64> = None;
    raw.retain(|frame| {
        if previous_time.is_some_and(|prev| frame.time_map_ms < prev) {
            dropped_backwards += 1;
            return false;
        }
        previous_time = Some(frame.time_map_ms);
        true
    });

    (raw, dropped_backwards, dropped_nonfinite)
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

// rosu-replay 0.3.0 silently skips records with a field count other than four.
// Validate the compressed payload separately for V2, leaving the V1 parser unchanged.
fn check_frame_stream(mut bytes: &[u8]) -> Result<(), ReplayError> {
    use std::io::Read;
    let mut header = rosu_replay::unpacker::Unpacker::new(&mut bytes);
    header.unpack_byte()?;
    header.unpack_int()?;
    for _ in 0..3 {
        header.unpack_string()?;
    }
    for _ in 0..6 {
        header.unpack_short()?;
    }
    header.unpack_int()?;
    header.unpack_short()?;
    header.unpack_byte()?;
    header.unpack_int()?;
    header.unpack_string()?;
    header.unpack_long()?;
    let n = header.unpack_int()? as usize;
    let data = bytes.get(..n).ok_or(ReplayError::UnexpectedEof)?;
    let mut raw = Vec::new();
    const LIMIT: u64 = 256 * 1024 * 1024;
    liblzma::read::XzDecoder::new_multi_decoder(data)
        .take(LIMIT + 1)
        .read_to_end(&mut raw)?;
    if raw.len() as u64 > LIMIT {
        return Err(ReplayError::InvalidFormat("oversized frame stream".into()));
    }
    let raw = raw.strip_suffix(b",").unwrap_or(&raw);
    for (i, frame) in raw.split(|&b| b == b',').enumerate() {
        if frame.iter().filter(|&&b| b == b'|').count() != 3 {
            return Err(ReplayError::InvalidFormat(format!("malformed frame {i}")));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use rosu_replay::unpacker::Unpacker;

    #[test]
    fn fractional_life_time_is_not_a_cursor_delta() {
        // Anonymous single-state reproduction from a v30000019 life graph.
        let mut input = Unpacker::new(&b"\x0b\x0a4803.72|1,"[..]);
        assert!(
            input
                .unpack_life_bar()
                .unwrap_err()
                .to_string()
                .contains("Invalid time:")
        );
        let (events, _) =
            Unpacker::<&[u8]>::parse_replay_data("17|0|0|0,0|1|1|1", rosu_replay::GameMode::Std)
                .unwrap();
        assert_eq!(events.len(), 2);
    }
}
