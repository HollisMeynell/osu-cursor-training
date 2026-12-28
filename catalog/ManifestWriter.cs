using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace LazerCatalog;

/// <summary>
/// Paths and counts produced by ManifestWriter.WriteExport.
/// </summary>
public sealed record ExportResult(
    string OutputDir,
    string ManifestPath,
    string RejectedPath,
    string SummaryPath,
    int ExportedCount,
    int RejectedCount);

/// <summary>
/// Writes UTF-8 (no BOM) manifest.jsonl, rejected.jsonl, and summary.json matching docs/formats.md v1.
/// </summary>
public sealed class ManifestWriter
{
    private static readonly UTF8Encoding Utf8NoBom = new(encoderShouldEmitUTF8Identifier: false);

    private static readonly JsonSerializerOptions JsonLineOptions = new()
    {
        WriteIndented = false,
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        DefaultIgnoreCondition = JsonIgnoreCondition.Never,
    };

    private static readonly JsonSerializerOptions PrettyJsonOptions = new()
    {
        WriteIndented = true,
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        DefaultIgnoreCondition = JsonIgnoreCondition.Never,
    };

    public ExportResult WriteExport(
        string outputDir,
        CatalogScanResult scan,
        ScoreFilterResult filtered)
    {
        string fullOutDir = Path.GetFullPath(outputDir);
        Directory.CreateDirectory(fullOutDir);

        string manifestPath = Path.Combine(fullOutDir, "manifest.jsonl");
        string rejectedPath = Path.Combine(fullOutDir, "rejected.jsonl");
        string summaryPath = Path.Combine(fullOutDir, "summary.json");

        WriteManifestJsonl(manifestPath, filtered.MatchedScores);
        WriteRejectedJsonl(rejectedPath, scan.RejectedScores);
        WriteSummaryJson(summaryPath, scan, filtered, manifestPath, rejectedPath);

        return new ExportResult(
            OutputDir: fullOutDir,
            ManifestPath: manifestPath,
            RejectedPath: rejectedPath,
            SummaryPath: summaryPath,
            ExportedCount: filtered.MatchedScores.Count,
            RejectedCount: scan.RejectedScores.Count);
    }

    private static void WriteManifestJsonl(string path, IReadOnlyList<CatalogScoreRecord> scores)
    {
        using var writer = new StreamWriter(path, append: false, Utf8NoBom);
        foreach (var s in scores)
        {
            var dto = new ManifestLineDto
            {
                SchemaVersion = s.SchemaVersion,
                LazerVersion = s.LazerVersion,
                ScoreId = s.ScoreId,
                Player = s.Player,
                PlayedAt = s.PlayedAt.ToUniversalTime().ToString("O"),
                Ruleset = s.Ruleset,
                Accuracy = s.Accuracy,
                Miss = s.Miss,
                Combo = s.Combo,
                Mods = s.Mods.Select(m => new ModDto
                {
                    Acronym = m.Acronym,
                    Settings = m.Settings is { Count: > 0 } ? m.Settings : null,
                }).ToList(),
                BeatmapId = s.BeatmapId,
                BeatmapSetId = s.BeatmapSetId,
                BeatmapMd5 = s.BeatmapMd5,
                Title = s.Title,
                Difficulty = s.Difficulty,
                Stars = s.Stars,
                StarsSource = s.StarsSource,
                Cs = s.Cs,
                Ar = s.Ar,
                Od = s.Od,
                Hp = s.Hp,
                Bpm = s.Bpm,
                LengthMs = s.LengthMs,
                BeatmapPath = s.BeatmapPath,
                BeatmapHash = s.BeatmapHash,
                ReplayPath = s.ReplayPath,
                ReplayHash = s.ReplayHash,
                ReplayFormat = s.ReplayFormat,
            };

            writer.WriteLine(JsonSerializer.Serialize(dto, JsonLineOptions));
        }
    }

    private static void WriteRejectedJsonl(string path, IReadOnlyList<RejectedScoreRecord> rejected)
    {
        using var writer = new StreamWriter(path, append: false, Utf8NoBom);
        foreach (var r in rejected)
        {
            var dto = new RejectedLineDto
            {
                SchemaVersion = LazerReader.ManifestSchemaVersion,
                ScoreId = r.ScoreId,
                Reason = r.Reason,
                Detail = r.Detail,
                Ruleset = r.Ruleset,
                Player = r.Player,
                PlayedAt = r.PlayedAt?.ToUniversalTime().ToString("O"),
                BeatmapHash = r.BeatmapHash,
                BeatmapMd5 = r.BeatmapMd5,
                Title = r.Title,
                Difficulty = r.Difficulty,
            };

            writer.WriteLine(JsonSerializer.Serialize(dto, JsonLineOptions));
        }
    }

    private static void WriteSummaryJson(
        string path,
        CatalogScanResult scan,
        ScoreFilterResult filtered,
        string manifestPath,
        string rejectedPath)
    {
        var replayFormats = filtered.MatchedScores
            .GroupBy(s => s.ReplayFormat, StringComparer.Ordinal)
            .OrderBy(g => g.Key, StringComparer.Ordinal)
            .ToDictionary(g => g.Key, g => g.Count(), StringComparer.Ordinal);

        var summary = new ExportSummaryDto
        {
            SchemaVersion = LazerReader.ManifestSchemaVersion,
            ExportedAtUtc = DateTimeOffset.UtcNow.ToString("O"),
            DetectedLazerVersion = scan.DetectedLazerVersion,
            DiscoverySource = scan.Location.DiscoverySource,
            DataDir = scan.Location.DataDir,
            ManifestPath = manifestPath,
            RejectedPath = rejectedPath,
            Filters = new FilterSummaryDto
            {
                MinStars = filtered.Options.MinStars,
                MaxStars = filtered.Options.MaxStars,
                MinAccPercent = filtered.Options.MinAccPercent,
                MaxAccPercent = filtered.Options.MaxAccPercent,
                MinLengthSeconds = filtered.Options.MinLengthSeconds,
                MaxLengthSeconds = filtered.Options.MaxLengthSeconds,
                SortBy = filtered.Options.SortBy.ToString().ToLowerInvariant(),
                SortOrder = filtered.Options.EffectiveSortOrder.ToString().ToLowerInvariant(),
                Limit = filtered.Options.Limit,
                StarBucketStep = filtered.Options.StarBucketStep,
                PerBucketLimit = filtered.Options.PerBucketLimit,
            },
            Counts = new CountsSummaryDto
            {
                TotalScoresScanned = scan.TotalScoresScanned,
                DeletePendingSkipped = scan.DeletePendingSkipped,
                NonStandardSkipped = scan.NonStandardSkipped,
                StandardScoresScanned = scan.StandardScoresScanned,
                FileOrLinkRejected = scan.RejectedScores.Count,
                ValidBeforeFilter = filtered.InputValidCount,
                ExcludedMissingStars = filtered.ExcludedMissingStars,
                ExcludedByStars = filtered.ExcludedByStars,
                ExcludedByAccuracy = filtered.ExcludedByAccuracy,
                ExcludedMissingLength = filtered.ExcludedMissingLength,
                ExcludedByLength = filtered.ExcludedByLength,
                MatchedBeforeLimit = filtered.MatchedBeforeLimit,
                ExcludedByBucketLimit = filtered.ExcludedByBucketLimit,
                ExcludedByLimit = filtered.ExcludedByLimit,
                TotalExcludedByFilters = filtered.TotalExcluded,
                Exported = filtered.MatchedScores.Count,
            },
            StarBuckets = filtered.StarBuckets.Select(b => new StarBucketDto
            {
                Range = b.Label,
                LowerInclusive = b.LowerInclusive,
                UpperExclusive = b.UpperExclusive,
                MatchedBeforeLimit = b.MatchedBeforeBucketLimit,
                Kept = b.KeptAfterBucketLimit,
            }).ToList(),
            FileRejectionReasons = scan.RejectionCounts
                .OrderByDescending(kv => kv.Value)
                .ThenBy(kv => kv.Key, StringComparer.Ordinal)
                .ToDictionary(kv => kv.Key, kv => kv.Value, StringComparer.Ordinal),
            ExportedReplayFormats = replayFormats,
        };

        File.WriteAllText(path, JsonSerializer.Serialize(summary, PrettyJsonOptions) + Environment.NewLine, Utf8NoBom);
    }

    private sealed class ModDto
    {
        [JsonPropertyName("acronym")]
        public required string Acronym { get; init; }

        [JsonPropertyName("settings")]
        [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
        public IReadOnlyDictionary<string, JsonElement>? Settings { get; init; }
    }

    private sealed class ManifestLineDto
    {
        [JsonPropertyName("schema_version")] public required string SchemaVersion { get; init; }
        [JsonPropertyName("lazer_version")] public required string LazerVersion { get; init; }
        [JsonPropertyName("score_id")] public required string ScoreId { get; init; }
        [JsonPropertyName("player")] public required string Player { get; init; }
        [JsonPropertyName("played_at")] public required string PlayedAt { get; init; }
        [JsonPropertyName("ruleset")] public required string Ruleset { get; init; }
        [JsonPropertyName("accuracy")] public required double Accuracy { get; init; }
        [JsonPropertyName("miss")] public required int Miss { get; init; }
        [JsonPropertyName("combo")] public required int Combo { get; init; }
        [JsonPropertyName("mods")] public required IReadOnlyList<ModDto> Mods { get; init; }
        [JsonPropertyName("beatmap_id")] public required int? BeatmapId { get; init; }
        [JsonPropertyName("beatmapset_id")] public required int? BeatmapSetId { get; init; }
        [JsonPropertyName("beatmap_md5")] public required string BeatmapMd5 { get; init; }
        [JsonPropertyName("title")] public required string Title { get; init; }
        [JsonPropertyName("difficulty")] public required string Difficulty { get; init; }
        [JsonPropertyName("stars")] public required double? Stars { get; init; }
        [JsonPropertyName("stars_source")] public required string? StarsSource { get; init; }
        [JsonPropertyName("cs")] public required double? Cs { get; init; }
        [JsonPropertyName("ar")] public required double? Ar { get; init; }
        [JsonPropertyName("od")] public required double? Od { get; init; }
        [JsonPropertyName("hp")] public required double? Hp { get; init; }
        [JsonPropertyName("bpm")] public required double? Bpm { get; init; }
        [JsonPropertyName("length_ms")] public required double? LengthMs { get; init; }
        [JsonPropertyName("beatmap_path")] public required string BeatmapPath { get; init; }
        [JsonPropertyName("beatmap_hash")] public required string BeatmapHash { get; init; }
        [JsonPropertyName("replay_path")] public required string ReplayPath { get; init; }
        [JsonPropertyName("replay_hash")] public required string ReplayHash { get; init; }
        [JsonPropertyName("replay_format")] public required string ReplayFormat { get; init; }
    }

    private sealed class RejectedLineDto
    {
        [JsonPropertyName("schema_version")] public required string SchemaVersion { get; init; }
        [JsonPropertyName("score_id")] public required string ScoreId { get; init; }
        [JsonPropertyName("reason")] public required string Reason { get; init; }
        [JsonPropertyName("detail")] public required string? Detail { get; init; }
        [JsonPropertyName("ruleset")] public required string? Ruleset { get; init; }
        [JsonPropertyName("player")] public required string? Player { get; init; }
        [JsonPropertyName("played_at")] public required string? PlayedAt { get; init; }
        [JsonPropertyName("beatmap_hash")] public required string? BeatmapHash { get; init; }
        [JsonPropertyName("beatmap_md5")] public required string? BeatmapMd5 { get; init; }
        [JsonPropertyName("title")] public required string? Title { get; init; }
        [JsonPropertyName("difficulty")] public required string? Difficulty { get; init; }
    }

    private sealed class FilterSummaryDto
    {
        [JsonPropertyName("min_stars")] public double? MinStars { get; init; }
        [JsonPropertyName("max_stars")] public double? MaxStars { get; init; }
        [JsonPropertyName("min_acc_percent")] public double? MinAccPercent { get; init; }
        [JsonPropertyName("max_acc_percent")] public double? MaxAccPercent { get; init; }
        [JsonPropertyName("min_length_seconds")] public double? MinLengthSeconds { get; init; }
        [JsonPropertyName("max_length_seconds")] public double? MaxLengthSeconds { get; init; }
        [JsonPropertyName("sort_by")] public required string SortBy { get; init; }
        [JsonPropertyName("sort_order")] public required string SortOrder { get; init; }
        [JsonPropertyName("limit")] public int? Limit { get; init; }
        [JsonPropertyName("star_bucket_step")] public double? StarBucketStep { get; init; }
        [JsonPropertyName("per_bucket_limit")] public int? PerBucketLimit { get; init; }
    }

    private sealed class StarBucketDto
    {
        [JsonPropertyName("range")] public required string Range { get; init; }
        [JsonPropertyName("lower_inclusive")] public required double LowerInclusive { get; init; }
        [JsonPropertyName("upper_exclusive")] public required double UpperExclusive { get; init; }
        [JsonPropertyName("matched_before_limit")] public required int MatchedBeforeLimit { get; init; }
        [JsonPropertyName("kept")] public required int Kept { get; init; }
    }

    private sealed class CountsSummaryDto
    {
        [JsonPropertyName("total_scores_scanned")] public int TotalScoresScanned { get; init; }
        [JsonPropertyName("delete_pending_skipped")] public int DeletePendingSkipped { get; init; }
        [JsonPropertyName("non_standard_skipped")] public int NonStandardSkipped { get; init; }
        [JsonPropertyName("standard_scores_scanned")] public int StandardScoresScanned { get; init; }
        [JsonPropertyName("file_or_link_rejected")] public int FileOrLinkRejected { get; init; }
        [JsonPropertyName("valid_before_filter")] public int ValidBeforeFilter { get; init; }
        [JsonPropertyName("excluded_missing_stars")] public int ExcludedMissingStars { get; init; }
        [JsonPropertyName("excluded_by_stars")] public int ExcludedByStars { get; init; }
        [JsonPropertyName("excluded_by_accuracy")] public int ExcludedByAccuracy { get; init; }
        [JsonPropertyName("excluded_missing_length")] public int ExcludedMissingLength { get; init; }
        [JsonPropertyName("excluded_by_length")] public int ExcludedByLength { get; init; }
        [JsonPropertyName("matched_before_limit")] public int MatchedBeforeLimit { get; init; }
        [JsonPropertyName("excluded_by_bucket_limit")] public int ExcludedByBucketLimit { get; init; }
        [JsonPropertyName("excluded_by_limit")] public int ExcludedByLimit { get; init; }
        [JsonPropertyName("total_excluded_by_filters")] public int TotalExcludedByFilters { get; init; }
        [JsonPropertyName("exported")] public int Exported { get; init; }
    }

    private sealed class ExportSummaryDto
    {
        [JsonPropertyName("schema_version")] public required string SchemaVersion { get; init; }
        [JsonPropertyName("exported_at_utc")] public required string ExportedAtUtc { get; init; }
        [JsonPropertyName("detected_lazer_version")] public required string DetectedLazerVersion { get; init; }
        [JsonPropertyName("discovery_source")] public required string DiscoverySource { get; init; }
        [JsonPropertyName("data_dir")] public required string DataDir { get; init; }
        [JsonPropertyName("manifest_path")] public required string ManifestPath { get; init; }
        [JsonPropertyName("rejected_path")] public required string RejectedPath { get; init; }
        [JsonPropertyName("filters")] public required FilterSummaryDto Filters { get; init; }
        [JsonPropertyName("counts")] public required CountsSummaryDto Counts { get; init; }
        [JsonPropertyName("star_buckets")] public required IReadOnlyList<StarBucketDto> StarBuckets { get; init; }
        [JsonPropertyName("file_rejection_reasons")] public required IReadOnlyDictionary<string, int> FileRejectionReasons { get; init; }
        [JsonPropertyName("exported_replay_formats")] public required IReadOnlyDictionary<string, int> ExportedReplayFormats { get; init; }
    }
}
