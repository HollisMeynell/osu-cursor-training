using System.Text.Json;

namespace LazerCatalog;

/// <summary>
/// Resolved osu!lazer data directory and diagnostic discovery trace.
/// </summary>
public sealed record LazerLocation(
    string DataDir,
    string RealmPath,
    string FilesDir,
    string DiscoverySource,
    string? StorageIniPath,
    IReadOnlyList<string> CheckedCandidates,
    IReadOnlyList<string> Warnings);

/// <summary>
/// Single mod entry preserving acronym and raw JSON settings (e.g. custom DT speed_change).
/// </summary>
public sealed record ModEntry(
    string Acronym,
    IReadOnlyDictionary<string, JsonElement>? Settings);

/// <summary>
/// Validated local osu!standard score paired with verified on-disk beatmap and replay paths.
/// </summary>
public sealed record CatalogScoreRecord(
    string SchemaVersion,
    string LazerVersion,
    string ScoreId,
    string Player,
    DateTimeOffset PlayedAt,
    string Ruleset,
    double Accuracy,
    int Miss,
    int Combo,
    IReadOnlyList<ModEntry> Mods,
    int? BeatmapId,
    int? BeatmapSetId,
    string BeatmapMd5,
    string Title,
    string Difficulty,
    double? Stars,
    string? StarsSource,
    double? Cs,
    double? Ar,
    double? Od,
    double? Hp,
    double? Bpm,
    double? LengthMs,
    string BeatmapPath,
    string BeatmapHash,
    string ReplayPath,
    string ReplayHash,
    string ReplayFormat,
    string? BeatmapFilename = null,
    string? ReplayFilename = null,
    string? BeatmapSetKey = null,
    bool IsLegacyScore = false);

/// <summary>
/// Score that could not form a valid, verified (beatmap, replay) pair.
/// </summary>
public sealed record RejectedScoreRecord(
    string ScoreId,
    string Reason,
    string? Detail,
    string? Ruleset,
    string? Player,
    DateTimeOffset? PlayedAt,
    string? BeatmapHash,
    string? BeatmapMd5,
    string? Title,
    string? Difficulty);

/// <summary>
/// Summary of Realm schema inspection (used by locate/diagnostics).
/// </summary>
public sealed record RealmSchemaInfo(
    IReadOnlyList<string> TableNames,
    IReadOnlyList<string> MissingRequiredTables,
    int ScoreCount,
    int BeatmapCount,
    int BeatmapSetCount,
    int FileCount);

/// <summary>
/// Full result of scanning an osu!lazer Realm database in read-only mode.
/// </summary>
public sealed record CatalogScanResult(
    LazerLocation Location,
    string DetectedLazerVersion,
    int TotalScoresScanned,
    int StandardScoresScanned,
    int NonStandardSkipped,
    int DeletePendingSkipped,
    IReadOnlyList<CatalogScoreRecord> ValidScores,
    IReadOnlyList<RejectedScoreRecord> RejectedScores,
    IReadOnlyDictionary<string, int> RejectionCounts);
