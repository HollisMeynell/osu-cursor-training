using System.Buffers.Binary;
using System.Globalization;
using System.Text.Json;
using System.Text.RegularExpressions;
using Realms;
using Realms.Schema;

namespace LazerCatalog;

/// <summary>
/// Read-only osu!lazer Realm reader for scores, beatmaps, and on-disk file path resolution.
/// Always copies client.realm to an isolated temp snapshot and opens with IsReadOnly=true, IsDynamic=true,
/// guaranteeing zero mutations, zero migrations, and zero sidecar files in the user's osu!lazer folder.
/// </summary>
public sealed class LazerReader
{
    public const string ManifestSchemaVersion = "v1";
    public const string BaseStandardStarsSource = "realm_base_standard";

    // Verified against ppy/osu official Realm models ([MapTo(...)] attributes).
    private static readonly string[] RequiredTables =
    [
        "Score",
        "Beatmap",
        "BeatmapSet",
        "BeatmapDifficulty",
        "BeatmapMetadata",
        "Ruleset",
        "File",
        "RealmNamedFileUsage",
        "RealmUser",
    ];

    private static readonly Regex RuntimeLogVersionRegex = new(
        @"Running\s+osu!\s+(?<ver>[0-9]{4}\.[0-9]+\.[0-9]+[^\s]*)",
        RegexOptions.Compiled | RegexOptions.IgnoreCase);

    /// <summary>
    /// Inspects the Realm schema and basic object counts without modifying the original database.
    /// </summary>
    public RealmSchemaInfo InspectSchema(LazerLocation location)
    {
        return WithReadOnlySnapshot(location, realm =>
        {
            var tableNames = realm.Schema.Select(s => s.Name).OrderBy(n => n, StringComparer.Ordinal).ToList();
            var missing = RequiredTables
                .Where(req => !realm.Schema.TryFindObjectSchema(req, out _))
                .ToList();

            int scoreCount = realm.Schema.TryFindObjectSchema("Score", out _) ? realm.DynamicApi.All("Score").Count() : 0;
            int beatmapCount = realm.Schema.TryFindObjectSchema("Beatmap", out _) ? realm.DynamicApi.All("Beatmap").Count() : 0;
            int beatmapSetCount = realm.Schema.TryFindObjectSchema("BeatmapSet", out _) ? realm.DynamicApi.All("BeatmapSet").Count() : 0;
            int fileCount = realm.Schema.TryFindObjectSchema("File", out _) ? realm.DynamicApi.All("File").Count() : 0;

            return new RealmSchemaInfo(
                TableNames: tableNames,
                MissingRequiredTables: missing,
                ScoreCount: scoreCount,
                BeatmapCount: beatmapCount,
                BeatmapSetCount: beatmapSetCount,
                FileCount: fileCount);
        });
    }

    /// <summary>
    /// Scans all local scores in client.realm (read-only snapshot), links each osu!standard score
    /// to its exact beatmap .osu content file and replay file on disk, and records explicit rejection
    /// reasons for any score that cannot form a verified pair.
    /// </summary>
    public CatalogScanResult ScanScores(LazerLocation location)
    {
        return WithReadOnlySnapshot(location, realm => ScanScoresCore(location, realm));
    }

    private static T WithReadOnlySnapshot<T>(LazerLocation location, Func<Realm, T> action)
    {
        if (!File.Exists(location.RealmPath))
            throw new FileNotFoundException($"osu!lazer database not found at '{location.RealmPath}'.", location.RealmPath);

        string tempDir = Path.Combine(Path.GetTempPath(), "LazerCatalog", $"snap-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        string snapshotPath = Path.Combine(tempDir, LazerLocator.RealmFilename);

        var previousSyncContext = SynchronizationContext.Current;
        try
        {
            CopyRealmSnapshot(location.RealmPath, snapshotPath);

            // Prevent Realm's native scheduler from hooking into caller SynchronizationContexts
            // (e.g. xUnit MaxConcurrencySyncContext or UI contexts) during synchronous read-only reads.
            SynchronizationContext.SetSynchronizationContext(null);

            var config = new RealmConfiguration(snapshotPath)
            {
                IsReadOnly = true,
                IsDynamic = true,
            };

            using var realm = Realm.GetInstance(config);
            return action(realm);
        }
        finally
        {
            SynchronizationContext.SetSynchronizationContext(previousSyncContext);
            TryDeleteDirectory(tempDir);
        }
    }

    private static void CopyRealmSnapshot(string sourcePath, string destinationPath)
    {
        try
        {
            using var source = new FileStream(
                sourcePath,
                FileMode.Open,
                FileAccess.Read,
                FileShare.ReadWrite | FileShare.Delete);
            using var destination = new FileStream(
                destinationPath,
                FileMode.CreateNew,
                FileAccess.Write,
                FileShare.None);
            source.CopyTo(destination);
        }
        catch (IOException ex)
        {
            throw new IOException(
                $"Failed to copy '{sourcePath}' for safe read-only inspection. " +
                "Please close osu!lazer completely and try again.",
                ex);
        }
    }

    private static CatalogScanResult ScanScoresCore(LazerLocation location, Realm realm)
    {
        ValidateRequiredSchema(realm);

        string? logVersion = TryDetectVersionFromLogs(location.DataDir);
        var rawScores = realm.DynamicApi.All("Score").ToList();

        string? latestScoreClientVersion = rawScores
            .Select(s => GetString(s, "ClientVersion").Trim())
            .Where(v => v.Length > 0)
            .OrderByDescending(v => v, StringComparer.Ordinal)
            .FirstOrDefault();

        string detectedLazerVersion = !string.IsNullOrWhiteSpace(logVersion)
            ? logVersion
            : (!string.IsNullOrWhiteSpace(latestScoreClientVersion) ? latestScoreClientVersion : "unknown");

        int totalScanned = 0;
        int standardScanned = 0;
        int nonStandardSkipped = 0;
        int deletePendingSkipped = 0;

        var validScores = new List<CatalogScoreRecord>();
        var rejectedScores = new List<RejectedScoreRecord>();
        var rejectionCounts = new Dictionary<string, int>(StringComparer.Ordinal);

        void AddRejection(
            string scoreId,
            string reason,
            string? detail,
            string? ruleset,
            string? player,
            DateTimeOffset? playedAt,
            string? beatmapHash,
            string? beatmapMd5,
            string? title,
            string? difficulty)
        {
            rejectedScores.Add(new RejectedScoreRecord(
                ScoreId: scoreId,
                Reason: reason,
                Detail: detail,
                Ruleset: ruleset,
                Player: player,
                PlayedAt: playedAt,
                BeatmapHash: beatmapHash,
                BeatmapMd5: beatmapMd5,
                Title: title,
                Difficulty: difficulty));

            rejectionCounts[reason] = rejectionCounts.TryGetValue(reason, out int c) ? c + 1 : 1;
        }

        foreach (var score in rawScores)
        {
            totalScanned++;

            string scoreId = GetGuidString(score, "ID");
            bool deletePending = GetBool(score, "DeletePending");
            if (deletePending)
            {
                deletePendingSkipped++;
                continue;
            }

            var rulesetObj = GetLink(score, "Ruleset");
            string rulesetShortName = rulesetObj != null ? GetString(rulesetObj, "ShortName") : string.Empty;
            int rulesetOnlineId = rulesetObj != null ? GetInt(rulesetObj, "OnlineID", -1) : -1;

            if (!IsStandardRuleset(rulesetShortName, rulesetOnlineId))
            {
                nonStandardSkipped++;
                continue;
            }

            standardScanned++;

            var userObj = GetEmbedded(score, "User");
            string player = userObj != null ? GetString(userObj, "Username") : string.Empty;
            DateTimeOffset playedAt = GetDateTimeOffset(score, "Date").ToUniversalTime();
            string scoreBeatmapHash = GetString(score, "BeatmapHash").Trim();
            string scoreClientVersion = GetString(score, "ClientVersion").Trim();

            var beatmapObj = GetLink(score, "BeatmapInfo");
            if (beatmapObj == null)
            {
                AddRejection(
                    scoreId,
                    "missing_beatmap_link",
                    "Score.BeatmapInfo is null (beatmap not installed locally or modified since score was set).",
                    "osu",
                    player,
                    playedAt,
                    NullIfEmpty(scoreBeatmapHash),
                    null,
                    null,
                    null);
                continue;
            }

            string beatmapHash = GetString(beatmapObj, "Hash").Trim();
            string beatmapMd5 = GetString(beatmapObj, "MD5Hash").Trim();
            string difficultyName = GetString(beatmapObj, "DifficultyName");
            var metadataObj = GetLink(beatmapObj, "Metadata");
            string title = ExtractBeatmapTitle(metadataObj);

            if (string.IsNullOrEmpty(beatmapHash))
            {
                AddRejection(
                    scoreId,
                    "missing_beatmap_hash",
                    "Beatmap.Hash is empty.",
                    "osu",
                    player,
                    playedAt,
                    null,
                    NullIfEmpty(beatmapMd5),
                    NullIfEmpty(title),
                    NullIfEmpty(difficultyName));
                continue;
            }

            // Verified from ppy/osu ScoreInfo.cs: ScoreInfo.BeatmapInfo only validly links when BeatmapInfo.Hash == ScoreInfo.BeatmapHash.
            if (!string.IsNullOrEmpty(scoreBeatmapHash) &&
                !string.Equals(scoreBeatmapHash, beatmapHash, StringComparison.OrdinalIgnoreCase))
            {
                AddRejection(
                    scoreId,
                    "beatmap_hash_mismatch",
                    $"Score.BeatmapHash ({scoreBeatmapHash}) != Beatmap.Hash ({beatmapHash}).",
                    "osu",
                    player,
                    playedAt,
                    beatmapHash,
                    NullIfEmpty(beatmapMd5),
                    NullIfEmpty(title),
                    NullIfEmpty(difficultyName));
                continue;
            }

            var beatmapRulesetObj = GetLink(beatmapObj, "Ruleset");
            if (beatmapRulesetObj != null)
            {
                string bmRulesetShort = GetString(beatmapRulesetObj, "ShortName");
                int bmRulesetId = GetInt(beatmapRulesetObj, "OnlineID", -1);
                if (!IsStandardRuleset(bmRulesetShort, bmRulesetId))
                {
                    AddRejection(
                        scoreId,
                        "non_standard_beatmap",
                        $"Linked beatmap ruleset is '{bmRulesetShort}' (OnlineID={bmRulesetId}), expected Standard.",
                        "osu",
                        player,
                        playedAt,
                        beatmapHash,
                        NullIfEmpty(beatmapMd5),
                        NullIfEmpty(title),
                        NullIfEmpty(difficultyName));
                    continue;
                }
            }

            var beatmapSetObj = GetLink(beatmapObj, "BeatmapSet");
            if (beatmapSetObj == null)
            {
                AddRejection(
                    scoreId,
                    "missing_beatmap_set",
                    "Beatmap.BeatmapSet is null.",
                    "osu",
                    player,
                    playedAt,
                    beatmapHash,
                    NullIfEmpty(beatmapMd5),
                    NullIfEmpty(title),
                    NullIfEmpty(difficultyName));
                continue;
            }

            if (GetBool(beatmapSetObj, "DeletePending"))
            {
                AddRejection(
                    scoreId,
                    "beatmap_set_delete_pending",
                    "Linked BeatmapSet is marked DeletePending.",
                    "osu",
                    player,
                    playedAt,
                    beatmapHash,
                    NullIfEmpty(beatmapMd5),
                    NullIfEmpty(title),
                    NullIfEmpty(difficultyName));
                continue;
            }

            // Resolve beatmap .osu content file strictly via BeatmapSet.Files matching Beatmap.Hash (ppy/osu BeatmapInfo.File).
            var beatmapFileResolution = ResolveBeatmapFile(location.FilesDir, beatmapSetObj, beatmapHash);
            if (!beatmapFileResolution.Success)
            {
                AddRejection(
                    scoreId,
                    beatmapFileResolution.ErrorReason!,
                    beatmapFileResolution.ErrorDetail,
                    "osu",
                    player,
                    playedAt,
                    beatmapHash,
                    NullIfEmpty(beatmapMd5),
                    NullIfEmpty(title),
                    NullIfEmpty(difficultyName));
                continue;
            }

            // Resolve replay file strictly via Score.Files (.osr entry, ppy/osu LegacyDatabasedScore).
            var replayFileResolution = ResolveReplayFile(location.FilesDir, score);
            if (!replayFileResolution.Success)
            {
                AddRejection(
                    scoreId,
                    replayFileResolution.ErrorReason!,
                    replayFileResolution.ErrorDetail,
                    "osu",
                    player,
                    playedAt,
                    beatmapHash,
                    NullIfEmpty(beatmapMd5),
                    NullIfEmpty(title),
                    NullIfEmpty(difficultyName));
                continue;
            }

            string replayFormat = DetectReplayFormat(replayFileResolution.FullPath!);

            int beatmapOnlineId = GetInt(beatmapObj, "OnlineID", -1);
            int beatmapSetOnlineId = GetInt(beatmapSetObj, "OnlineID", -1);
            string beatmapSetGuid = GetGuidString(beatmapSetObj, "ID");

            double rawStarRating = GetDouble(beatmapObj, "StarRating", -1);
            double? stars = rawStarRating >= 0 && double.IsFinite(rawStarRating) ? rawStarRating : null;
            string? starsSource = stars.HasValue ? BaseStandardStarsSource : null;

            var diffObj = GetEmbedded(beatmapObj, "Difficulty");
            double? cs = diffObj != null ? GetFiniteNumber(diffObj, "CircleSize") : null;
            double? ar = diffObj != null ? GetFiniteNumber(diffObj, "ApproachRate") : null;
            double? od = diffObj != null ? GetFiniteNumber(diffObj, "OverallDifficulty") : null;
            double? hp = diffObj != null ? GetFiniteNumber(diffObj, "DrainRate") : null;

            double rawBpm = GetDouble(beatmapObj, "BPM", -1);
            double? bpm = rawBpm > 0 && double.IsFinite(rawBpm) ? rawBpm : null;

            double rawLengthMs = GetDouble(beatmapObj, "Length", -1);
            double? lengthMs = rawLengthMs > 0 && double.IsFinite(rawLengthMs) ? rawLengthMs : null;

            double accuracy = GetDouble(score, "Accuracy", double.NaN);
            if (!double.IsFinite(accuracy) || accuracy < 0 || accuracy > 1.000001)
            {
                AddRejection(
                    scoreId,
                    "invalid_accuracy",
                    $"Score.Accuracy out of expected [0, 1] range: {accuracy.ToString(CultureInfo.InvariantCulture)}.",
                    "osu",
                    player,
                    playedAt,
                    beatmapHash,
                    NullIfEmpty(beatmapMd5),
                    NullIfEmpty(title),
                    NullIfEmpty(difficultyName));
                continue;
            }

            int combo = GetInt(score, "MaxCombo", 0);
            int miss = ParseMissCount(GetString(score, "Statistics"));
            var mods = ParseMods(GetString(score, "Mods"));
            bool isLegacyScore = GetBool(score, "IsLegacyScore");

            string recordLazerVersion = !string.IsNullOrWhiteSpace(scoreClientVersion)
                ? scoreClientVersion
                : detectedLazerVersion;

            validScores.Add(new CatalogScoreRecord(
                SchemaVersion: ManifestSchemaVersion,
                LazerVersion: recordLazerVersion,
                ScoreId: scoreId,
                Player: player,
                PlayedAt: playedAt,
                Ruleset: "osu",
                Accuracy: accuracy,
                Miss: miss,
                Combo: combo,
                Mods: mods,
                BeatmapId: beatmapOnlineId > 0 ? beatmapOnlineId : null,
                BeatmapSetId: beatmapSetOnlineId > 0 ? beatmapSetOnlineId : null,
                BeatmapMd5: beatmapMd5,
                Title: title,
                Difficulty: difficultyName,
                Stars: stars,
                StarsSource: starsSource,
                Cs: cs,
                Ar: ar,
                Od: od,
                Hp: hp,
                Bpm: bpm,
                LengthMs: lengthMs,
                BeatmapPath: beatmapFileResolution.FullPath!,
                BeatmapHash: beatmapFileResolution.StorageHash!,
                ReplayPath: replayFileResolution.FullPath!,
                ReplayHash: replayFileResolution.StorageHash!,
                ReplayFormat: replayFormat,
                BeatmapFilename: beatmapFileResolution.Filename,
                ReplayFilename: replayFileResolution.Filename,
                BeatmapSetKey: beatmapSetOnlineId > 0 ? $"online:{beatmapSetOnlineId}" : $"local:{beatmapSetGuid}",
                IsLegacyScore: isLegacyScore));
        }

        return new CatalogScanResult(
            Location: location,
            DetectedLazerVersion: detectedLazerVersion,
            TotalScoresScanned: totalScanned,
            StandardScoresScanned: standardScanned,
            NonStandardSkipped: nonStandardSkipped,
            DeletePendingSkipped: deletePendingSkipped,
            ValidScores: validScores,
            RejectedScores: rejectedScores,
            RejectionCounts: rejectionCounts);
    }

    private static void ValidateRequiredSchema(Realm realm)
    {
        var missing = RequiredTables
            .Where(t => !realm.Schema.TryFindObjectSchema(t, out _))
            .ToList();

        if (missing.Count > 0)
        {
            var present = string.Join(", ", realm.Schema.Select(s => s.Name).OrderBy(n => n, StringComparer.Ordinal));
            throw new InvalidOperationException(
                $"Incompatible osu!lazer Realm schema. " +
                $"Missing required table(s): {string.Join(", ", missing)}. " +
                $"Found tables: {present}");
        }
    }

    private readonly record struct FileResolutionResult(
        bool Success,
        string? FullPath,
        string? StorageHash,
        string? Filename,
        string? ErrorReason,
        string? ErrorDetail);

    private static FileResolutionResult ResolveBeatmapFile(string filesDir, IRealmObject beatmapSetObj, string beatmapHash)
    {
        var usages = GetEmbeddedList(beatmapSetObj, "Files");
        var matched = new List<(string Filename, string Hash)>();

        foreach (var usage in usages)
        {
            var fileObj = GetLink(usage, "File");
            if (fileObj == null)
                continue;

            string fileHash = GetString(fileObj, "Hash").Trim();
            if (string.Equals(fileHash, beatmapHash, StringComparison.OrdinalIgnoreCase))
            {
                string filename = GetString(usage, "Filename");
                matched.Add((filename, fileHash));
            }
        }

        if (matched.Count == 0)
        {
            return new FileResolutionResult(
                false, null, null, null,
                "beatmap_file_usage_missing",
                $"No entry in BeatmapSet.Files matched Beatmap.Hash '{beatmapHash}'.");
        }

        var osuEntries = matched
            .Where(m => m.Filename.EndsWith(".osu", StringComparison.OrdinalIgnoreCase))
            .ToList();

        if (osuEntries.Count == 0)
        {
            string actualNames = string.Join(", ", matched.Select(m => m.Filename));
            return new FileResolutionResult(
                false, null, null, null,
                "beatmap_file_not_osu",
                $"Matched BeatmapSet.Files entries for hash '{beatmapHash}' do not have .osu extension: [{actualNames}].");
        }

        // All matched entries share the exact same SHA-256 content hash -> identical on-disk storage file.
        var chosen = osuEntries[0];
        return VerifyStorageFile(filesDir, chosen.Hash, chosen.Filename, "beatmap");
    }

    private static FileResolutionResult ResolveReplayFile(string filesDir, IRealmObject scoreObj)
    {
        var usages = GetEmbeddedList(scoreObj, "Files");
        if (usages.Count == 0)
        {
            return new FileResolutionResult(
                false, null, null, null,
                "no_replay_file",
                "Score.Files is empty (no local replay attached to this score).");
        }

        var allFilenames = new List<string>();
        var osrEntries = new List<(string Filename, string Hash)>();

        foreach (var usage in usages)
        {
            string filename = GetString(usage, "Filename");
            allFilenames.Add(filename);

            if (!filename.EndsWith(".osr", StringComparison.OrdinalIgnoreCase))
                continue;

            var fileObj = GetLink(usage, "File");
            string fileHash = fileObj != null ? GetString(fileObj, "Hash").Trim() : string.Empty;
            osrEntries.Add((filename, fileHash));
        }

        if (osrEntries.Count == 0)
        {
            return new FileResolutionResult(
                false, null, null, null,
                "no_osr_replay_entry",
                $"Score.Files contains no .osr entry (found: [{string.Join(", ", allFilenames)}]).");
        }

        var validHashed = osrEntries.Where(e => !string.IsNullOrEmpty(e.Hash)).ToList();
        if (validHashed.Count == 0)
        {
            return new FileResolutionResult(
                false, null, null, null,
                "missing_replay_file_hash",
                "Replay .osr entry in Score.Files has missing File/Hash link.");
        }

        var distinctHashes = validHashed
            .Select(e => e.Hash.ToLowerInvariant())
            .Distinct(StringComparer.Ordinal)
            .ToList();

        if (distinctHashes.Count > 1)
        {
            return new FileResolutionResult(
                false, null, null, null,
                "ambiguous_replay_files",
                $"Score.Files contains multiple distinct .osr hashes: [{string.Join(", ", distinctHashes)}].");
        }

        var chosen = validHashed[0];
        return VerifyStorageFile(filesDir, chosen.Hash, chosen.Filename, "replay");
    }

    /// <summary>
    /// Computes osu!lazer's content-addressed storage path (ModelExtensions.GetStoragePath):
    ///   files/&lt;hash[0]&gt;/&lt;hash[0..2]&gt;/&lt;hash&gt;
    /// and verifies the file exists, is readable, and is non-empty.
    /// </summary>
    public static string GetStorageFilePath(string filesDir, string hash)
    {
        if (!IsValidStorageHash(hash))
            throw new ArgumentException($"Invalid storage hash '{hash}'.", nameof(hash));

        string relative = Path.Combine(hash[..1], hash[..2], hash);
        return Path.GetFullPath(Path.Combine(filesDir, relative));
    }

    private static FileResolutionResult VerifyStorageFile(
        string filesDir,
        string hash,
        string filename,
        string kind)
    {
        if (!IsValidStorageHash(hash))
        {
            return new FileResolutionResult(
                false, null, null, null,
                $"invalid_{kind}_hash",
                $"Invalid storage hash '{hash}' for {kind} file '{filename}'.");
        }

        // Check exact stored hash casing first, then lowercase fallback for case-sensitive filesystems.
        string candidatePath = GetStorageFilePath(filesDir, hash);
        string resolvedHash = hash;
        if (!File.Exists(candidatePath))
        {
            string lowerHash = hash.ToLowerInvariant();
            string lowerPath = GetStorageFilePath(filesDir, lowerHash);
            if (File.Exists(lowerPath))
            {
                candidatePath = lowerPath;
                resolvedHash = lowerHash;
            }
            else
            {
                return new FileResolutionResult(
                    false, null, null, null,
                    $"{kind}_file_missing",
                    $"Expected {kind} file does not exist on disk: '{candidatePath}' (usage '{filename}').");
            }
        }

        try
        {
            using var stream = new FileStream(candidatePath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            if (stream.Length <= 0)
            {
                return new FileResolutionResult(
                    false, null, null, null,
                    $"{kind}_file_empty",
                    $"Resolved {kind} file is empty (0 bytes): '{candidatePath}'.");
            }

            // Confirm at least 1 byte is readable.
            if (stream.ReadByte() < 0)
            {
                return new FileResolutionResult(
                    false, null, null, null,
                    $"{kind}_file_unreadable",
                    $"Could not read bytes from {kind} file: '{candidatePath}'.");
            }
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            return new FileResolutionResult(
                false, null, null, null,
                $"{kind}_file_unreadable",
                $"Cannot open {kind} file '{candidatePath}': {ex.Message}");
        }

        return new FileResolutionResult(true, candidatePath, resolvedHash, filename, null, null);
    }

    /// <summary>
    /// Inspects the first 5 bytes of an .osr replay file (read-only) to classify its format
    /// according to ppy/osu LegacyScoreEncoder version rules:
    ///   - byte 0: ruleset/mode (0 = osu!standard)
    ///   - bytes 1..4: little-endian int32 version
    ///     * 30000000..39999999 -> "lazer_osr" (LegacyScoreEncoder.FIRST_LAZER_VERSION)
    ///     * 20070000..29999999 -> "legacy_osr" (osu!stable YYYYMMDD)
    ///     * otherwise          -> "unknown"
    /// </summary>
    public static string DetectReplayFormat(string replayPath)
    {
        try
        {
            Span<byte> header = stackalloc byte[5];
            using var stream = new FileStream(replayPath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            int totalRead = 0;
            while (totalRead < header.Length)
            {
                int n = stream.Read(header[totalRead..]);
                if (n <= 0)
                    return "unknown";
                totalRead += n;
            }

            byte mode = header[0];
            int version = BinaryPrimitives.ReadInt32LittleEndian(header[1..5]);

            if (mode > 3)
                return "unknown";

            if (version >= 30_000_000 && version < 40_000_000)
                return "lazer_osr";

            if (version >= 20_070_000 && version < 30_000_000)
                return "legacy_osr";

            return "unknown";
        }
        catch
        {
            return "unknown";
        }
    }

    public static IReadOnlyList<ModEntry> ParseMods(string modsJson)
    {
        if (string.IsNullOrWhiteSpace(modsJson))
            return Array.Empty<ModEntry>();

        try
        {
            using var doc = JsonDocument.Parse(modsJson);
            if (doc.RootElement.ValueKind != JsonValueKind.Array)
                return Array.Empty<ModEntry>();

            var result = new List<ModEntry>();
            foreach (var element in doc.RootElement.EnumerateArray())
            {
                if (element.ValueKind != JsonValueKind.Object)
                    continue;

                string? acronym = null;
                if (element.TryGetProperty("acronym", out var acrProp) && acrProp.ValueKind == JsonValueKind.String)
                    acronym = acrProp.GetString();
                else if (element.TryGetProperty("Acronym", out var acrPropPascal) && acrPropPascal.ValueKind == JsonValueKind.String)
                    acronym = acrPropPascal.GetString();

                if (string.IsNullOrWhiteSpace(acronym))
                    continue;

                Dictionary<string, JsonElement>? settings = null;
                if ((element.TryGetProperty("settings", out var settingsProp) ||
                     element.TryGetProperty("Settings", out settingsProp)) &&
                    settingsProp.ValueKind == JsonValueKind.Object)
                {
                    var dict = new Dictionary<string, JsonElement>(StringComparer.Ordinal);
                    foreach (var kvp in settingsProp.EnumerateObject())
                    {
                        dict[kvp.Name] = kvp.Value.Clone();
                    }
                    if (dict.Count > 0)
                        settings = dict;
                }

                result.Add(new ModEntry(acronym, settings));
            }

            return result;
        }
        catch (JsonException)
        {
            return Array.Empty<ModEntry>();
        }
    }

    public static int ParseMissCount(string statisticsJson)
    {
        if (string.IsNullOrWhiteSpace(statisticsJson))
            return 0;

        try
        {
            using var doc = JsonDocument.Parse(statisticsJson);
            if (doc.RootElement.ValueKind != JsonValueKind.Object)
                return 0;

            foreach (var prop in doc.RootElement.EnumerateObject())
            {
                if (string.Equals(prop.Name, "Miss", StringComparison.OrdinalIgnoreCase) &&
                    prop.Value.ValueKind == JsonValueKind.Number &&
                    prop.Value.TryGetInt32(out int count))
                {
                    return count;
                }
            }
        }
        catch (JsonException)
        {
            // Malformed statistics JSON; treat as 0 rather than crashing scan.
        }

        return 0;
    }

    private static string? TryDetectVersionFromLogs(string dataDir)
    {
        string runtimeLog = Path.Combine(dataDir, "logs", "runtime.log");
        if (!File.Exists(runtimeLog))
            return null;

        try
        {
            using var stream = new FileStream(runtimeLog, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            using var reader = new StreamReader(stream);
            for (int i = 0; i < 40; i++)
            {
                string? line = reader.ReadLine();
                if (line == null)
                    break;

                var match = RuntimeLogVersionRegex.Match(line);
                if (match.Success)
                    return match.Groups["ver"].Value;
            }
        }
        catch
        {
            // Non-fatal.
        }

        return null;
    }

    private static bool IsStandardRuleset(string shortName, int onlineId)
    {
        if (!string.IsNullOrWhiteSpace(shortName))
            return string.Equals(shortName, "osu", StringComparison.OrdinalIgnoreCase);

        return onlineId == 0;
    }

    private static string ExtractBeatmapTitle(IRealmObject? metadataObj)
    {
        if (metadataObj == null)
            return string.Empty;

        string title = GetString(metadataObj, "Title");
        if (!string.IsNullOrWhiteSpace(title))
            return title;

        return GetString(metadataObj, "TitleUnicode");
    }

    private static bool IsValidStorageHash(string? hash)
    {
        if (string.IsNullOrWhiteSpace(hash) || hash.Length < 2)
            return false;

        foreach (char c in hash)
        {
            bool isHex = (c >= '0' && c <= '9') ||
                         (c >= 'a' && c <= 'f') ||
                         (c >= 'A' && c <= 'F');
            if (!isHex)
                return false;
        }

        return true;
    }

    private static string? NullIfEmpty(string? s) => string.IsNullOrWhiteSpace(s) ? null : s;

    private static bool HasProperty(IRealmObjectBase obj, string name, out Property prop)
    {
        if (obj.ObjectSchema == null)
        {
            prop = default;
            return false;
        }

        return obj.ObjectSchema.TryFindProperty(name, out prop);
    }

    private static string GetGuidString(IRealmObjectBase obj, string name)
    {
        if (!HasProperty(obj, name, out var prop))
            return string.Empty;

        return prop.Type switch
        {
            PropertyType.Guid => obj.DynamicApi.Get<Guid>(name).ToString("D"),
            PropertyType.NullableGuid => obj.DynamicApi.Get<Guid?>(name)?.ToString("D") ?? string.Empty,
            PropertyType.String or PropertyType.NullableString => obj.DynamicApi.Get<string?>(name) ?? string.Empty,
            _ => string.Empty,
        };
    }

    private static string GetString(IRealmObjectBase obj, string name)
    {
        if (!HasProperty(obj, name, out _))
            return string.Empty;

        return obj.DynamicApi.Get<string?>(name) ?? string.Empty;
    }

    private static bool GetBool(IRealmObjectBase obj, string name)
    {
        if (!HasProperty(obj, name, out var prop))
            return false;

        return prop.Type == PropertyType.NullableBool
            ? (obj.DynamicApi.Get<bool?>(name) ?? false)
            : obj.DynamicApi.Get<bool>(name);
    }

    private static int GetInt(IRealmObjectBase obj, string name, int defaultValue)
    {
        if (!HasProperty(obj, name, out var prop))
            return defaultValue;

        if (prop.Type == PropertyType.NullableInt)
            return obj.DynamicApi.Get<int?>(name) ?? defaultValue;

        return obj.DynamicApi.Get<int>(name);
    }

    private static double GetDouble(IRealmObjectBase obj, string name, double defaultValue)
    {
        if (!HasProperty(obj, name, out var prop))
            return defaultValue;

        return prop.Type switch
        {
            PropertyType.Double => obj.DynamicApi.Get<double>(name),
            PropertyType.NullableDouble => obj.DynamicApi.Get<double?>(name) ?? defaultValue,
            PropertyType.Float => obj.DynamicApi.Get<float>(name),
            PropertyType.NullableFloat => obj.DynamicApi.Get<float?>(name) ?? defaultValue,
            _ => defaultValue,
        };
    }

    private static double? GetFiniteNumber(IRealmObjectBase obj, string name)
    {
        double value = GetDouble(obj, name, double.NaN);
        return double.IsFinite(value) ? value : null;
    }

    private static DateTimeOffset GetDateTimeOffset(IRealmObjectBase obj, string name)
    {
        if (!HasProperty(obj, name, out var prop))
            return DateTimeOffset.MinValue;

        if (prop.Type == PropertyType.NullableDate)
            return obj.DynamicApi.Get<DateTimeOffset?>(name) ?? DateTimeOffset.MinValue;

        return obj.DynamicApi.Get<DateTimeOffset>(name);
    }

    private static IRealmObject? GetLink(IRealmObjectBase obj, string name)
    {
        if (!HasProperty(obj, name, out _))
            return null;

        return obj.DynamicApi.Get<IRealmObject?>(name);
    }

    private static IEmbeddedObject? GetEmbedded(IRealmObjectBase obj, string name)
    {
        if (!HasProperty(obj, name, out _))
            return null;

        return obj.DynamicApi.Get<IEmbeddedObject?>(name);
    }

    private static IList<IEmbeddedObject> GetEmbeddedList(IRealmObjectBase obj, string name)
    {
        if (!HasProperty(obj, name, out _))
            return Array.Empty<IEmbeddedObject>();

        return obj.DynamicApi.GetList<IEmbeddedObject>(name);
    }

    private static void TryDeleteDirectory(string path)
    {
        try
        {
            if (Directory.Exists(path))
                Directory.Delete(path, recursive: true);
        }
        catch
        {
            // Best-effort temp cleanup.
        }
    }
}
