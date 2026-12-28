using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using Realms;
using Xunit;

namespace LazerCatalog.Tests;

public sealed class LazerReaderTests : IDisposable
{
    private readonly string _dataDir;
    private readonly string _filesDir;
    private readonly string _realmPath;

    public LazerReaderTests()
    {
        _dataDir = Path.Combine(Path.GetTempPath(), "LazerCatalogTests", $"lazer-{Guid.NewGuid():N}");
        _filesDir = Path.Combine(_dataDir, "files");
        _realmPath = Path.Combine(_dataDir, "client.realm");
        Directory.CreateDirectory(_filesDir);
    }

    public void Dispose()
    {
        if (Directory.Exists(_dataDir))
            Directory.Delete(_dataDir, recursive: true);
    }

    private (string Sha256, string Md5, string FullPath) WriteStoreFile(byte[] content)
    {
        string sha256 = Convert.ToHexString(SHA256.HashData(content)).ToLowerInvariant();
        string md5 = Convert.ToHexString(MD5.HashData(content)).ToLowerInvariant();
        string path = LazerReader.GetStorageFilePath(_filesDir, sha256);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        File.WriteAllBytes(path, content);
        return (sha256, md5, path);
    }

    private static byte[] MakeOsrBytes(byte mode, int version, string tag)
    {
        byte[] payload = Encoding.UTF8.GetBytes(tag);
        byte[] bytes = new byte[5 + payload.Length];
        bytes[0] = mode;
        BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(1, 4), version);
        payload.CopyTo(bytes.AsSpan(5));
        return bytes;
    }

    private static string ComputeFileSha256(string path)
        => Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(path))).ToLowerInvariant();

    [Fact]
    public void ScanScores_ResolvesMultiDiffMultiScoreNoReplayAndNeverMutatesRealm()
    {
        // Prepare real on-disk content-addressed files in files/x/xy/hash
        var osuDiffA = WriteStoreFile(Encoding.UTF8.GetBytes("osu file format v14\n[Metadata]\nTitle:Harumachi Clover\nVersion:Insane\n"));
        var osuDiffB = WriteStoreFile(Encoding.UTF8.GetBytes("osu file format v14\n[Metadata]\nTitle:Harumachi Clover\nVersion:Extra\n"));
        var osuUnsubmitted = WriteStoreFile(Encoding.UTF8.GetBytes("osu file format v14\n[Metadata]\nTitle:Local Practice\nVersion:Jump\n"));

        var replayA1 = WriteStoreFile(MakeOsrBytes(0, 30000019, "replay-a1-lazer"));
        var replayA2 = WriteStoreFile(MakeOsrBytes(0, 20231215, "replay-a2-legacy"));
        var replayB1 = WriteStoreFile(MakeOsrBytes(0, 30000019, "replay-b1-lazer"));
        var replayUnsub = WriteStoreFile([0xFF, 0x01, 0x02, 0x03, 0x04, 0x05]); // unknown header

        Guid scoreA1Id = Guid.NewGuid();
        Guid scoreA2Id = Guid.NewGuid();
        Guid scoreB1Id = Guid.NewGuid();
        Guid scoreUnsubId = Guid.NewGuid();
        Guid scoreNoReplayId = Guid.NewGuid();
        Guid scoreMissingBeatmapLinkId = Guid.NewGuid();
        Guid scoreHashMismatchId = Guid.NewGuid();
        Guid scoreMissingReplayOnDiskId = Guid.NewGuid();
        Guid scoreTaikoId = Guid.NewGuid();
        Guid scoreDeletedId = Guid.NewGuid();

        // Build an authentic osu!lazer client.realm (schema version 53)
        var buildConfig = new RealmConfiguration(_realmPath)
        {
            SchemaVersion = 53,
        };

        var prevSync = SynchronizationContext.Current;
        SynchronizationContext.SetSynchronizationContext(null);
        try
        {
        using (var realm = Realm.GetInstance(buildConfig))
        {
            realm.Write(() =>
            {
                var osuRuleset = realm.Add(new TestRulesetInfo { ShortName = "osu", OnlineID = 0, Name = "osu!" });
                var taikoRuleset = realm.Add(new TestRulesetInfo { ShortName = "taiko", OnlineID = 1, Name = "osu!taiko" });

                var fDiffA = realm.Add(new TestRealmFile { Hash = osuDiffA.Sha256 });
                var fDiffB = realm.Add(new TestRealmFile { Hash = osuDiffB.Sha256 });
                var fUnsub = realm.Add(new TestRealmFile { Hash = osuUnsubmitted.Sha256 });
                var fRepA1 = realm.Add(new TestRealmFile { Hash = replayA1.Sha256 });
                var fRepA2 = realm.Add(new TestRealmFile { Hash = replayA2.Sha256 });
                var fRepB1 = realm.Add(new TestRealmFile { Hash = replayB1.Sha256 });
                var fRepUnsub = realm.Add(new TestRealmFile { Hash = replayUnsub.Sha256 });
                string missingDiskReplayHash = new string('a', 64);
                var fMissingDiskReplay = realm.Add(new TestRealmFile { Hash = missingDiskReplayHash });

                var meta1 = realm.Add(new TestBeatmapMetadata { Title = "Harumachi Clover", Artist = "Will Stetson" });
                var meta2 = realm.Add(new TestBeatmapMetadata { Title = "Local Practice", Artist = "Mapper" });

                var set1 = realm.Add(new TestBeatmapSetInfo { OnlineID = 842412, Hash = "set1hash" });
                set1.Files.Add(new RealmNamedFileUsage { File = fDiffA, Filename = "Harumachi Clover (Insane).osu" });
                set1.Files.Add(new RealmNamedFileUsage { File = fDiffB, Filename = "Harumachi Clover (Extra).osu" });

                var diffA = realm.Add(new TestBeatmapInfo
                {
                    DifficultyName = "Insane",
                    Ruleset = osuRuleset,
                    Metadata = meta1,
                    BeatmapSet = set1,
                    OnlineID = 1762730,
                    BPM = 175.0,
                    StarRating = 4.62,
                    Hash = osuDiffA.Sha256,
                    MD5Hash = osuDiffA.Md5,
                    Difficulty = new TestBeatmapDifficulty { CircleSize = 4.2f, ApproachRate = 9.0f, OverallDifficulty = 8.0f, DrainRate = 5.5f },
                });

                var diffB = realm.Add(new TestBeatmapInfo
                {
                    DifficultyName = "Extra",
                    Ruleset = osuRuleset,
                    Metadata = meta1,
                    BeatmapSet = set1,
                    OnlineID = 1762731,
                    BPM = 175.0,
                    StarRating = 5.88,
                    Hash = osuDiffB.Sha256,
                    MD5Hash = osuDiffB.Md5,
                    Difficulty = new TestBeatmapDifficulty { CircleSize = 4.5f, ApproachRate = 9.3f, OverallDifficulty = 8.5f, DrainRate = 6.0f },
                });

                set1.Beatmaps.Add(diffA);
                set1.Beatmaps.Add(diffB);

                var set2 = realm.Add(new TestBeatmapSetInfo { OnlineID = -1, Hash = "set2hash" });
                set2.Files.Add(new RealmNamedFileUsage { File = fUnsub, Filename = "Local Practice (Jump).osu" });
                var diffUnsub = realm.Add(new TestBeatmapInfo
                {
                    DifficultyName = "Jump",
                    Ruleset = osuRuleset,
                    Metadata = meta2,
                    BeatmapSet = set2,
                    OnlineID = -1,
                    BPM = 190.0,
                    StarRating = -1, // uncalculated
                    Hash = osuUnsubmitted.Sha256,
                    MD5Hash = osuUnsubmitted.Md5,
                });
                set2.Beatmaps.Add(diffUnsub);

                // 1) Score A1 on diffA (lazer_osr + custom DT speed_change)
                var sA1 = realm.Add(new TestScoreInfo
                {
                    ID = scoreA1Id,
                    BeatmapInfo = diffA,
                    BeatmapHash = diffA.Hash,
                    ClientVersion = "2026.1127.0",
                    Ruleset = osuRuleset,
                    Accuracy = 0.9642,
                    MaxCombo = 123,
                    Date = new DateTimeOffset(2026, 12, 1, 10, 0, 0, TimeSpan.Zero),
                    RealmUser = new RealmUser { Username = "Alice", OnlineID = 100 },
                    ModsJson = """[{"acronym":"DT","settings":{"speed_change":1.25}},{"acronym":"HD"}]""",
                    StatisticsJson = """{"Great":100,"Ok":5,"Miss":2}""",
                });
                sA1.Files.Add(new RealmNamedFileUsage { File = fRepA1, Filename = $"{replayA1.Sha256}.osr" });

                // 2) Score A2 on SAME diffA (legacy_osr, distinct replay file)
                var sA2 = realm.Add(new TestScoreInfo
                {
                    ID = scoreA2Id,
                    BeatmapInfo = diffA,
                    BeatmapHash = diffA.Hash,
                    ClientVersion = "",
                    Ruleset = osuRuleset,
                    Accuracy = 0.985,
                    MaxCombo = 150,
                    Date = new DateTimeOffset(2026, 12, 2, 10, 0, 0, TimeSpan.Zero),
                    RealmUser = new RealmUser { Username = "Alice", OnlineID = 100 },
                    IsLegacyScore = true,
                    StatisticsJson = """{"great":140,"miss":0}""",
                });
                sA2.Files.Add(new RealmNamedFileUsage { File = fRepA2, Filename = $"{replayA2.Sha256}.osr" });

                // 3) Score B1 on SAME song different difficulty (diffB)
                var sB1 = realm.Add(new TestScoreInfo
                {
                    ID = scoreB1Id,
                    BeatmapInfo = diffB,
                    BeatmapHash = diffB.Hash,
                    ClientVersion = "2026.1127.0",
                    Ruleset = osuRuleset,
                    Accuracy = 0.931,
                    MaxCombo = 88,
                    Date = new DateTimeOffset(2026, 12, 3, 10, 0, 0, TimeSpan.Zero),
                    RealmUser = new RealmUser { Username = "Alice", OnlineID = 100 },
                });
                sB1.Files.Add(new RealmNamedFileUsage { File = fRepB1, Filename = $"{replayB1.Sha256}.osr" });

                // 4) Unsubmitted map with uncalculated StarRating (-1) and unknown replay header
                var sUnsub = realm.Add(new TestScoreInfo
                {
                    ID = scoreUnsubId,
                    BeatmapInfo = diffUnsub,
                    BeatmapHash = diffUnsub.Hash,
                    ClientVersion = "2026.1127.0",
                    Ruleset = osuRuleset,
                    Accuracy = 0.91,
                    MaxCombo = 50,
                    Date = new DateTimeOffset(2026, 12, 4, 10, 0, 0, TimeSpan.Zero),
                    RealmUser = new RealmUser { Username = "Bob", OnlineID = 200 },
                });
                sUnsub.Files.Add(new RealmNamedFileUsage { File = fRepUnsub, Filename = $"{replayUnsub.Sha256}.osr" });

                // 5) Rejected: Score with NO replay attached
                realm.Add(new TestScoreInfo
                {
                    ID = scoreNoReplayId,
                    BeatmapInfo = diffA,
                    BeatmapHash = diffA.Hash,
                    Ruleset = osuRuleset,
                    Accuracy = 0.99,
                    MaxCombo = 200,
                    RealmUser = new RealmUser { Username = "Alice" },
                });

                // 6) Rejected: Score with BeatmapInfo == null
                realm.Add(new TestScoreInfo
                {
                    ID = scoreMissingBeatmapLinkId,
                    BeatmapInfo = null,
                    BeatmapHash = new string('b', 64),
                    Ruleset = osuRuleset,
                    Accuracy = 0.95,
                    RealmUser = new RealmUser { Username = "Alice" },
                });

                // 7) Rejected: Score with BeatmapHash mismatch
                var sMismatch = realm.Add(new TestScoreInfo
                {
                    ID = scoreHashMismatchId,
                    BeatmapInfo = diffA,
                    BeatmapHash = new string('c', 64),
                    Ruleset = osuRuleset,
                    Accuracy = 0.95,
                    RealmUser = new RealmUser { Username = "Alice" },
                });
                sMismatch.Files.Add(new RealmNamedFileUsage { File = fRepA1, Filename = $"{replayA1.Sha256}.osr" });

                // 8) Rejected: Replay file missing on disk
                var sMissingDisk = realm.Add(new TestScoreInfo
                {
                    ID = scoreMissingReplayOnDiskId,
                    BeatmapInfo = diffA,
                    BeatmapHash = diffA.Hash,
                    Ruleset = osuRuleset,
                    Accuracy = 0.94,
                    RealmUser = new RealmUser { Username = "Alice" },
                });
                sMissingDisk.Files.Add(new RealmNamedFileUsage { File = fMissingDiskReplay, Filename = $"{missingDiskReplayHash}.osr" });

                // 9) Non-standard (taiko) -> skipped
                realm.Add(new TestScoreInfo
                {
                    ID = scoreTaikoId,
                    Ruleset = taikoRuleset,
                    Accuracy = 0.97,
                });

                // 10) DeletePending -> skipped
                realm.Add(new TestScoreInfo
                {
                    ID = scoreDeletedId,
                    BeatmapInfo = diffA,
                    BeatmapHash = diffA.Hash,
                    Ruleset = osuRuleset,
                    DeletePending = true,
                    Accuracy = 0.99,
                });
            });
        }
        }
        finally
        {
            SynchronizationContext.SetSynchronizationContext(prevSync);
        }

        // Remove sidecar files created by test DB generator so we can prove LazerReader creates ZERO files in _dataDir.
        foreach (string entry in Directory.GetFileSystemEntries(_dataDir))
        {
            string name = Path.GetFileName(entry);
            if (name != "client.realm" && name != "files")
            {
                if (Directory.Exists(entry)) Directory.Delete(entry, true);
                else File.Delete(entry);
            }
        }

        string realmShaBefore = ComputeFileSha256(_realmPath);
        DateTime realmMtimeBefore = File.GetLastWriteTimeUtc(_realmPath);
        string[] entriesBefore = Directory.GetFileSystemEntries(_dataDir).OrderBy(x => x).ToArray();

        // Act: locate + inspect schema + scan scores using LazerReader (read-only dynamic temp snapshot)
        var location = LazerLocator.Locate(_dataDir);
        var reader = new LazerReader();
        var schema = reader.InspectSchema(location);
        var scan = reader.ScanScores(location);

        // Assert: original client.realm and dataDir are completely untouched!
        Assert.Equal(realmShaBefore, ComputeFileSha256(_realmPath));
        Assert.Equal(realmMtimeBefore, File.GetLastWriteTimeUtc(_realmPath));
        Assert.Equal(entriesBefore, Directory.GetFileSystemEntries(_dataDir).OrderBy(x => x).ToArray());

        // Assert schema inspection
        Assert.Empty(schema.MissingRequiredTables);
        Assert.Equal(10, schema.ScoreCount);
        Assert.Equal(3, schema.BeatmapCount);
        Assert.Equal(2, schema.BeatmapSetCount);

        // Assert scan totals
        Assert.Equal(10, scan.TotalScoresScanned);
        Assert.Equal(1, scan.DeletePendingSkipped);
        Assert.Equal(1, scan.NonStandardSkipped);
        Assert.Equal(8, scan.StandardScoresScanned);
        Assert.Equal(4, scan.ValidScores.Count);
        Assert.Equal(4, scan.RejectedScores.Count);
        Assert.Equal("2026.1127.0", scan.DetectedLazerVersion);

        // Assert 1-to-1 path mapping: same song different difficulties (diffA vs diffB)
        var recA1 = Assert.Single(scan.ValidScores, s => s.ScoreId == scoreA1Id.ToString("D"));
        var recA2 = Assert.Single(scan.ValidScores, s => s.ScoreId == scoreA2Id.ToString("D"));
        var recB1 = Assert.Single(scan.ValidScores, s => s.ScoreId == scoreB1Id.ToString("D"));
        var recUnsub = Assert.Single(scan.ValidScores, s => s.ScoreId == scoreUnsubId.ToString("D"));

        // Same beatmap diffA -> identical beatmap path, distinct replay paths!
        Assert.Equal(osuDiffA.FullPath, recA1.BeatmapPath);
        Assert.Equal(osuDiffA.FullPath, recA2.BeatmapPath);
        Assert.Equal(osuDiffA.Sha256, recA1.BeatmapHash);
        Assert.Equal(osuDiffA.Md5, recA1.BeatmapMd5);
        Assert.NotEqual(recA1.BeatmapHash, recA1.BeatmapMd5);

        Assert.Equal(replayA1.FullPath, recA1.ReplayPath);
        Assert.Equal(replayA2.FullPath, recA2.ReplayPath);
        Assert.NotEqual(recA1.ReplayPath, recA2.ReplayPath);
        Assert.Equal("lazer_osr", recA1.ReplayFormat);
        Assert.Equal("legacy_osr", recA2.ReplayFormat);

        // Same song ("Harumachi Clover"), different difficulty ("Extra") -> distinct beatmap path!
        Assert.Equal(osuDiffB.FullPath, recB1.BeatmapPath);
        Assert.NotEqual(recA1.BeatmapPath, recB1.BeatmapPath);
        Assert.Equal("Extra", recB1.Difficulty);
        Assert.Equal(1762731, recB1.BeatmapId);
        Assert.Equal(842412, recB1.BeatmapSetId);
        Assert.Equal(replayB1.FullPath, recB1.ReplayPath);

        // Check mods (with custom speed_change preserved), miss count, difficulty stats, and stars
        Assert.Equal(2, recA1.Mods.Count);
        Assert.Equal("DT", recA1.Mods[0].Acronym);
        Assert.NotNull(recA1.Mods[0].Settings);
        Assert.Equal(1.25, recA1.Mods[0].Settings!["speed_change"].GetDouble(), precision: 6);
        Assert.Equal("HD", recA1.Mods[1].Acronym);
        Assert.Equal(2, recA1.Miss);
        Assert.Equal(0, recA2.Miss);
        Assert.Equal(4.62, recA1.Stars!.Value, precision: 6);
        Assert.Equal(LazerReader.BaseStandardStarsSource, recA1.StarsSource);
        Assert.Equal(4.2, recA1.Cs!.Value, precision: 2);
        Assert.Equal(9.0, recA1.Ar!.Value, precision: 2);

        // Unsubmitted beatmap: null OnlineIDs, null Stars, unknown replay format
        Assert.Null(recUnsub.BeatmapId);
        Assert.Null(recUnsub.BeatmapSetId);
        Assert.Null(recUnsub.Stars);
        Assert.Null(recUnsub.StarsSource);
        Assert.Equal("unknown", recUnsub.ReplayFormat);
        Assert.Equal(osuUnsubmitted.FullPath, recUnsub.BeatmapPath);

        // Assert exact rejection reasons
        Assert.Equal("no_replay_file", Assert.Single(scan.RejectedScores, r => r.ScoreId == scoreNoReplayId.ToString("D")).Reason);
        Assert.Equal("missing_beatmap_link", Assert.Single(scan.RejectedScores, r => r.ScoreId == scoreMissingBeatmapLinkId.ToString("D")).Reason);
        Assert.Equal("beatmap_hash_mismatch", Assert.Single(scan.RejectedScores, r => r.ScoreId == scoreHashMismatchId.ToString("D")).Reason);
        Assert.Equal("replay_file_missing", Assert.Single(scan.RejectedScores, r => r.ScoreId == scoreMissingReplayOnDiskId.ToString("D")).Reason);
    }

    [Fact]
    public void ScanScores_RejectsAmbiguousReplaysNonOsrEntriesAndDeletedBeatmapSets()
    {
        var osuFile = WriteStoreFile(Encoding.UTF8.GetBytes("osu file format v14\n[Metadata]\nTitle:EdgeCase\nVersion:Hard\n"));
        var rep1 = WriteStoreFile(MakeOsrBytes(0, 30000019, "rep1"));
        var rep2 = WriteStoreFile(MakeOsrBytes(0, 30000019, "rep2"));
        var txtFile = WriteStoreFile(Encoding.UTF8.GetBytes("not-a-replay"));

        Guid sAmbiguousId = Guid.NewGuid();
        Guid sNonOsrId = Guid.NewGuid();
        Guid sDeletedSetId = Guid.NewGuid();
        Guid sMissingMapDiskId = Guid.NewGuid();
        string missingMapHash = new string('d', 64);

        var prevSync = SynchronizationContext.Current;
        SynchronizationContext.SetSynchronizationContext(null);
        try
        {
            using var realm = Realm.GetInstance(new RealmConfiguration(_realmPath) { SchemaVersion = 53 });
            realm.Write(() =>
            {
                var osuRuleset = realm.Add(new TestRulesetInfo { ShortName = "osu", OnlineID = 0, Name = "osu!" });
                var fOsu = realm.Add(new TestRealmFile { Hash = osuFile.Sha256 });
                var fMissingOsu = realm.Add(new TestRealmFile { Hash = missingMapHash });
                var fRep1 = realm.Add(new TestRealmFile { Hash = rep1.Sha256 });
                var fRep2 = realm.Add(new TestRealmFile { Hash = rep2.Sha256 });
                var fTxt = realm.Add(new TestRealmFile { Hash = txtFile.Sha256 });
                var meta = realm.Add(new TestBeatmapMetadata { Title = "EdgeCase" });

                var setOk = realm.Add(new TestBeatmapSetInfo { OnlineID = 10 });
                setOk.Files.Add(new RealmNamedFileUsage { File = fOsu, Filename = "EdgeCase (Hard).osu" });
                setOk.Files.Add(new RealmNamedFileUsage { File = fMissingOsu, Filename = "EdgeCase (Missing).osu" });

                var bmOk = realm.Add(new TestBeatmapInfo
                {
                    DifficultyName = "Hard",
                    Ruleset = osuRuleset,
                    Metadata = meta,
                    BeatmapSet = setOk,
                    Hash = osuFile.Sha256,
                    MD5Hash = osuFile.Md5,
                    StarRating = 3.5,
                });

                var bmMissingDisk = realm.Add(new TestBeatmapInfo
                {
                    DifficultyName = "Missing",
                    Ruleset = osuRuleset,
                    Metadata = meta,
                    BeatmapSet = setOk,
                    Hash = missingMapHash,
                    MD5Hash = new string('e', 32),
                    StarRating = 3.5,
                });

                var setDeleted = realm.Add(new TestBeatmapSetInfo { OnlineID = 11, DeletePending = true });
                setDeleted.Files.Add(new RealmNamedFileUsage { File = fOsu, Filename = "EdgeCase (Hard).osu" });
                var bmDeletedSet = realm.Add(new TestBeatmapInfo
                {
                    DifficultyName = "DeletedSet",
                    Ruleset = osuRuleset,
                    Metadata = meta,
                    BeatmapSet = setDeleted,
                    Hash = osuFile.Sha256,
                    MD5Hash = osuFile.Md5,
                });

                var sAmb = realm.Add(new TestScoreInfo
                {
                    ID = sAmbiguousId,
                    BeatmapInfo = bmOk,
                    BeatmapHash = bmOk.Hash,
                    Ruleset = osuRuleset,
                    Accuracy = 0.95,
                });
                sAmb.Files.Add(new RealmNamedFileUsage { File = fRep1, Filename = "a.osr" });
                sAmb.Files.Add(new RealmNamedFileUsage { File = fRep2, Filename = "b.osr" });

                var sNonOsr = realm.Add(new TestScoreInfo
                {
                    ID = sNonOsrId,
                    BeatmapInfo = bmOk,
                    BeatmapHash = bmOk.Hash,
                    Ruleset = osuRuleset,
                    Accuracy = 0.95,
                });
                sNonOsr.Files.Add(new RealmNamedFileUsage { File = fTxt, Filename = "replay.bin" });

                var sDelSet = realm.Add(new TestScoreInfo
                {
                    ID = sDeletedSetId,
                    BeatmapInfo = bmDeletedSet,
                    BeatmapHash = bmDeletedSet.Hash,
                    Ruleset = osuRuleset,
                    Accuracy = 0.95,
                });
                sDelSet.Files.Add(new RealmNamedFileUsage { File = fRep1, Filename = "a.osr" });

                var sMissMap = realm.Add(new TestScoreInfo
                {
                    ID = sMissingMapDiskId,
                    BeatmapInfo = bmMissingDisk,
                    BeatmapHash = bmMissingDisk.Hash,
                    Ruleset = osuRuleset,
                    Accuracy = 0.95,
                });
                sMissMap.Files.Add(new RealmNamedFileUsage { File = fRep1, Filename = "a.osr" });
            });
        }
        finally
        {
            SynchronizationContext.SetSynchronizationContext(prevSync);
        }

        var location = LazerLocator.Locate(_dataDir);
        var scan = new LazerReader().ScanScores(location);

        Assert.Empty(scan.ValidScores);
        Assert.Equal(4, scan.RejectedScores.Count);
        Assert.Equal("ambiguous_replay_files", Assert.Single(scan.RejectedScores, r => r.ScoreId == sAmbiguousId.ToString("D")).Reason);
        Assert.Equal("no_osr_replay_entry", Assert.Single(scan.RejectedScores, r => r.ScoreId == sNonOsrId.ToString("D")).Reason);
        Assert.Equal("beatmap_set_delete_pending", Assert.Single(scan.RejectedScores, r => r.ScoreId == sDeletedSetId.ToString("D")).Reason);
        Assert.Equal("beatmap_file_missing", Assert.Single(scan.RejectedScores, r => r.ScoreId == sMissingMapDiskId.ToString("D")).Reason);
    }

    [Fact]
    public void ScanScores_ThrowsClearErrorOnIncompatibleSchema()
    {
        var prevSync = SynchronizationContext.Current;
        SynchronizationContext.SetSynchronizationContext(null);
        try
        {
            using var realm = Realm.GetInstance(new RealmConfiguration(_realmPath)
            {
                Schema = Array.Empty<Type>(),
            });
        }
        finally
        {
            SynchronizationContext.SetSynchronizationContext(prevSync);
        }

        var location = LazerLocator.Locate(_dataDir);
        var ex = Assert.Throws<InvalidOperationException>(() => new LazerReader().ScanScores(location));
        Assert.Contains("Missing required table(s)", ex.Message);
        Assert.Contains("Score", ex.Message);
    }
}
