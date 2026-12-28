using Realms;

namespace LazerCatalog.Tests;

// Exact ppy/osu Realm model schema mirror used ONLY to generate authentic test client.realm databases.

[MapTo("File")]
public class TestRealmFile : RealmObject
{
    [PrimaryKey]
    public string Hash { get; set; } = string.Empty;
}

public class RealmNamedFileUsage : EmbeddedObject
{
    public TestRealmFile File { get; set; } = null!;
    public string Filename { get; set; } = string.Empty;
}

public class RealmUser : EmbeddedObject
{
    public int OnlineID { get; set; } = 1;
    public string Username { get; set; } = string.Empty;

    [MapTo("CountryCode")]
    public string CountryString { get; set; } = "Unknown";
}

[MapTo("Ruleset")]
public class TestRulesetInfo : RealmObject
{
    [PrimaryKey]
    public string ShortName { get; set; } = string.Empty;

    [Indexed]
    public int OnlineID { get; set; } = -1;

    public string Name { get; set; } = string.Empty;
    public bool Available { get; set; } = true;
}

[MapTo("BeatmapDifficulty")]
public class TestBeatmapDifficulty : EmbeddedObject
{
    public float DrainRate { get; set; } = 5;
    public float CircleSize { get; set; } = 4;
    public float OverallDifficulty { get; set; } = 8;
    public float ApproachRate { get; set; } = 9;
    public double SliderMultiplier { get; set; } = 1.4;
    public double SliderTickRate { get; set; } = 1;
}

[MapTo("BeatmapMetadata")]
public class TestBeatmapMetadata : RealmObject
{
    public string Title { get; set; } = string.Empty;
    public string TitleUnicode { get; set; } = string.Empty;
    public string Artist { get; set; } = string.Empty;
    public string ArtistUnicode { get; set; } = string.Empty;
    public RealmUser Author { get; set; } = new();
}

[MapTo("BeatmapSet")]
public class TestBeatmapSetInfo : RealmObject
{
    [PrimaryKey]
    public Guid ID { get; set; } = Guid.NewGuid();

    [Indexed]
    public int OnlineID { get; set; } = -1;

    public DateTimeOffset DateAdded { get; set; } = DateTimeOffset.UtcNow;
    public IList<TestBeatmapInfo> Beatmaps { get; } = null!;
    public IList<RealmNamedFileUsage> Files { get; } = null!;
    public bool DeletePending { get; set; }
    public string Hash { get; set; } = string.Empty;
}

[MapTo("Beatmap")]
public class TestBeatmapInfo : RealmObject
{
    [PrimaryKey]
    public Guid ID { get; set; } = Guid.NewGuid();

    public string DifficultyName { get; set; } = string.Empty;
    public TestRulesetInfo Ruleset { get; set; } = null!;
    public TestBeatmapDifficulty Difficulty { get; set; } = new();
    public TestBeatmapMetadata Metadata { get; set; } = null!;
    public TestBeatmapSetInfo? BeatmapSet { get; set; }

    [Indexed]
    public int OnlineID { get; set; } = -1;

    public double Length { get; set; }
    public double BPM { get; set; }
    public string Hash { get; set; } = string.Empty;
    public double StarRating { get; set; } = -1;

    [Indexed]
    public string MD5Hash { get; set; } = string.Empty;
}

[MapTo("Score")]
public class TestScoreInfo : RealmObject
{
    [PrimaryKey]
    public Guid ID { get; set; } = Guid.NewGuid();

    public TestBeatmapInfo? BeatmapInfo { get; set; }
    public string ClientVersion { get; set; } = string.Empty;

    [Indexed]
    public string BeatmapHash { get; set; } = string.Empty;

    public TestRulesetInfo Ruleset { get; set; } = null!;
    public IList<RealmNamedFileUsage> Files { get; } = null!;
    public string Hash { get; set; } = string.Empty;
    public bool DeletePending { get; set; }
    public long TotalScore { get; set; }
    public int MaxCombo { get; set; }
    public double Accuracy { get; set; }
    public DateTimeOffset Date { get; set; } = DateTimeOffset.UtcNow;
    public bool IsLegacyScore { get; set; }

    [MapTo("User")]
    public RealmUser RealmUser { get; set; } = new();

    [MapTo("Mods")]
    public string ModsJson { get; set; } = string.Empty;

    [MapTo("Statistics")]
    public string StatisticsJson { get; set; } = string.Empty;
}
