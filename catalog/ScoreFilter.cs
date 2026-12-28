using System.Globalization;

namespace LazerCatalog;

/// <summary>
/// Supported sort keys for score selection and export ordering.
/// </summary>
public enum ScoreSortBy
{
    Date,
    Acc,
    Stars,
    Length,
    Combo,
    Miss,
}

/// <summary>
/// Sort direction.
/// </summary>
public enum SortDirection
{
    Desc,
    Asc,
}

/// <summary>
/// Per-star-bucket statistics when --star-bucket is enabled.
/// </summary>
public sealed record StarBucketStats(
    double LowerInclusive,
    double UpperExclusive,
    int MatchedBeforeBucketLimit,
    int KeptAfterBucketLimit)
{
    public string Label =>
        $"[{LowerInclusive.ToString("F2", CultureInfo.InvariantCulture)}, {UpperExclusive.ToString("F2", CultureInfo.InvariantCulture)})";
}

/// <summary>
/// Shared score filtering, sorting, bucketing, and limit criteria used by stats, list, and export.
/// All range bounds are inclusive and compared using unrounded double values.
/// </summary>
public sealed record ScoreFilterOptions(
    double? MinStars = null,
    double? MaxStars = null,
    double? MinAccPercent = null,
    double? MaxAccPercent = null,
    double? MinLengthSeconds = null,
    double? MaxLengthSeconds = null,
    ScoreSortBy SortBy = ScoreSortBy.Date,
    SortDirection? SortOrder = null,
    int? Limit = null,
    double? StarBucketStep = null,
    int? PerBucketLimit = null)
{
    public bool HasStarFilter => MinStars.HasValue || MaxStars.HasValue;
    public bool HasAccuracyFilter => MinAccPercent.HasValue || MaxAccPercent.HasValue;
    public bool HasLengthFilter => MinLengthSeconds.HasValue || MaxLengthSeconds.HasValue;
    public bool RequiresStars => HasStarFilter || StarBucketStep.HasValue;

    public SortDirection EffectiveSortOrder =>
        SortOrder ?? (SortBy == ScoreSortBy.Miss ? SortDirection.Asc : SortDirection.Desc);

    public void Validate()
    {
        if (MinStars.HasValue && (!double.IsFinite(MinStars.Value) || MinStars.Value < 0))
            throw new ArgumentException($"--min-stars must be a non-negative finite number, got '{MinStars.Value.ToString(CultureInfo.InvariantCulture)}'.");

        if (MaxStars.HasValue && (!double.IsFinite(MaxStars.Value) || MaxStars.Value < 0))
            throw new ArgumentException($"--max-stars must be a non-negative finite number, got '{MaxStars.Value.ToString(CultureInfo.InvariantCulture)}'.");

        if (MinStars.HasValue && MaxStars.HasValue && MinStars.Value > MaxStars.Value)
            throw new ArgumentException($"--min-stars ({MinStars.Value.ToString(CultureInfo.InvariantCulture)}) cannot be greater than --max-stars ({MaxStars.Value.ToString(CultureInfo.InvariantCulture)}).");

        if (MinAccPercent.HasValue && (!double.IsFinite(MinAccPercent.Value) || MinAccPercent.Value < 0 || MinAccPercent.Value > 100))
            throw new ArgumentException($"--min-acc must be within [0, 100], got '{MinAccPercent.Value.ToString(CultureInfo.InvariantCulture)}'.");

        if (MaxAccPercent.HasValue && (!double.IsFinite(MaxAccPercent.Value) || MaxAccPercent.Value < 0 || MaxAccPercent.Value > 100))
            throw new ArgumentException($"--max-acc must be within [0, 100], got '{MaxAccPercent.Value.ToString(CultureInfo.InvariantCulture)}'.");

        if (MinAccPercent.HasValue && MaxAccPercent.HasValue && MinAccPercent.Value > MaxAccPercent.Value)
            throw new ArgumentException($"--min-acc ({MinAccPercent.Value.ToString(CultureInfo.InvariantCulture)}) cannot be greater than --max-acc ({MaxAccPercent.Value.ToString(CultureInfo.InvariantCulture)}).");

        if (MinLengthSeconds.HasValue && (!double.IsFinite(MinLengthSeconds.Value) || MinLengthSeconds.Value < 0))
            throw new ArgumentException($"--min-length must be a non-negative finite number (seconds), got '{MinLengthSeconds.Value.ToString(CultureInfo.InvariantCulture)}'.");

        if (MaxLengthSeconds.HasValue && (!double.IsFinite(MaxLengthSeconds.Value) || MaxLengthSeconds.Value < 0))
            throw new ArgumentException($"--max-length must be a non-negative finite number (seconds), got '{MaxLengthSeconds.Value.ToString(CultureInfo.InvariantCulture)}'.");

        if (MinLengthSeconds.HasValue && MaxLengthSeconds.HasValue && MinLengthSeconds.Value > MaxLengthSeconds.Value)
            throw new ArgumentException($"--min-length ({MinLengthSeconds.Value.ToString(CultureInfo.InvariantCulture)}s) cannot be greater than --max-length ({MaxLengthSeconds.Value.ToString(CultureInfo.InvariantCulture)}s).");

        if (Limit.HasValue && Limit.Value <= 0)
            throw new ArgumentException($"--limit must be a positive integer, got '{Limit.Value}'.");

        if (StarBucketStep.HasValue && (!double.IsFinite(StarBucketStep.Value) || StarBucketStep.Value <= 0))
            throw new ArgumentException($"--star-bucket must be a positive finite number (e.g. 0.5), got '{StarBucketStep.Value.ToString(CultureInfo.InvariantCulture)}'.");

        if (PerBucketLimit.HasValue && PerBucketLimit.Value <= 0)
            throw new ArgumentException($"--per-bucket-limit must be a positive integer, got '{PerBucketLimit.Value}'.");

        if (PerBucketLimit.HasValue && !StarBucketStep.HasValue)
            throw new ArgumentException("--per-bucket-limit requires --star-bucket (e.g. --star-bucket 0.5 --per-bucket-limit 2000).");
    }

    public string Describe()
    {
        var parts = new List<string>();
        if (HasStarFilter)
            parts.Add($"stars=[{FormatBound(MinStars)}, {FormatBound(MaxStars)}]");
        if (HasAccuracyFilter)
            parts.Add($"acc=[{FormatBound(MinAccPercent)}%, {FormatBound(MaxAccPercent)}%]");
        if (HasLengthFilter)
            parts.Add($"length=[{FormatBound(MinLengthSeconds)}s, {FormatBound(MaxLengthSeconds)}s]");

        parts.Add($"sort={SortBy.ToString().ToLowerInvariant()}:{EffectiveSortOrder.ToString().ToLowerInvariant()}");

        if (StarBucketStep.HasValue)
        {
            string stepStr = StarBucketStep.Value.ToString("G", CultureInfo.InvariantCulture);
            parts.Add(PerBucketLimit.HasValue
                ? $"star_bucket={stepStr}* (max {PerBucketLimit.Value}/bucket)"
                : $"star_bucket={stepStr}*");
        }

        if (Limit.HasValue)
            parts.Add($"limit={Limit.Value}");

        return string.Join(", ", parts);
    }

    private static string FormatBound(double? v)
        => v.HasValue ? v.Value.ToString("G", CultureInfo.InvariantCulture) : "∞";
}

/// <summary>
/// Reconcilable filtering, bucketing, and limit result:
///   InputValidCount == MatchedBeforeLimit + TotalExcludedByRangeFilters
///   MatchedBeforeLimit == MatchedScores.Count + ExcludedByBucketLimit + ExcludedByLimit
/// </summary>
public sealed record ScoreFilterResult(
    ScoreFilterOptions Options,
    int InputValidCount,
    IReadOnlyList<CatalogScoreRecord> MatchedScores,
    int ExcludedMissingStars,
    int ExcludedByStars,
    int ExcludedByAccuracy,
    int ExcludedMissingLength,
    int ExcludedByLength,
    int ExcludedByBucketLimit,
    int ExcludedByLimit,
    IReadOnlyList<StarBucketStats> StarBuckets)
{
    public int TotalExcludedByRangeFilters =>
        ExcludedMissingStars +
        ExcludedByStars +
        ExcludedByAccuracy +
        ExcludedMissingLength +
        ExcludedByLength;

    public int MatchedBeforeLimit => InputValidCount - TotalExcludedByRangeFilters;

    public int TotalExcluded => TotalExcludedByRangeFilters + ExcludedByBucketLimit + ExcludedByLimit;
}

/// <summary>
/// Applies inclusive unrounded star rating, accuracy, and beatmap length thresholds,
/// deterministic sorting, optional per-star-bucket capping, and global limit capping.
/// </summary>
public sealed class ScoreFilter
{
    public static ScoreSortBy ParseSortBy(string raw) => raw.Trim().ToLowerInvariant() switch
    {
        "date" or "played_at" or "time" => ScoreSortBy.Date,
        "acc" or "accuracy" => ScoreSortBy.Acc,
        "stars" or "star" or "sr" => ScoreSortBy.Stars,
        "length" or "len" or "duration" => ScoreSortBy.Length,
        "combo" or "max_combo" => ScoreSortBy.Combo,
        "miss" or "misses" => ScoreSortBy.Miss,
        _ => throw new ArgumentException($"Unsupported --sort value '{raw}'. Supported: date, acc, stars, length, combo, miss."),
    };

    public static SortDirection ParseSortDirection(string raw) => raw.Trim().ToLowerInvariant() switch
    {
        "desc" or "descending" => SortDirection.Desc,
        "asc" or "ascending" => SortDirection.Asc,
        _ => throw new ArgumentException($"Unsupported --order value '{raw}'. Supported: desc, asc."),
    };

    public ScoreFilterResult Apply(
        IReadOnlyList<CatalogScoreRecord> validScores,
        ScoreFilterOptions options)
    {
        options.Validate();

        double? minAccRatio = options.MinAccPercent.HasValue ? options.MinAccPercent.Value / 100.0 : null;
        double? maxAccRatio = options.MaxAccPercent.HasValue ? options.MaxAccPercent.Value / 100.0 : null;
        double? minLengthMs = options.MinLengthSeconds.HasValue ? options.MinLengthSeconds.Value * 1000.0 : null;
        double? maxLengthMs = options.MaxLengthSeconds.HasValue ? options.MaxLengthSeconds.Value * 1000.0 : null;

        var matched = new List<CatalogScoreRecord>(validScores.Count);
        int excludedMissingStars = 0;
        int excludedByStars = 0;
        int excludedByAccuracy = 0;
        int excludedMissingLength = 0;
        int excludedByLength = 0;

        foreach (var score in validScores)
        {
            // 1. Star rating (base Standard stars; missing stars excluded when star filter or star bucketing is enabled)
            if (options.RequiresStars)
            {
                if (!score.Stars.HasValue)
                {
                    excludedMissingStars++;
                    continue;
                }

                if ((options.MinStars.HasValue && score.Stars.Value < options.MinStars.Value) ||
                    (options.MaxStars.HasValue && score.Stars.Value > options.MaxStars.Value))
                {
                    excludedByStars++;
                    continue;
                }
            }

            // 2. Accuracy (unrounded ratio [0, 1] compared against CLI percent / 100)
            if (options.HasAccuracyFilter)
            {
                if ((minAccRatio.HasValue && score.Accuracy < minAccRatio.Value) ||
                    (maxAccRatio.HasValue && score.Accuracy > maxAccRatio.Value))
                {
                    excludedByAccuracy++;
                    continue;
                }
            }

            // 3. Beatmap length (milliseconds in Realm compared against CLI seconds * 1000)
            if (options.HasLengthFilter)
            {
                if (!score.LengthMs.HasValue)
                {
                    excludedMissingLength++;
                    continue;
                }

                if ((minLengthMs.HasValue && score.LengthMs.Value < minLengthMs.Value) ||
                    (maxLengthMs.HasValue && score.LengthMs.Value > maxLengthMs.Value))
                {
                    excludedByLength++;
                    continue;
                }
            }

            matched.Add(score);
        }

        var comparer = BuildComparer(options.SortBy, options.EffectiveSortOrder);

        int excludedByBucketLimit = 0;
        var bucketStats = new List<StarBucketStats>();
        List<CatalogScoreRecord> selected;

        if (options.StarBucketStep.HasValue)
        {
            double step = options.StarBucketStep.Value;
            var grouped = matched
                .GroupBy(s => ComputeStarBucketIndex(s.Stars!.Value, step))
                .OrderBy(g => g.Key);

            selected = new List<CatalogScoreRecord>(matched.Count);
            foreach (var group in grouped)
            {
                var bucketList = group.ToList();
                bucketList.Sort(comparer);

                int beforeCount = bucketList.Count;
                int keepCount = options.PerBucketLimit.HasValue
                    ? Math.Min(options.PerBucketLimit.Value, beforeCount)
                    : beforeCount;

                excludedByBucketLimit += beforeCount - keepCount;
                selected.AddRange(bucketList.Take(keepCount));

                double lower = group.Key * step;
                double upper = (group.Key + 1) * step;
                bucketStats.Add(new StarBucketStats(lower, upper, beforeCount, keepCount));
            }
        }
        else
        {
            matched.Sort(comparer);
            selected = matched;
        }

        int excludedByLimit = 0;
        if (options.Limit.HasValue && selected.Count > options.Limit.Value)
        {
            excludedByLimit = selected.Count - options.Limit.Value;
            selected = selected.GetRange(0, options.Limit.Value);
        }

        return new ScoreFilterResult(
            Options: options,
            InputValidCount: validScores.Count,
            MatchedScores: selected,
            ExcludedMissingStars: excludedMissingStars,
            ExcludedByStars: excludedByStars,
            ExcludedByAccuracy: excludedByAccuracy,
            ExcludedMissingLength: excludedMissingLength,
            ExcludedByLength: excludedByLength,
            ExcludedByBucketLimit: excludedByBucketLimit,
            ExcludedByLimit: excludedByLimit,
            StarBuckets: bucketStats);
    }

    private static int ComputeStarBucketIndex(double stars, double step)
    {
        // Small epsilon avoids floating-point boundary drift (e.g. 3.0 / 0.5 or 0.3 / 0.1).
        return (int)Math.Floor((stars / step) + 1e-9);
    }

    private static Comparison<CatalogScoreRecord> BuildComparer(ScoreSortBy sortBy, SortDirection order)
    {
        int dir = order == SortDirection.Asc ? 1 : -1;

        return (a, b) =>
        {
            int primary = sortBy switch
            {
                ScoreSortBy.Date => dir * a.PlayedAt.CompareTo(b.PlayedAt),
                ScoreSortBy.Acc => dir * a.Accuracy.CompareTo(b.Accuracy),
                ScoreSortBy.Stars => CompareNullableDoubleNullsLast(a.Stars, b.Stars, dir),
                ScoreSortBy.Length => CompareNullableDoubleNullsLast(a.LengthMs, b.LengthMs, dir),
                ScoreSortBy.Combo => dir * a.Combo.CompareTo(b.Combo),
                ScoreSortBy.Miss => dir * a.Miss.CompareTo(b.Miss),
                _ => 0,
            };

            if (primary != 0)
                return primary;

            // Deterministic tie-breakers: newest played_at first, then score_id ascending.
            int dateTie = b.PlayedAt.CompareTo(a.PlayedAt);
            if (dateTie != 0)
                return dateTie;

            return string.Compare(a.ScoreId, b.ScoreId, StringComparison.Ordinal);
        };
    }

    private static int CompareNullableDoubleNullsLast(double? a, double? b, int dir)
    {
        if (a.HasValue && b.HasValue)
            return dir * a.Value.CompareTo(b.Value);
        if (a.HasValue)
            return -1; // non-null always comes before null
        if (b.HasValue)
            return 1;
        return 0;
    }
}
