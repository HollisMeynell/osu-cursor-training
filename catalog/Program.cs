using System.Globalization;
using System.Text;

namespace LazerCatalog;

internal static class Program
{
    private const string DefaultOutDir = "data/catalog";

    private static int Main(string[] args)
    {
        Console.OutputEncoding = Encoding.UTF8;

        if (args.Length == 0 || IsHelpFlag(args[0]))
        {
            PrintUsage();
            return 0;
        }

        string command = args[0].Trim().ToLowerInvariant();
        string[] rest = args[1..];

        try
        {
            return command switch
            {
                "locate" => RunLocate(rest),
                "inspect" => RunInspect(rest),
                "stats" => RunStats(rest),
                "list" => RunList(rest),
                "export" => RunExport(rest),
                _ => UnknownCommand(command),
            };
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"Error: {ex.Message}");
            return 1;
        }
    }

    private static int RunLocate(string[] args)
    {
        string? dataDir = null;

        for (int i = 0; i < args.Length; i++)
        {
            if (IsHelpFlag(args[i]))
            {
                PrintUsage();
                return 0;
            }
            if (args[i] == "--data-dir")
            {
                dataDir = RequireValue(args, ref i, "--data-dir");
            }
            else
            {
                throw new ArgumentException($"Unknown option for 'locate': {args[i]}");
            }
        }

        var location = LazerLocator.Locate(dataDir);
        PrintLocation(location);

        var reader = new LazerReader();
        var schema = reader.InspectSchema(location);
        Console.WriteLine();
        Console.WriteLine("Realm Inspection (read-only temp snapshot):");
        Console.WriteLine($"  Tables         : {schema.TableNames.Count}");
        Console.WriteLine($"  Scores         : {schema.ScoreCount}");
        Console.WriteLine($"  Beatmaps       : {schema.BeatmapCount}");
        Console.WriteLine($"  BeatmapSets    : {schema.BeatmapSetCount}");
        Console.WriteLine($"  Files          : {schema.FileCount}");
        if (schema.MissingRequiredTables.Count > 0)
        {
            Console.WriteLine($"  MISSING TABLES : {string.Join(", ", schema.MissingRequiredTables)}");
            return 2;
        }

        Console.WriteLine("  Status         : OK (all required osu!lazer Realm tables present)");
        return 0;
    }

    private static int RunInspect(string[] args)
    {
        string? dataDir = null;
        string? titleFilter = null;
        int limit = 20;
        bool showRejected = false;
        bool spotCheck = true;

        for (int i = 0; i < args.Length; i++)
        {
            if (IsHelpFlag(args[i]))
            {
                PrintUsage();
                return 0;
            }

            switch (args[i])
            {
                case "--data-dir":
                    dataDir = RequireValue(args, ref i, "--data-dir");
                    break;
                case "--title":
                    titleFilter = RequireValue(args, ref i, "--title");
                    break;
                case "--limit":
                    limit = ParseNonNegativeInt(RequireValue(args, ref i, "--limit"), "--limit");
                    break;
                case "--show-rejected":
                    showRejected = true;
                    break;
                case "--no-spot-check":
                    spotCheck = false;
                    break;
                default:
                    throw new ArgumentException($"Unknown option for 'inspect': {args[i]}");
            }
        }

        var location = LazerLocator.Locate(dataDir);
        PrintLocation(location);

        var scan = new LazerReader().ScanScores(location);
        PrintScanSummary(scan);

        IEnumerable<CatalogScoreRecord> filteredValid = scan.ValidScores;
        if (!string.IsNullOrWhiteSpace(titleFilter))
        {
            filteredValid = filteredValid.Where(s =>
                s.Title.Contains(titleFilter, StringComparison.OrdinalIgnoreCase) ||
                s.Difficulty.Contains(titleFilter, StringComparison.OrdinalIgnoreCase));
        }

        var validList = filteredValid
            .OrderByDescending(s => s.PlayedAt)
            .ThenBy(s => s.ScoreId, StringComparer.Ordinal)
            .ToList();

        if (spotCheck)
        {
            PrintSpotChecks(validList, scan.RejectedScores);
        }

        if (limit > 0)
        {
            Console.WriteLine();
            Console.WriteLine($"Sample Valid Scores (showing {Math.Min(limit, validList.Count)} of {validList.Count}):");
            foreach (var s in validList.Take(limit))
            {
                PrintScoreRow(s, showPaths: true);
            }
        }

        if (showRejected && scan.RejectedScores.Count > 0)
        {
            int rejectedToShow = limit > 0 ? Math.Min(limit, scan.RejectedScores.Count) : scan.RejectedScores.Count;
            Console.WriteLine();
            Console.WriteLine($"Rejected Standard Scores (showing {rejectedToShow} of {scan.RejectedScores.Count}):");
            foreach (var r in scan.RejectedScores.Take(rejectedToShow))
            {
                string mapInfo = !string.IsNullOrWhiteSpace(r.Title)
                    ? $"{r.Title} [{r.Difficulty}]"
                    : $"(beatmap_hash={r.BeatmapHash ?? "null"})";
                Console.WriteLine($"  [{r.ScoreId}] reason={r.Reason} | {mapInfo}");
                if (!string.IsNullOrWhiteSpace(r.Detail))
                    Console.WriteLine($"      detail: {r.Detail}");
            }
        }

        return 0;
    }

    private static int RunStats(string[] args)
    {
        if (args.Any(IsHelpFlag))
        {
            PrintUsage();
            return 0;
        }

        var parsed = ParseSharedFilterArgs("stats", args, allowOut: false, allowTitle: false, allowShowPaths: false, allowShowCount: false);
        var (scan, filtered) = ScanAndFilter(parsed.DataDir, parsed.FilterOptions);

        PrintLocation(scan.Location);
        PrintScanSummary(scan);
        PrintFilterSummary(filtered);
        PrintStarBuckets(filtered.StarBuckets);
        PrintMatchedBreakdown(filtered.MatchedScores);
        return 0;
    }

    private static int RunList(string[] args)
    {
        if (args.Any(IsHelpFlag))
        {
            PrintUsage();
            return 0;
        }

        var parsed = ParseSharedFilterArgs("list", args, allowOut: false, allowTitle: true, allowShowPaths: true, allowShowCount: true);
        var (scan, filtered) = ScanAndFilter(parsed.DataDir, parsed.FilterOptions);

        PrintLocation(scan.Location);
        PrintScanSummary(scan);
        PrintFilterSummary(filtered);
        PrintStarBuckets(filtered.StarBuckets);

        IEnumerable<CatalogScoreRecord> display = filtered.MatchedScores;
        if (!string.IsNullOrWhiteSpace(parsed.TitleFilter))
        {
            display = display.Where(s =>
                s.Title.Contains(parsed.TitleFilter, StringComparison.OrdinalIgnoreCase) ||
                s.Difficulty.Contains(parsed.TitleFilter, StringComparison.OrdinalIgnoreCase));
        }

        var displayList = display.ToList();
        int toShow = parsed.DisplayLimit.HasValue ? Math.Min(parsed.DisplayLimit.Value, displayList.Count) : displayList.Count;

        Console.WriteLine();
        Console.WriteLine($"Matched Scores (showing {toShow} of {displayList.Count}):");
        foreach (var s in displayList.Take(toShow))
        {
            PrintScoreRow(s, showPaths: parsed.ShowPaths);
        }

        return 0;
    }

    private static int RunExport(string[] args)
    {
        if (args.Any(IsHelpFlag))
        {
            PrintUsage();
            return 0;
        }

        var parsed = ParseSharedFilterArgs("export", args, allowOut: true, allowTitle: false, allowShowPaths: false, allowShowCount: false);
        var (scan, filtered) = ScanAndFilter(parsed.DataDir, parsed.FilterOptions);

        string outDir = string.IsNullOrWhiteSpace(parsed.OutDir) ? DefaultOutDir : parsed.OutDir;
        var exportResult = new ManifestWriter().WriteExport(outDir, scan, filtered);

        PrintLocation(scan.Location);
        PrintScanSummary(scan);
        PrintFilterSummary(filtered);
        PrintStarBuckets(filtered.StarBuckets);
        PrintMatchedBreakdown(filtered.MatchedScores);

        Console.WriteLine();
        Console.WriteLine("Export Complete:");
        Console.WriteLine($"  Output dir     : {exportResult.OutputDir}");
        Console.WriteLine($"  manifest.jsonl : {exportResult.ManifestPath} ({exportResult.ExportedCount} rows)");
        Console.WriteLine($"  rejected.jsonl : {exportResult.RejectedPath} ({exportResult.RejectedCount} rows)");
        Console.WriteLine($"  summary.json   : {exportResult.SummaryPath}");
        return 0;
    }

    private static (CatalogScanResult Scan, ScoreFilterResult Filtered) ScanAndFilter(
        string? explicitDataDir,
        ScoreFilterOptions filterOptions)
    {
        filterOptions.Validate();
        var location = LazerLocator.Locate(explicitDataDir);
        var scan = new LazerReader().ScanScores(location);
        var filtered = new ScoreFilter().Apply(scan.ValidScores, filterOptions);
        return (scan, filtered);
    }

    private sealed record SharedCliArgs(
        string? DataDir,
        string? OutDir,
        string? TitleFilter,
        int? DisplayLimit,
        bool ShowPaths,
        ScoreFilterOptions FilterOptions);

    private static SharedCliArgs ParseSharedFilterArgs(
        string commandName,
        string[] args,
        bool allowOut,
        bool allowTitle,
        bool allowShowPaths,
        bool allowShowCount)
    {
        string? dataDir = null;
        string? outDir = null;
        string? titleFilter = null;
        int? displayLimit = allowShowCount ? 50 : null;
        bool showPaths = false;

        double? minStars = null;
        double? maxStars = null;
        double? minAcc = null;
        double? maxAcc = null;
        double? minLength = null;
        double? maxLength = null;
        ScoreSortBy sortBy = ScoreSortBy.Date;
        SortDirection? sortOrder = null;
        int? limit = null;
        double? starBucketStep = null;
        int? perBucketLimit = null;

        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--data-dir":
                    dataDir = RequireValue(args, ref i, "--data-dir");
                    break;
                case "--min-stars":
                    minStars = ParseDouble(RequireValue(args, ref i, "--min-stars"), "--min-stars");
                    break;
                case "--max-stars":
                    maxStars = ParseDouble(RequireValue(args, ref i, "--max-stars"), "--max-stars");
                    break;
                case "--min-acc":
                    minAcc = ParseDouble(RequireValue(args, ref i, "--min-acc"), "--min-acc");
                    break;
                case "--max-acc":
                    maxAcc = ParseDouble(RequireValue(args, ref i, "--max-acc"), "--max-acc");
                    break;
                case "--min-length":
                    minLength = ParseDouble(RequireValue(args, ref i, "--min-length"), "--min-length");
                    break;
                case "--max-length":
                    maxLength = ParseDouble(RequireValue(args, ref i, "--max-length"), "--max-length");
                    break;
                case "--sort":
                    sortBy = ScoreFilter.ParseSortBy(RequireValue(args, ref i, "--sort"));
                    break;
                case "--order":
                    sortOrder = ScoreFilter.ParseSortDirection(RequireValue(args, ref i, "--order"));
                    break;
                case "--limit":
                    limit = ParsePositiveInt(RequireValue(args, ref i, "--limit"), "--limit");
                    break;
                case "--star-bucket":
                    starBucketStep = ParseDouble(RequireValue(args, ref i, "--star-bucket"), "--star-bucket");
                    break;
                case "--per-bucket-limit":
                    perBucketLimit = ParsePositiveInt(RequireValue(args, ref i, "--per-bucket-limit"), "--per-bucket-limit");
                    break;
                case "--out" when allowOut:
                    outDir = RequireValue(args, ref i, "--out");
                    break;
                case "--show" when allowShowCount:
                    int parsedShow = ParseNonNegativeInt(RequireValue(args, ref i, "--show"), "--show");
                    displayLimit = parsedShow == 0 ? null : parsedShow;
                    break;
                case "--title" when allowTitle:
                    titleFilter = RequireValue(args, ref i, "--title");
                    break;
                case "--show-paths" when allowShowPaths:
                    showPaths = true;
                    break;
                default:
                    throw new ArgumentException($"Unknown option for '{commandName}': {args[i]}");
            }
        }

        var filterOptions = new ScoreFilterOptions(
            MinStars: minStars,
            MaxStars: maxStars,
            MinAccPercent: minAcc,
            MaxAccPercent: maxAcc,
            MinLengthSeconds: minLength,
            MaxLengthSeconds: maxLength,
            SortBy: sortBy,
            SortOrder: sortOrder,
            Limit: limit,
            StarBucketStep: starBucketStep,
            PerBucketLimit: perBucketLimit);
        filterOptions.Validate();

        return new SharedCliArgs(dataDir, outDir, titleFilter, displayLimit, showPaths, filterOptions);
    }

    private static void PrintScanSummary(CatalogScanResult scan)
    {
        Console.WriteLine();
        Console.WriteLine("Scan Summary:");
        Console.WriteLine($"  Detected lazer version : {scan.DetectedLazerVersion}");
        Console.WriteLine($"  Total scores scanned   : {scan.TotalScoresScanned}");
        Console.WriteLine($"  DeletePending skipped  : {scan.DeletePendingSkipped}");
        Console.WriteLine($"  Non-Standard skipped   : {scan.NonStandardSkipped}");
        Console.WriteLine($"  Standard scores        : {scan.StandardScoresScanned}");
        Console.WriteLine($"  Valid (map + replay)   : {scan.ValidScores.Count}");
        Console.WriteLine($"  Rejected (file/link)   : {scan.RejectedScores.Count}");

        if (scan.RejectionCounts.Count > 0)
        {
            Console.WriteLine("  File/link rejection reasons:");
            foreach (var kvp in scan.RejectionCounts.OrderByDescending(k => k.Value).ThenBy(k => k.Key, StringComparer.Ordinal))
            {
                Console.WriteLine($"    - {kvp.Key}: {kvp.Value}");
            }
        }
    }

    private static void PrintFilterSummary(ScoreFilterResult filtered)
    {
        Console.WriteLine();
        Console.WriteLine("Filter & Selection Summary:");
        Console.WriteLine($"  Criteria                 : {filtered.Options.Describe()}");
        Console.WriteLine($"  Valid before filter      : {filtered.InputValidCount}");
        Console.WriteLine($"  Excluded missing stars   : {filtered.ExcludedMissingStars}");
        Console.WriteLine($"  Excluded by stars        : {filtered.ExcludedByStars}");
        Console.WriteLine($"  Excluded by accuracy     : {filtered.ExcludedByAccuracy}");
        Console.WriteLine($"  Excluded missing length  : {filtered.ExcludedMissingLength}");
        Console.WriteLine($"  Excluded by length       : {filtered.ExcludedByLength}");
        Console.WriteLine($"  Matched before limit     : {filtered.MatchedBeforeLimit}");
        if (filtered.Options.PerBucketLimit.HasValue)
            Console.WriteLine($"  Excluded by bucket limit : {filtered.ExcludedByBucketLimit}");
        if (filtered.Options.Limit.HasValue)
            Console.WriteLine($"  Excluded by global limit : {filtered.ExcludedByLimit}");
        Console.WriteLine($"  Kept / selected          : {filtered.MatchedScores.Count}");
    }

    private static void PrintStarBuckets(IReadOnlyList<StarBucketStats> buckets)
    {
        if (buckets.Count == 0)
            return;

        Console.WriteLine();
        Console.WriteLine("Star Rating Buckets:");
        foreach (var b in buckets)
        {
            Console.WriteLine($"  {b.Label,-16} : matched={b.MatchedBeforeBucketLimit,6} -> kept={b.KeptAfterBucketLimit,6}");
        }
    }

    private static void PrintMatchedBreakdown(IReadOnlyList<CatalogScoreRecord> matched)
    {
        if (matched.Count == 0)
            return;

        int uniqueBeatmaps = matched
            .Select(s => s.BeatmapHash)
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .Count();

        int missingStars = matched.Count(s => !s.Stars.HasValue);
        int missingLength = matched.Count(s => !s.LengthMs.HasValue);

        var formatCounts = matched
            .GroupBy(s => s.ReplayFormat, StringComparer.Ordinal)
            .OrderByDescending(g => g.Count())
            .Select(g => $"{g.Key}={g.Count()}");

        var starsValues = matched.Where(s => s.Stars.HasValue).Select(s => s.Stars!.Value).ToList();
        var lengthValues = matched.Where(s => s.LengthMs.HasValue).Select(s => s.LengthMs!.Value / 1000.0).ToList();
        double minAcc = matched.Min(s => s.Accuracy) * 100.0;
        double maxAcc = matched.Max(s => s.Accuracy) * 100.0;

        Console.WriteLine();
        Console.WriteLine("Matched Dataset Breakdown:");
        Console.WriteLine($"  Unique beatmaps        : {uniqueBeatmaps}");
        Console.WriteLine($"  Replay formats         : {string.Join(", ", formatCounts)}");
        Console.WriteLine($"  Accuracy range         : {minAcc:F2}% .. {maxAcc:F2}%");
        if (starsValues.Count > 0)
            Console.WriteLine($"  Base stars range       : {starsValues.Min():F2}* .. {starsValues.Max():F2}* (missing={missingStars})");
        else
            Console.WriteLine($"  Base stars range       : n/a (missing={missingStars})");

        if (lengthValues.Count > 0)
            Console.WriteLine($"  Beatmap length range   : {FormatLength(lengthValues.Min() * 1000.0)} .. {FormatLength(lengthValues.Max() * 1000.0)} (missing={missingLength})");
        else
            Console.WriteLine($"  Beatmap length range   : n/a (missing={missingLength})");
    }

    private static void PrintScoreRow(CatalogScoreRecord s, bool showPaths)
    {
        string starsStr = s.Stars.HasValue ? $"{s.Stars.Value:F2}*" : "null*";
        string lenStr = s.LengthMs.HasValue ? FormatLength(s.LengthMs.Value) : "null";
        string modsStr = FormatMods(s.Mods);

        Console.WriteLine(
            $"  [{s.ScoreId}] {s.Title} [{s.Difficulty}] | {starsStr} | len={lenStr} | acc={s.Accuracy * 100:F2}% | miss={s.Miss} | combo={s.Combo} | mods={modsStr} | fmt={s.ReplayFormat}");
        if (showPaths)
        {
            Console.WriteLine($"      beatmap ({s.BeatmapHash[..Math.Min(12, s.BeatmapHash.Length)]}..., md5={s.BeatmapMd5}): {s.BeatmapPath}");
            Console.WriteLine($"      replay  ({s.ReplayHash[..Math.Min(12, s.ReplayHash.Length)]}...): {s.ReplayPath}");
        }
    }

    private static void PrintSpotChecks(
        IReadOnlyList<CatalogScoreRecord> validScores,
        IReadOnlyList<RejectedScoreRecord> rejectedScores)
    {
        Console.WriteLine();
        Console.WriteLine("A2 Spot Checks:");

        var multiDiffSets = validScores
            .Where(s => !string.IsNullOrWhiteSpace(s.BeatmapSetKey))
            .GroupBy(s => s.BeatmapSetKey!, StringComparer.Ordinal)
            .Select(g => new
            {
                Key = g.Key,
                Title = g.First().Title,
                Diffs = g.GroupBy(x => x.BeatmapHash, StringComparer.OrdinalIgnoreCase).ToList(),
            })
            .Where(x => x.Diffs.Count >= 2)
            .OrderByDescending(x => x.Diffs.Count)
            .Take(3)
            .ToList();

        Console.WriteLine($"  1) Same-song multiple difficulties found: {multiDiffSets.Count} (showing up to 3)");
        foreach (var set in multiDiffSets)
        {
            Console.WriteLine($"     Set {set.Key}: {set.Title} ({set.Diffs.Count} difficulties)");
            foreach (var diffGroup in set.Diffs.Take(4))
            {
                var rep = diffGroup.First();
                Console.WriteLine($"       - [{rep.Difficulty}] scores={diffGroup.Count()} | hash={rep.BeatmapHash[..Math.Min(12, rep.BeatmapHash.Length)]}... | path={rep.BeatmapPath}");
            }
        }

        var multiScoreMaps = validScores
            .GroupBy(s => s.BeatmapHash, StringComparer.OrdinalIgnoreCase)
            .Where(g => g.Count() >= 2)
            .OrderByDescending(g => g.Count())
            .Take(3)
            .ToList();

        Console.WriteLine($"  2) Same-difficulty multiple scores found: {multiScoreMaps.Count} (showing up to 3)");
        foreach (var mapGroup in multiScoreMaps)
        {
            var first = mapGroup.First();
            Console.WriteLine($"     {first.Title} [{first.Difficulty}] ({mapGroup.Count()} scores, beatmap={first.BeatmapPath})");
            foreach (var s in mapGroup.Take(4))
            {
                Console.WriteLine($"       - score={s.ScoreId} | acc={s.Accuracy * 100:F2}% | fmt={s.ReplayFormat} | replay={s.ReplayPath}");
            }
        }

        var noReplay = rejectedScores.Where(r => r.Reason == "no_replay_file").Take(3).ToList();
        Console.WriteLine($"  3) Scores without local replay ('no_replay_file'): {rejectedScores.Count(r => r.Reason == "no_replay_file")} (showing up to 3)");
        foreach (var r in noReplay)
        {
            Console.WriteLine($"       - score={r.ScoreId} | {r.Title ?? "(unknown)"} [{r.Difficulty ?? "?"}] | {r.Detail}");
        }
    }

    private static void PrintLocation(LazerLocation loc)
    {
        Console.WriteLine("osu!lazer Data Location:");
        Console.WriteLine($"  Discovery source : {loc.DiscoverySource}");
        Console.WriteLine($"  Data dir         : {loc.DataDir}");
        Console.WriteLine($"  client.realm     : {loc.RealmPath} ({new FileInfo(loc.RealmPath).Length:N0} bytes)");
        Console.WriteLine($"  files/ dir       : {loc.FilesDir} ({(Directory.Exists(loc.FilesDir) ? "exists" : "MISSING")})");
        if (!string.IsNullOrWhiteSpace(loc.StorageIniPath))
            Console.WriteLine($"  storage.ini      : {loc.StorageIniPath}");

        foreach (string warning in loc.Warnings)
            Console.WriteLine($"  [WARNING] {warning}");
    }

    private static string FormatMods(IReadOnlyList<ModEntry> mods)
    {
        if (mods.Count == 0)
            return "NM";

        return string.Join("+", mods.Select(m =>
            m.Settings is { Count: > 0 }
                ? $"{m.Acronym}({string.Join(",", m.Settings.Select(kv => $"{kv.Key}={kv.Value}"))})"
                : m.Acronym));
    }

    private static string FormatLength(double lengthMs)
    {
        int totalSec = (int)Math.Round(lengthMs / 1000.0);
        int mins = totalSec / 60;
        int secs = totalSec % 60;
        return $"{mins}:{secs:D2} ({lengthMs / 1000.0:F1}s)";
    }

    private static int UnknownCommand(string command)
    {
        Console.Error.WriteLine($"Unknown command: '{command}'.");
        PrintUsage();
        return 1;
    }

    private static string RequireValue(string[] args, ref int index, string optionName)
    {
        if (index + 1 >= args.Length)
            throw new ArgumentException($"Option '{optionName}' requires a value.");
        index++;
        return args[index];
    }

    private static double ParseDouble(string raw, string optionName)
    {
        if (!double.TryParse(raw, NumberStyles.Float, CultureInfo.InvariantCulture, out double value) || !double.IsFinite(value))
            throw new ArgumentException($"{optionName} expects a finite number, got '{raw}'.");
        return value;
    }

    private static int ParseNonNegativeInt(string raw, string optionName)
    {
        if (!int.TryParse(raw, NumberStyles.Integer, CultureInfo.InvariantCulture, out int value) || value < 0)
            throw new ArgumentException($"{optionName} must be a non-negative integer, got '{raw}'.");
        return value;
    }

    private static int ParsePositiveInt(string raw, string optionName)
    {
        if (!int.TryParse(raw, NumberStyles.Integer, CultureInfo.InvariantCulture, out int value) || value <= 0)
            throw new ArgumentException($"{optionName} must be a positive integer, got '{raw}'.");
        return value;
    }

    private static bool IsHelpFlag(string arg)
        => arg is "-h" or "--help" or "help";

    private static void PrintUsage()
    {
        Console.WriteLine(
            """
            LazerCatalog — read-only osu!lazer Realm score catalog & manifest exporter

            Usage:
              LazerCatalog <command> [options]

            Commands:
              locate    Auto-discover osu!lazer data directory (Windows %APPDATA%\osu + storage.ini)
                        and verify client.realm schema in read-only snapshot mode.
              inspect   Scan scores, resolve beatmap/replay paths, and run A2 spot checks.
              stats     Show scan and filter statistics using the shared filter rules.
              list      List scores matching the shared filter rules.
              export    Export matching scores to manifest.jsonl, rejected.jsonl, and summary.json.

            Common Options:
              --data-dir <path>     Override auto-discovery with an explicit osu!lazer data folder
                                    or client.realm path (also supports OSU_LAZER_DATA_DIR).

            Filter, Sort & Limit Options (shared by stats, list, export):
              --min-stars <num>         Minimum base Standard star rating (missing stars excluded).
              --max-stars <num>         Maximum base Standard star rating (missing stars excluded).
              --min-acc <0..100>        Minimum accuracy percentage (manifest stores [0, 1] ratio).
              --max-acc <0..100>        Maximum accuracy percentage.
              --min-length <sec>        Minimum beatmap length in seconds (missing length excluded).
              --max-length <sec>        Maximum beatmap length in seconds (missing length excluded).
              --sort <field>            Sort key: date (default), acc, stars, length, combo, miss.
              --order <desc|asc>        Sort direction (default: asc for miss, desc for all others).
              --limit <N>               Keep/export at most N scores after sorting.
              --star-bucket <step>      Group by star rating step (e.g. 0.5 -> [3.0,3.5), [3.5,4.0)...).
              --per-bucket-limit <N>    Keep top N sorted scores per star bucket (requires --star-bucket).

            Export Options:
              --out <dir>               Output directory for manifest.jsonl & rejected.jsonl
                                        (default: data/catalog).

            List / Inspect Options:
              --show <N>                (list) Max rows printed to console (default: 50, 0 = all).
              --limit <N>               (inspect) Max sample rows printed (default: 20).
              --title <substr>          Filter displayed rows by beatmap title or difficulty substring.
              --show-paths              (list) Print resolved beatmap_path and replay_path per row.
              --show-rejected           (inspect) Print rejected Standard score details.
              --no-spot-check           (inspect) Skip grouped A2 spot-check sections.

            Examples:
              # Single star tier, sorted by accuracy descending, top 2000:
              LazerCatalog.exe export --min-stars 3.0 --max-stars 3.5 --min-acc 90 --sort acc --limit 2000 --out data/catalog

              # One-shot stratified export: 0.5* buckets from 3.0* to 6.5*, top 2000 by acc per bucket:
              LazerCatalog.exe export --min-stars 3.0 --max-stars 6.5 --min-acc 90 --min-length 30 --sort acc --star-bucket 0.5 --per-bucket-limit 2000 --out data/catalog
            """);
    }
}
