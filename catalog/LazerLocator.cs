using System.Diagnostics;

namespace LazerCatalog;

/// <summary>
/// Locates the osu!lazer data directory (Windows auto-discovery with storage.ini support,
/// plus explicit --data-dir and cross-platform fallbacks).
/// </summary>
public static class LazerLocator
{
    public const string RealmFilename = "client.realm";
    public const string StorageIniFilename = "storage.ini";
    public const string FilesDirectoryName = "files";
    public const string DataDirEnvVar = "OSU_LAZER_DATA_DIR";

    /// <summary>
    /// Resolves osu!lazer's data directory.
    /// Priority: explicitDataDir > OSU_LAZER_DATA_DIR > OS default (Windows %APPDATA%\osu + storage.ini).
    /// </summary>
    public static LazerLocation Locate(string? explicitDataDir = null)
    {
        var checkedCandidates = new List<string>();
        var warnings = new List<string>();

        CheckRunningOsuProcess(warnings);

        if (!string.IsNullOrWhiteSpace(explicitDataDir))
        {
            return ResolveExplicit(explicitDataDir, "cli:--data-dir", checkedCandidates, warnings);
        }

        string? envDataDir = Environment.GetEnvironmentVariable(DataDirEnvVar);
        if (!string.IsNullOrWhiteSpace(envDataDir))
        {
            return ResolveExplicit(envDataDir, $"env:{DataDirEnvVar}", checkedCandidates, warnings);
        }

        var candidates = GetDefaultCandidates();
        return ResolveFromCandidates(candidates, checkedCandidates, warnings);
    }

    /// <summary>
    /// Resolves from an explicit user-supplied directory or client.realm path.
    /// Never silently falls back to unrelated OS directories.
    /// </summary>
    internal static LazerLocation ResolveExplicit(
        string inputPath,
        string sourceLabel,
        List<string> checkedCandidates,
        List<string> warnings)
    {
        string normalized = Path.GetFullPath(inputPath.Trim().Trim('"'));

        // Allow passing client.realm directly.
        if (File.Exists(normalized) &&
            string.Equals(Path.GetFileName(normalized), RealmFilename, StringComparison.OrdinalIgnoreCase))
        {
            string parentDir = Path.GetDirectoryName(normalized)
                ?? throw new DirectoryNotFoundException($"Could not determine parent directory for '{normalized}'.");
            return BuildLocation(parentDir, $"{sourceLabel} (realm file)", null, checkedCandidates, warnings);
        }

        if (TryResolveDirectoryWithStorageIni(normalized, sourceLabel, checkedCandidates, warnings, out var location))
        {
            return location;
        }

        throw new DirectoryNotFoundException(
            $"Could not find '{RealmFilename}' in '{normalized}' (source: {sourceLabel}). " +
            $"Checked: {string.Join("; ", checkedCandidates)}");
    }

    /// <summary>
    /// Resolves the first valid osu!lazer data directory from ordered candidate entries.
    /// </summary>
    internal static LazerLocation ResolveFromCandidates(
        IEnumerable<(string Path, string Label)> candidates,
        List<string> checkedCandidates,
        List<string> warnings)
    {
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        foreach (var (rawPath, label) in candidates)
        {
            if (string.IsNullOrWhiteSpace(rawPath))
                continue;

            string fullPath;
            try
            {
                fullPath = Path.GetFullPath(rawPath);
            }
            catch
            {
                continue;
            }

            if (!seen.Add(fullPath))
                continue;

            if (TryResolveDirectoryWithStorageIni(fullPath, label, checkedCandidates, warnings, out var location))
            {
                return location;
            }
        }

        throw new DirectoryNotFoundException(
            $"Could not automatically locate osu!lazer '{RealmFilename}'. " +
            $"Checked: {(checkedCandidates.Count == 0 ? "(no candidate paths)" : string.Join("; ", checkedCandidates))}. " +
            $"Pass --data-dir <path> (or set {DataDirEnvVar}) to specify the osu!lazer data folder explicitly.");
    }

    /// <summary>
    /// Checks a candidate osu!lazer directory:
    /// 1) If storage.ini exists and specifies a non-empty FullPath (official OsuStorage behavior),
    ///    prefer the custom storage path when it contains client.realm.
    /// 2) Otherwise check client.realm directly inside the candidate directory.
    /// </summary>
    internal static bool TryResolveDirectoryWithStorageIni(
        string candidateDir,
        string sourceLabel,
        List<string> checkedCandidates,
        List<string> warnings,
        out LazerLocation location)
    {
        location = null!;

        string storageIniPath = Path.Combine(candidateDir, StorageIniFilename);
        if (File.Exists(storageIniPath))
        {
            string? customFullPath = TryReadStorageIniFullPath(storageIniPath);
            if (!string.IsNullOrWhiteSpace(customFullPath))
            {
                string resolvedCustom;
                try
                {
                    resolvedCustom = Path.GetFullPath(customFullPath);
                }
                catch
                {
                    resolvedCustom = customFullPath;
                }

                string customRealm = Path.Combine(resolvedCustom, RealmFilename);
                checkedCandidates.Add($"{customRealm} (via {storageIniPath})");

                if (File.Exists(customRealm))
                {
                    location = BuildLocation(
                        resolvedCustom,
                        $"{sourceLabel} -> storage.ini FullPath",
                        storageIniPath,
                        checkedCandidates,
                        warnings);
                    return true;
                }

                warnings.Add(
                    $"Found '{storageIniPath}' pointing FullPath='{customFullPath}', " +
                    $"but '{customRealm}' does not exist; falling back to checking default path.");
            }
        }

        string directRealm = Path.Combine(candidateDir, RealmFilename);
        checkedCandidates.Add(directRealm);

        if (File.Exists(directRealm))
        {
            location = BuildLocation(
                candidateDir,
                sourceLabel,
                File.Exists(storageIniPath) ? storageIniPath : null,
                checkedCandidates,
                warnings);
            return true;
        }

        return false;
    }

    /// <summary>
    /// Parses osu!framework IniConfigManager format (storage.ini) and returns FullPath if configured.
    /// Format example:
    ///   FullPath = D:\Games\osu-lazer
    /// </summary>
    public static string? TryReadStorageIniFullPath(string storageIniPath)
    {
        if (!File.Exists(storageIniPath))
            return null;

        foreach (string rawLine in File.ReadLines(storageIniPath))
        {
            string line = rawLine.Trim();
            if (line.Length == 0 || line.StartsWith('#') || line.StartsWith(';'))
                continue;

            int eq = line.IndexOf('=');
            if (eq <= 0)
                continue;

            string key = line[..eq].Trim();
            if (!string.Equals(key, "FullPath", StringComparison.OrdinalIgnoreCase))
                continue;

            string value = line[(eq + 1)..].Trim();
            if (value.Length >= 2 &&
                ((value[0] == '"' && value[^1] == '"') || (value[0] == '\'' && value[^1] == '\'')))
            {
                value = value[1..^1].Trim();
            }

            return string.IsNullOrWhiteSpace(value) ? null : value;
        }

        return null;
    }

    /// <summary>
    /// Returns ordered OS-specific default osu!lazer data directory candidates.
    /// Verified against ppy/osu-framework WindowsGameHost.UserStoragePaths (%APPDATA%) + ppy/osu Program.cs ("osu").
    /// </summary>
    internal static IReadOnlyList<(string Path, string Label)> GetDefaultCandidates()
    {
        var list = new List<(string Path, string Label)>();

        if (OperatingSystem.IsWindows())
        {
            string appData = Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData);
            if (!string.IsNullOrWhiteSpace(appData))
                list.Add((Path.Combine(appData, "osu"), "windows:%APPDATA%\\osu"));

            string? envAppData = Environment.GetEnvironmentVariable("APPDATA");
            if (!string.IsNullOrWhiteSpace(envAppData))
                list.Add((Path.Combine(envAppData, "osu"), "windows:env:APPDATA\\osu"));

            string localAppData = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
            if (!string.IsNullOrWhiteSpace(localAppData))
            {
                list.Add((Path.Combine(localAppData, "osu"), "windows:%LOCALAPPDATA%\\osu"));
                list.Add((Path.Combine(localAppData, "osulazer"), "windows:%LOCALAPPDATA%\\osulazer"));
            }
        }
        else if (OperatingSystem.IsMacOS())
        {
            string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            if (!string.IsNullOrWhiteSpace(home))
                list.Add((Path.Combine(home, "Library", "Application Support", "osu"), "macos:~/Library/Application Support/osu"));
        }
        else
        {
            string? xdgDataHome = Environment.GetEnvironmentVariable("XDG_DATA_HOME");
            if (!string.IsNullOrWhiteSpace(xdgDataHome))
                list.Add((Path.Combine(xdgDataHome, "osu"), "linux:$XDG_DATA_HOME/osu"));

            string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            if (!string.IsNullOrWhiteSpace(home))
                list.Add((Path.Combine(home, ".local", "share", "osu"), "linux:~/.local/share/osu"));
        }

        return list;
    }

    private static LazerLocation BuildLocation(
        string dataDir,
        string discoverySource,
        string? storageIniPath,
        List<string> checkedCandidates,
        List<string> warnings)
    {
        string fullDataDir = Path.GetFullPath(dataDir);
        string realmPath = Path.Combine(fullDataDir, RealmFilename);
        string filesDir = Path.Combine(fullDataDir, FilesDirectoryName);

        if (!Directory.Exists(filesDir))
        {
            warnings.Add($"Storage directory '{filesDir}' does not exist; beatmap and replay file resolution will fail.");
        }

        return new LazerLocation(
            DataDir: fullDataDir,
            RealmPath: realmPath,
            FilesDir: filesDir,
            DiscoverySource: discoverySource,
            StorageIniPath: storageIniPath,
            CheckedCandidates: checkedCandidates.AsReadOnly(),
            Warnings: warnings.AsReadOnly());
    }

    private static void CheckRunningOsuProcess(List<string> warnings)
    {
        try
        {
            var osuProcesses = Process.GetProcessesByName("osu!");
            try
            {
                if (osuProcesses.Length > 0)
                {
                    warnings.Add(
                        $"Detected {osuProcesses.Length} running 'osu!' process(es). " +
                        "Close osu!lazer before extracting to guarantee a consistent client.realm snapshot.");
                }
            }
            finally
            {
                foreach (var p in osuProcesses)
                    p.Dispose();
            }
        }
        catch
        {
            // Process enumeration may be restricted in some environments; non-fatal.
        }
    }
}
