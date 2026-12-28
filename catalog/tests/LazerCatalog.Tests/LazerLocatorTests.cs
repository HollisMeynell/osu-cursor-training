using Xunit;

namespace LazerCatalog.Tests;

public sealed class LazerLocatorTests : IDisposable
{
    private readonly string _rootDir;

    public LazerLocatorTests()
    {
        _rootDir = Path.Combine(Path.GetTempPath(), "LazerCatalogTests", $"loc-{Guid.NewGuid():N}");
        Directory.CreateDirectory(_rootDir);
    }

    public void Dispose()
    {
        if (Directory.Exists(_rootDir))
            Directory.Delete(_rootDir, recursive: true);
    }

    [Fact]
    public void TryReadStorageIniFullPath_ParsesStandardIniFormat()
    {
        string iniPath = Path.Combine(_rootDir, "storage.ini");
        File.WriteAllText(iniPath, """
            # osu!lazer storage configuration
            FullPath = D:\Games\osu-lazer
            """);

        string? parsed = LazerLocator.TryReadStorageIniFullPath(iniPath);
        Assert.Equal(@"D:\Games\osu-lazer", parsed);
    }

    [Fact]
    public void TryReadStorageIniFullPath_ReturnsNullWhenEmpty()
    {
        string iniPath = Path.Combine(_rootDir, "storage.ini");
        File.WriteAllText(iniPath, "FullPath =   \n");

        Assert.Null(LazerLocator.TryReadStorageIniFullPath(iniPath));
    }

    [Fact]
    public void ResolveFromCandidates_FollowsStorageIniRedirectionLikeWindowsOsuLazer()
    {
        string defaultAppDataOsu = Path.Combine(_rootDir, "AppDataRoaming", "osu");
        string customDDriveOsu = Path.Combine(_rootDir, "CustomStorage", "osu-lazer");
        Directory.CreateDirectory(defaultAppDataOsu);
        Directory.CreateDirectory(customDDriveOsu);
        Directory.CreateDirectory(Path.Combine(customDDriveOsu, "files"));

        File.WriteAllText(Path.Combine(defaultAppDataOsu, "storage.ini"), $"FullPath = {customDDriveOsu}\n");
        File.WriteAllBytes(Path.Combine(customDDriveOsu, "client.realm"), [1, 2, 3, 4]);

        var checkedCandidates = new List<string>();
        var warnings = new List<string>();

        var loc = LazerLocator.ResolveFromCandidates(
            [(defaultAppDataOsu, @"windows:%APPDATA%\osu")],
            checkedCandidates,
            warnings);

        Assert.Equal(Path.GetFullPath(customDDriveOsu), loc.DataDir);
        Assert.Equal(Path.Combine(Path.GetFullPath(customDDriveOsu), "client.realm"), loc.RealmPath);
        Assert.Equal(Path.Combine(Path.GetFullPath(defaultAppDataOsu), "storage.ini"), loc.StorageIniPath);
        Assert.Contains("storage.ini FullPath", loc.DiscoverySource);
        Assert.Empty(warnings);
    }

    [Fact]
    public void Locate_AcceptsExplicitRealmFilePathDirectly()
    {
        string customDir = Path.Combine(_rootDir, "explicit");
        Directory.CreateDirectory(customDir);
        Directory.CreateDirectory(Path.Combine(customDir, "files"));
        string realmPath = Path.Combine(customDir, "client.realm");
        File.WriteAllBytes(realmPath, [1, 2, 3, 4]);

        var loc = LazerLocator.Locate(realmPath);

        Assert.Equal(Path.GetFullPath(customDir), loc.DataDir);
        Assert.Equal(Path.GetFullPath(realmPath), loc.RealmPath);
        Assert.Contains("cli:--data-dir", loc.DiscoverySource);
    }

    [Fact]
    public void Locate_ThrowsClearErrorWhenExplicitDirMissingRealm()
    {
        string emptyDir = Path.Combine(_rootDir, "empty");
        Directory.CreateDirectory(emptyDir);

        var ex = Assert.Throws<DirectoryNotFoundException>(() => LazerLocator.Locate(emptyDir));
        Assert.Contains("client.realm", ex.Message);
    }
}
