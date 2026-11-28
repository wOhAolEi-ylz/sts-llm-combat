# Dot-sourced by the launch scripts: Get-StsGame returns the Slay the Spire game folder,
# $env:STS_GAME if set, otherwise the Steam library that has the game (same search as
# steam_paths.py: Steam's install path from the registry, then its libraryfolders.vdf).
function Get-StsGame {
    if ($env:STS_GAME) {
        if (-not (Test-Path (Join-Path $env:STS_GAME "desktop-1.0.jar"))) {
            throw "STS_GAME=$($env:STS_GAME) has no desktop-1.0.jar"
        }
        return $env:STS_GAME
    }
    $roots = @()
    foreach ($k in @(@("HKCU:\Software\Valve\Steam", "SteamPath"),
                     @("HKLM:\SOFTWARE\WOW6432Node\Valve\Steam", "InstallPath"),
                     @("HKLM:\SOFTWARE\Valve\Steam", "InstallPath"))) {
        $v = (Get-ItemProperty -Path $k[0] -Name $k[1] -ErrorAction SilentlyContinue).($k[1])
        if ($v) { $roots += $v.Replace("/", "\") }
    }
    $roots += "C:\Program Files (x86)\Steam"
    $libs = @()
    foreach ($r in $roots) {
        $libs += $r
        foreach ($vdf in @("steamapps\libraryfolders.vdf", "config\libraryfolders.vdf")) {
            $p = Join-Path $r $vdf
            if (Test-Path $p) {
                foreach ($m in [regex]::Matches((Get-Content -Raw $p), '"path"\s+"([^"]+)"')) {
                    $libs += $m.Groups[1].Value.Replace("\\", "\")
                }
            }
        }
    }
    foreach ($lib in $libs) {
        $game = Join-Path $lib "steamapps\common\SlayTheSpire"
        if (Test-Path (Join-Path $game "desktop-1.0.jar")) { return $game }
    }
    throw "Slay the Spire not found in any Steam library; set `$env:STS_GAME to the game folder"
}

# <library>\steamapps\workshop\content\646570\1605060445\ModTheSpire.jar
function Get-StsModTheSpire([string]$game) {
    return [IO.Path]::GetFullPath((Join-Path $game "..\..\workshop\content\646570\1605060445\ModTheSpire.jar"))
}
