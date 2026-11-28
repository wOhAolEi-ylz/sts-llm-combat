# Run several Slay the Spire instances side by side, each in its own working directory
# <steamapps>\common\SlayTheSpire_iN. The game keeps saves/, preferences/, runs/ and
# info.displayconfig relative to its working directory, so separate directories keep the
# instances from overwriting each other's saves. desktop-1.0.jar is hard-linked (no extra
# disk space), jre\ is a directory junction to the game's JRE (ModTheSpire's workshop scan
# looks for .\jre\bin\java.exe first and otherwise needs Steam under Program Files), and
# mods/ and preferences/ are copied from the main game folder.
#
# To delete an instance, remove the junction first so the game's real JRE is untouched:
#   cmd /c rmdir <steamapps>\common\SlayTheSpire_i1\jre
#
# The game folder is $env:STS_GAME, or found through Steam's library folders.
#
#   .\launch_instances.ps1 -Count 2                     # set up and launch i1, i2
#   .\launch_instances.ps1 -Count 4 -NoLaunch           # only set up i1..i4
#   .\launch_instances.ps1 -First 3 -Count 4 -NoLaunch  # only set up i3, i4 (leaves running i1, i2 alone)
#
# All instances share %LOCALAPPDATA%\ModTheSpire (so the same CommunicationMod command);
# the agent tells instances apart by its working directory.
param(
    [int]$Count = 2,      # highest instance index
    [int]$First = 1,      # lowest instance index
    [switch]$NoLaunch,
    [int]$Width = 1280,
    [int]$Height = 720,
    [int]$Fps = 60,
    [string]$Mods = "basemod,CommunicationMod,rlhooks"
)
$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "steam_paths.ps1")
$game = Get-StsGame
$mts  = Get-StsModTheSpire $game
if (-not $NoLaunch -and -not (Get-Process steam -ErrorAction SilentlyContinue)) {
    Write-Error "Steam is not running. Start Steam first."
}

foreach ($k in $First..$Count) {
    $dir = "${game}_i$k"
    New-Item -ItemType Directory -Force -Path $dir, (Join-Path $dir "mods") | Out-Null
    $jar = Join-Path $dir "desktop-1.0.jar"
    if (-not (Test-Path $jar)) {
        New-Item -ItemType HardLink -Path $jar -Target (Join-Path $game "desktop-1.0.jar") | Out-Null
    }
    $jre = Join-Path $dir "jre"
    if (-not (Test-Path $jre)) {
        New-Item -ItemType Junction -Path $jre -Target (Join-Path $game "jre") | Out-Null
    }
    Copy-Item (Join-Path $game "mods\*.jar") (Join-Path $dir "mods") -Force
    Set-Content -Path (Join-Path $dir "steam_appid.txt") -Value "646570" -NoNewline -Encoding ascii
    if (-not (Test-Path (Join-Path $dir "preferences"))) {
        Copy-Item (Join-Path $game "preferences") (Join-Path $dir "preferences") -Recurse
    }
    # width, height, fps limit, fullscreen, borderless, vsync
    Set-Content -Path (Join-Path $dir "info.displayconfig") -Encoding ascii `
        -Value @("$Width", "$Height", "$Fps", "false", "false", "false")

    if (-not $NoLaunch) {
        $p = Start-Process -FilePath "$game\jre\bin\java.exe" -WorkingDirectory $dir -PassThru `
            -ArgumentList @("-Xmx1G", "-Dfile.encoding=UTF-8", "-jar", "`"$mts`"",
                            "--skip-launcher", "--skip-intro", "--mods", $Mods)
        "i$k pid=$($p.Id) dir=$dir"
        Start-Sleep -Seconds 3   # stagger startups
    }
}
