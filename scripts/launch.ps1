# Launch Slay the Spire through Steam's ModTheSpire (same as "Play with Mods"),
# skipping the mod picker and loading BaseMod + CommunicationMod.
# The game folder is $env:STS_GAME, or found through Steam's library folders.
$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "steam_paths.ps1")
$game = Get-StsGame
$mts  = Get-StsModTheSpire $game

if (-not (Get-Process steam -ErrorAction SilentlyContinue)) {
    Write-Error "Steam is not running. Start Steam first."
}
if (-not (Test-Path $mts)) {
    Write-Error "ModTheSpire not found. Subscribe to Workshop item 1605060445."
}
# Lets the game attach to the running Steam client when started outside the Steam UI
# (mts-launcher.jar writes the same file).
$appid = Join-Path $game "steam_appid.txt"
if (-not (Test-Path $appid)) { Set-Content -Path $appid -Value "646570" -NoNewline -Encoding ascii }

Set-Location $game
Start-Process -FilePath "$game\jre\bin\java.exe" -WorkingDirectory $game `
    -ArgumentList @("-Xmx1G", "-Dfile.encoding=UTF-8", "-jar", "`"$mts`"",
                    "--skip-launcher", "--skip-intro", "--mods", "basemod,CommunicationMod,rlhooks") `
    -PassThru
