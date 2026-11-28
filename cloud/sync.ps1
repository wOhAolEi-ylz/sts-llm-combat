# Copy the code and the tokenized SFT data to the GPU server, or fetch a run back.
#   .\cloud\sync.ps1 -Server root@1.2.3.4 -Port 22 up             # agent/, cloud/, data/sft_combat/*.tok.*
#   .\cloud\sync.ps1 -Server root@1.2.3.4 -Port 22 down sft14b    # runs/sft14b -> runs\ (+ backup copy)
# -Remote is the repo folder on the server, relative to the login's home (default sts-rl).
# -Backup (default $env:STS_BACKUP, e.g. E:\sts-rl-backup): a fetched run is also copied to
# <Backup>\<date>\runs if that drive exists; empty means no backup copy.
# Uses the OpenSSH client that ships with Windows; key-based login is assumed (no passwords here).
param(
    [Parameter(Mandatory = $true)][string]$Server,
    [int]$Port = 22,
    [string]$Remote = "sts-rl",
    [Parameter(Mandatory = $true, Position = 0)][ValidateSet("up", "down")][string]$Direction,
    [Parameter(Position = 1)][string]$Run,
    [string]$Backup = $env:STS_BACKUP
)
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$target = "${Server}:${Remote}"

function Invoke-Checked([string]$exe, [string[]]$argv) {
    & $exe @argv
    if ($LASTEXITCODE -ne 0) { throw "$exe failed with exit code $LASTEXITCODE" }
}

if ($Direction -eq "up") {
    Invoke-Checked ssh @("-p", "$Port", $Server, "mkdir -p $Remote/agent $Remote/cloud $Remote/data/sft_combat $Remote/runs")
    $code = @(Get-ChildItem (Join-Path $repo "agent") -Filter *.py | ForEach-Object { $_.FullName })
    Invoke-Checked scp (@("-P", "$Port") + $code + @("${target}/agent/"))
    $cloud = @(Get-ChildItem (Join-Path $repo "cloud") -File | Where-Object { $_.Name -ne "env.sh" } | ForEach-Object { $_.FullName })
    Invoke-Checked scp (@("-P", "$Port") + $cloud + @("${target}/cloud/"))
    $sft = Join-Path $repo "data\sft_combat"
    $data = @(Get-ChildItem $sft -File | Where-Object { $_.Name -like "*.tok.*" -or $_.Name -eq "tokenize_stats.json" } |
              ForEach-Object { $_.FullName })
    if ($data.Count -eq 0) { throw "no tokenized data in $sft; run agent\tokenize_sft.py first" }
    Invoke-Checked scp (@("-P", "$Port") + $data + @("${target}/data/sft_combat/"))
    "uploaded $($code.Count) code files, $($cloud.Count) cloud scripts and $($data.Count) data files to $target"
} else {
    if (-not $Run) { throw "down needs a run name, e.g. .\cloud\sync.ps1 -Server $Server down sft14b" }
    $local = Join-Path $repo "runs\$Run"
    if (Test-Path $local) { throw "$local already exists; move it away first" }
    Invoke-Checked scp @("-P", "$Port", "-r", "${target}/runs/$Run", (Join-Path $repo "runs"))
    "fetched runs\$Run"
    if ($Backup -and (Test-Path (Split-Path -Qualifier $Backup))) {
        $dst = Join-Path $Backup ((Get-Date -Format "yyyy-MM-dd") + "\runs")
        New-Item -ItemType Directory -Force -Path $dst | Out-Null
        Copy-Item -Recurse $local $dst
        "backed up to $dst\$Run"
    }
}
