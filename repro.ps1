#Requires -Version 5.1
[CmdletBinding(DefaultParameterSetName = 'Quick')]
param(
    [Parameter(ParameterSetName = 'Quick')][switch]$Quick,
    [Parameter(ParameterSetName = 'Memory')][switch]$FullMemory,
    [Parameter(ParameterSetName = 'Cli')][switch]$FullCli,
    [ValidateRange(1, 2147483647)][int]$Workers,
    [switch]$BuildLocal
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false

function Invoke-Docker {
    & docker @args
    if ($LASTEXITCODE -ne 0) {
        throw "Docker $($args[0]) failed with exit code $LASTEXITCODE."
    }
}

function Get-ReleaseFile([string]$Url, [string]$Target) {
    if (Test-Path -LiteralPath $Target -PathType Leaf) { return }
    $part = "$Target.$([guid]::NewGuid().ToString('N')).part"
    Write-Host "Downloading $([IO.Path]::GetFileName($Target))"
    try {
        Invoke-WebRequest -Uri $Url -OutFile $part -UseBasicParsing -TimeoutSec 120
        Move-Item -LiteralPath $part -Destination $Target -Force
    }
    finally {
        if (Test-Path -LiteralPath $part) { Remove-Item -LiteralPath $part }
    }
}

$mode = 'quick'
if ($FullMemory) { $mode = 'full-memory' }
if ($FullCli) { $mode = 'full-cli' }
$workerArgs = @()
if ($PSBoundParameters.ContainsKey('Workers')) { $workerArgs = @('--workers', "$Workers") }

Push-Location -LiteralPath $PSScriptRoot
try {
    $null = Invoke-Docker info --format '{{.OSType}}/{{.Architecture}}'
    $releaseDir = Join-Path $PSScriptRoot 'release'
    $null = New-Item -ItemType Directory -Path $releaseDir -Force
    $archive = 'shardfold-1.2.3-linux-x86_64.tar.gz'
    $base = 'https://shardfold.com/api/releases'
    $expected = '44e15e7399eb769b74a1e346718ee533f700f9d4a61eee8a4851af8402d72ad0'
    $archivePath = Join-Path $releaseDir $archive
    $checksumsPath = Join-Path $releaseDir 'SHA256SUMS.txt'
    Get-ReleaseFile "$base/shardfold-1.2.3-SHA256SUMS.txt" $checksumsPath
    Get-ReleaseFile "$base/$archive" $archivePath
    $actual = (Get-FileHash -LiteralPath $archivePath -Algorithm SHA256).Hash.ToLowerInvariant()
    $pattern = '^([0-9a-fA-F]{64})[ \t]+\*?' + [regex]::Escape($archive) + '$'
    $listed = @(Select-String -LiteralPath $checksumsPath -Pattern $pattern)
    if ($actual -ne $expected -or $listed.Count -ne 1 -or $listed[0].Matches[0].Groups[1].Value -ne $expected) {
        throw 'Release SHA-256 mismatch. Check both files in .\release\ before retrying.'
    }
    Write-Host "${archive}: SHA-256 PASS ($actual)"

    $image = 'ghcr.io/shardfold/shardfold-benchmarks:v1.2.3'
    if (-not $BuildLocal) {
        & docker pull --platform linux/amd64 $image
        if ($LASTEXITCODE -ne 0) {
            Write-Host 'Registry pull failed. Building locally.'
            $BuildLocal = $true
        }
    }
    if ($BuildLocal) {
        $image = 'shardfold-bench:repro'
        Invoke-Docker build --load --platform linux/amd64 -t $image .
    }
    $imageId = Invoke-Docker image inspect $image --format '{{.Id}}'

    $runId = [DateTime]::UtcNow.ToString("yyyyMMdd'T'HHmmss'Z'") + '-' + [guid]::NewGuid().ToString('N')
    $runDir = Join-Path (Join-Path $PSScriptRoot "reproduction/$mode") $runId
    $null = New-Item -ItemType Directory -Path $runDir -Force
    $resources = @('--shm-size=512m')
    if ($mode -ne 'quick') { $resources = @('--memory=7g', '--memory-swap=7g', '--shm-size=4g') }
    $token = @()
    if ($env:HF_TOKEN) { $token = @('-e', 'HF_TOKEN') }
    Write-Host "Results: $runDir"
    Invoke-Docker run --rm --init --platform linux/amd64 --label org.shardfold.reproduction=true @resources @token `
        --mount 'type=volume,source=shardfold-hf-cache,target=/bench/checkpoints' `
        --mount "type=bind,source=$releaseDir,target=/release,readonly" `
        --mount "type=bind,source=$runDir,target=/bench/results" `
        $imageId python repro_container.py $mode --image-id $imageId @workerArgs
}
finally {
    Pop-Location
}
