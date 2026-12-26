[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [string]$Target = "all",

    [Parameter(Position = 1)]
    [string]$WikiDate,

    [switch]$DryRun,

    [Alias("h")]
    [switch]$Help,

    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$RemainingArguments
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = "Stop"

$ProjectDir = [System.IO.Path]::GetFullPath($PSScriptRoot)
$DataDir = [System.IO.Path]::GetFullPath((Join-Path $ProjectDir "data"))
$DownloadDir = [System.IO.Path]::GetFullPath((Join-Path $ProjectDir "downloads"))

foreach ($arg in $RemainingArguments) {
    switch -Regex ($arg) {
        "^--?dry-run$" { $DryRun = $true }
        "^(-h|--help)$" { $Help = $true }
        "^\d{8}$" {
            if (-not $WikiDate) {
                $WikiDate = $arg
            }
        }
        default {
            if (@("all", "unidic", "wiki") -contains $arg.ToLowerInvariant()) {
                $Target = $arg.ToLowerInvariant()
            }
            else {
                Write-Error "Unknown argument: $arg"
                exit 1
            }
        }
    }
}

if ($Target -notin @("all", "unidic", "wiki")) {
    if ($Target -match "^\d{8}$") {
        $WikiDate = $Target
        $Target = "all"
    }
    else {
        Write-Error "Unknown target: $Target"
        exit 1
    }
}
else {
    $Target = $Target.ToLowerInvariant()
}

if ($WikiDate -and $WikiDate -notmatch "^\d{8}$") {
    Write-Error "Wiki date must be in YYYYMMDD format."
    exit 1
}

if ($Help) {
    Write-Host "Usage: .\prepare.ps1 [all|unidic|wiki] [YYYYMMDD] [-DryRun]"
    Write-Host ""
    Write-Host "  all       : Download UniDic (extract left-id.def, right-id.def, matrix.def to data\) and latest jawiki/jawiktionary into downloads\"
    Write-Host "  unidic    : Download unidic-mecab-2.1.2_src.zip into downloads\ and extract left-id.def, right-id.def, matrix.def to data\"
    Write-Host "  wiki      : Download only jawiki_content and jawiktionary_content into downloads\"
    Write-Host "  YYYYMMDD  : Optional Wikimedia dump date (default: auto-detect latest)"
    Write-Host "  -DryRun   : Show files to download without downloading"
    exit 0
}

if (-not (Get-Command curl.exe -ErrorAction SilentlyContinue)) {
    Write-Error "[ERROR] curl.exe not found."
    exit 1
}

if (-not $DryRun -and -not (Test-Path -LiteralPath $DownloadDir)) {
    New-Item -ItemType Directory -Path $DownloadDir | Out-Null
}

Write-Host "============================================================"
Write-Host "Corpus Downloader"
Write-Host "  Download Dir : $DownloadDir"
Write-Host "  Data Dir     : $DataDir"
Write-Host "  Target       : $Target"
if ($WikiDate) {
    Write-Host "  Wiki Date    : $WikiDate"
}
if ($DryRun) {
    Write-Host "  Mode         : DRY RUN (no download)"
}
Write-Host "============================================================"
Write-Host ""

function Get-RemoteSize {
    param([string]$Url)

    try {
        $response = Invoke-WebRequest -Method Head -Uri $Url -UseBasicParsing
        if ($response.Headers["Content-Length"]) {
            return [string]$response.Headers["Content-Length"]
        }
    }
    catch {
    }
    return ""
}

function Invoke-FetchFile {
    param(
        [string]$Url,
        [string]$FileName,
        [string]$RemoteSize
    )

    $path = Join-Path $DownloadDir $FileName
    $localSize = ""
    if (Test-Path -LiteralPath $path) {
        $localSize = [string](Get-Item -LiteralPath $path).Length
    }

    if ($localSize -and $RemoteSize -and $localSize -eq $RemoteSize) {
        Write-Host "  [SKIP] $FileName - already complete in downloads\, $localSize bytes"
        return $true
    }

    if ($DryRun) {
        Write-Host "  [DRY-RUN] downloads\$FileName <- $Url [remote=$RemoteSize bytes, local=$localSize]"
        return $true
    }

    Write-Host "  [GET] downloads\$FileName"
    & curl.exe -fL -C - --retry 3 --retry-delay 5 "-o" $path $Url
    if ($LASTEXITCODE -ne 0) {
        Write-Error "[ERROR] Failed to download $FileName"
        return $false
    }
    return $true
}

function Invoke-DownloadUniDic {
    $url = "https://clrd.ninjal.ac.jp/unidic_archive/cwj/2.1.2/unidic-mecab-2.1.2_src.zip"
    $zipName = "unidic-mecab-2.1.2_src.zip"
    $zipPath = Join-Path $DownloadDir $zipName
    $filesToExtract = @("left-id.def", "right-id.def", "matrix.def")
    $allExist = $true

    if (-not (Test-Path -LiteralPath $DataDir)) {
        New-Item -ItemType Directory -Path $DataDir | Out-Null
    }

    foreach ($file in $filesToExtract) {
        $path = Join-Path $DataDir $file
        Write-Host "[UniDic] Checking $path ..."
        if (Test-Path -LiteralPath $path) {
            $size = (Get-Item -LiteralPath $path).Length
            if ($size -gt 0) {
                Write-Host "  [SKIP] $file - already exists in data\, $size bytes"
            } else {
                $allExist = $false
            }
        } else {
            $allExist = $false
        }
    }

    if ($allExist) {
        Write-Host ""
        return $true
    }

    if ((Test-Path -LiteralPath $zipPath) -and ((Get-Item -LiteralPath $zipPath).Length -gt 0)) {
        $zipSize = (Get-Item -LiteralPath $zipPath).Length
        Write-Host "  [SKIP] $zipName - already exists in downloads\, $zipSize bytes"
    }
    else {
        $remoteSize = Get-RemoteSize $url
        if (-not (Invoke-FetchFile $url $zipName $remoteSize)) {
            return $false
        }
    }

    if ($DryRun) {
        Write-Host "  [DRY-RUN] Extract $($filesToExtract -join ', ') to data\"
        Write-Host ""
        return $true
    }

    Write-Host "  [EXTRACT] Extracting files to data\ ..."
    try {
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        $zip = [System.IO.Compression.ZipFile]::OpenRead($zipPath)
        try {
            foreach ($file in $filesToExtract) {
                $outPath = Join-Path $DataDir $file
                if (-not (Test-Path -LiteralPath $outPath) -or (Get-Item -LiteralPath $outPath).Length -eq 0) {
                    $entry = $zip.Entries | Where-Object { $_.Name -eq $file } | Select-Object -First 1
                    if (-not $entry) {
                        throw "$file not found in zip"
                    }
                    [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $outPath, $true)
                    Write-Host "  [OK] Extracted $outPath"
                }
            }
        }
        finally {
            $zip.Dispose()
        }
    }
    catch {
        Write-Error "[ERROR] Failed to extract from $zipPath`: $($_.Exception.Message)"
        return $false
    }

    Write-Host ""
    return $true
}

function Get-LocalWikiOlderDate {
    param(
        [string[]]$IndexNames,
        [string]$TargetDate
    )

    if (-not (Test-Path -LiteralPath $DownloadDir)) {
        return $null
    }

    $dates = @()
    $files = Get-ChildItem -LiteralPath $DownloadDir -File -ErrorAction SilentlyContinue
    foreach ($indexName in $IndexNames) {
        $pattern = "^" + [regex]::Escape($indexName) + "-(\d{8})-.*\.json\.bz2$"
        foreach ($file in $files) {
            if ($file.Name -match $pattern -and $Matches[1] -lt $TargetDate) {
                $dates += $Matches[1]
            }
        }
    }

    $uniqueDates = @($dates | Sort-Object -Unique)
    if ($uniqueDates.Count -eq 0) {
        return $null
    }
    return $uniqueDates[-1]
}

function Get-WikiIndexFileNames {
    param(
        [string]$BaseUrl,
        [string]$IndexName
    )

    $indexUrl = "$BaseUrl/$WikiDate/index_name=$IndexName"
    $directoryUrl = "$indexUrl/"
    Write-Host ""
    Write-Host "[Wiki] Fetching file list for $IndexName ($WikiDate) ..."
    try {
        $html = (Invoke-WebRequest -Uri $directoryUrl -UseBasicParsing).Content
    }
    catch {
        Write-Error "[ERROR] Failed to fetch $directoryUrl`: $($_.Exception.Message)"
        return $null
    }

    $matches = [regex]::Matches(
        $html,
        'href=["'']([^"'']*?\.json\.bz2)["''][^>]*>',
        [System.Text.RegularExpressions.RegexOptions]::IgnoreCase
    )
    $fileNames = @($matches | ForEach-Object { [System.IO.Path]::GetFileName($_.Groups[1].Value) })
    if ($fileNames.Count -eq 0) {
        Write-Error "[ERROR] No .json.bz2 files found at $directoryUrl"
        return $null
    }
    return ,$fileNames
}

function Invoke-DownloadWiki {
    $baseUrl = "https://dumps.wikimedia.org/other/cirrus_search_index"
    $indexNames = @("jawiki_content", "jawiktionary_content")

    if (-not $WikiDate) {
        Write-Host "[Wiki] Detecting latest dump date from $baseUrl/ ..."
        try {
            $html = (Invoke-WebRequest -Uri "$baseUrl/" -UseBasicParsing).Content
            $dates = [regex]::Matches($html, 'href=["''](?:[^"'']*/)?(\d{8})/["'']', [System.Text.RegularExpressions.RegexOptions]::IgnoreCase) |
                ForEach-Object { $_.Groups[1].Value } |
                Sort-Object -Unique
            $WikiDate = $dates | Select-Object -Last 1
        }
        catch {
            $WikiDate = $null
        }
    }

    if (-not $WikiDate) {
        Write-Error "[ERROR] Failed to detect latest Wikimedia cirrus_search_index dump date."
        return $false
    }

    Write-Host "[Wiki] Using dump date: $WikiDate"

    $indexFileMap = @{}
    foreach ($indexName in $indexNames) {
        $fileNames = Get-WikiIndexFileNames $baseUrl $indexName
        if (-not $fileNames) {
            return $false
        }
        $indexFileMap[$indexName] = $fileNames
    }

    $remoteSizes = @{}
    $olderLocalDate = Get-LocalWikiOlderDate $indexNames $WikiDate
    if ($olderLocalDate) {
        $needsDownload = $false
        foreach ($indexName in $indexNames) {
            foreach ($fileName in $indexFileMap[$indexName]) {
                $localPath = Join-Path $DownloadDir $fileName
                if (-not (Test-Path -LiteralPath $localPath)) {
                    $needsDownload = $true
                    break
                }
            }
            if ($needsDownload) {
                break
            }
        }
        if (-not $needsDownload) {
            foreach ($indexName in $indexNames) {
                $indexUrl = "$baseUrl/$WikiDate/index_name=$indexName"
                foreach ($fileName in $indexFileMap[$indexName]) {
                    $localPath = Join-Path $DownloadDir $fileName
                    $localSize = [string](Get-Item -LiteralPath $localPath).Length
                    $remoteSize = Get-RemoteSize "$indexUrl/$fileName"
                    $remoteSizes[$fileName] = $remoteSize
                    if (-not $remoteSize -or $localSize -ne $remoteSize) {
                        $needsDownload = $true
                        break
                    }
                }
                if ($needsDownload) {
                    break
                }
            }
        }

        if ($needsDownload) {
            Write-Host ""
            Write-Host "[Wiki] Newer dump available: $WikiDate (local: $olderLocalDate)"
            if ($DryRun) {
                Write-Host "  [DRY-RUN] Would prompt to update wiki dumps from $olderLocalDate to $WikiDate"
            }
            else {
                $answer = Read-Host "Update wiki dumps from $olderLocalDate to ${WikiDate}? [y/N]"
                if (-not $answer -or $answer.Trim() -notmatch "^(y|yes)$") {
                    Write-Host "  [SKIP] Keeping existing wiki dumps ($olderLocalDate)"
                    return $true
                }
            }
        }
    }

    foreach ($indexName in $indexNames) {
        $indexUrl = "$baseUrl/$WikiDate/index_name=$indexName"
        foreach ($fileName in $indexFileMap[$indexName]) {
            $remoteSize = if ($remoteSizes.ContainsKey($fileName)) {
                $remoteSizes[$fileName]
            }
            else {
                Get-RemoteSize "$indexUrl/$fileName"
            }
            if (-not (Invoke-FetchFile "$indexUrl/$fileName" $fileName $remoteSize)) {
                return $false
            }
        }
    }

    return $true
}

$success = $true
switch ($Target) {
    "all" {
        $success = (Invoke-DownloadUniDic) -and
            (Invoke-DownloadWiki)
    }
    "unidic" {
        $success = Invoke-DownloadUniDic
    }
    "wiki" {
        $success = Invoke-DownloadWiki
    }
}

if (-not $success) {
    exit 1
}

Write-Host ""
Write-Host "[DONE] All requested downloads completed."
exit 0

