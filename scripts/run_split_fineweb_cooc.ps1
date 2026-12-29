# FineWeb 120 ファイル（46.55 GiB）を 30 ファイルずつ 4 パートに分割して高速集計する PowerShell スクリプト

$allFiles = @(Get-ChildItem corpus_fineweb\train-*.txt | Sort-Object Name | Select-Object -First 120 | ForEach-Object { $_.FullName })
$chunkSize = 30
$partIndex = 1

for ($i = 0; $i -lt $allFiles.Count; $i += $chunkSize) {
    $endIndex = [Math]::Min($i + $chunkSize - 1, $allFiles.Count - 1)
    $chunkFiles = $allFiles[$i..$endIndex]

    $coocOut   = "work\fineweb_w4_part" + $partIndex + "_cooc.tsv"
    $caseOut   = "work\fineweb_w4_part" + $partIndex + "_case.tsv"
    $bigramOut = "work\fineweb_w4_part" + $partIndex + "_bigram.tsv"

    Write-Host "========================================================================"
    Write-Host "開始 Part $partIndex : $($chunkFiles.Count) 件"
    Write-Host "========================================================================"

    $t0 = [System.Diagnostics.Stopwatch]::StartNew()

    & .\target\release\cooc-counter.exe $chunkFiles --span-dict output\span_dict.db --mode b --include-affixes --hybrid-proper --config config\sudachi_no_yomigana.json --window 4 --min-count 5 --max-entries 2000000 -j 8 -o $coocOut --case-output $caseOut --bigram-output $bigramOut --no-progress

    $t0.Stop()
    Write-Host "完了 Part $partIndex in $($t0.Elapsed.TotalMinutes.ToString('F2')) 分"
    $partIndex++
}

Write-Host "========================================================================"
Write-Host "全 4 パートの分割集計が完了しました！"
Write-Host "========================================================================"
