# Part 1 (0..29)
Write-Host "=== Part 1/4 (0..29) ==="
$files1 = (Get-ChildItem corpus_fineweb\train-*.txt | Sort-Object Name | Select-Object -Skip 0 -First 30 -ExpandProperty FullName)
.\target\release\cooc-counter.exe $files1 --span-dict output\span_dict.db --mode b --include-affixes --hybrid-proper --config config\sudachi_no_yomigana.json --window 2 --min-count 5 --max-entries 2000000 -j 8 -o work\fineweb_part1_cooc.tsv --case-output work\fineweb_part1_case.tsv --bigram-output work\fineweb_part1_bigram.tsv --no-progress

# Part 2 (30..59)
Write-Host "=== Part 2/4 (30..59) ==="
$files2 = (Get-ChildItem corpus_fineweb\train-*.txt | Sort-Object Name | Select-Object -Skip 30 -First 30 -ExpandProperty FullName)
.\target\release\cooc-counter.exe $files2 --span-dict output\span_dict.db --mode b --include-affixes --hybrid-proper --config config\sudachi_no_yomigana.json --window 2 --min-count 5 --max-entries 2000000 -j 8 -o work\fineweb_part2_cooc.tsv --case-output work\fineweb_part2_case.tsv --bigram-output work\fineweb_part2_bigram.tsv --no-progress

# Part 3 (60..89)
Write-Host "=== Part 3/4 (60..89) ==="
$files3 = (Get-ChildItem corpus_fineweb\train-*.txt | Sort-Object Name | Select-Object -Skip 60 -First 30 -ExpandProperty FullName)
.\target\release\cooc-counter.exe $files3 --span-dict output\span_dict.db --mode b --include-affixes --hybrid-proper --config config\sudachi_no_yomigana.json --window 2 --min-count 5 --max-entries 2000000 -j 8 -o work\fineweb_part3_cooc.tsv --case-output work\fineweb_part3_case.tsv --bigram-output work\fineweb_part3_bigram.tsv --no-progress

# Part 4 (90..119)
Write-Host "=== Part 4/4 (90..119) ==="
$files4 = (Get-ChildItem corpus_fineweb\train-*.txt | Sort-Object Name | Select-Object -Skip 90 -First 30 -ExpandProperty FullName)
.\target\release\cooc-counter.exe $files4 --span-dict output\span_dict.db --mode b --include-affixes --hybrid-proper --config config\sudachi_no_yomigana.json --window 2 --min-count 5 --max-entries 2000000 -j 8 -o work\fineweb_part4_cooc.tsv --case-output work\fineweb_part4_case.tsv --bigram-output work\fineweb_part4_bigram.tsv --no-progress

Write-Host "=== Done All 4 Parts ==="
