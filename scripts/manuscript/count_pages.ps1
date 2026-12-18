# scripts/manuscript/count_pages.ps1
# Prints the number of pages Microsoft Word lays out for a .docx (used for "Total number of pages" in the cover letter).
# Usage: powershell -NoProfile -File scripts/manuscript/count_pages.ps1 <in.docx>
param([string]$InDocx)
$in = (Resolve-Path $InDocx).Path
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $d = $word.Documents.Open($in, $false, $true, $false)
    $d.Repaginate()
    $d.ComputeStatistics(2)
    $d.Close($false)
} finally { $word.Quit() }
