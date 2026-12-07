# scripts/manuscript/export_pdf.ps1
# Exports a .docx to PDF with Microsoft Word (figures and tables are embedded in the review copy).
# Usage: powershell -File scripts/manuscript/export_pdf.ps1 <in.docx> <out.pdf>
param([string]$InDocx, [string]$OutPdf)
$in = (Resolve-Path $InDocx).Path
$out = [IO.Path]::GetFullPath($OutPdf)
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $d = $word.Documents.Open($in, $false, $true, $false)
    "{0}: {1} pages" -f (Split-Path $in -Leaf), $d.ComputeStatistics(2)
    $d.ExportAsFixedFormat($out, 17)
    $d.Close($false)
} finally { $word.Quit() }
