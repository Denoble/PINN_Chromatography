# Runs the real-data study on a laptop (Windows PowerShell), from the repository root:
#   powershell -ExecutionPolicy Bypass -File real\run_laptop.ps1            # all 70 runs (~1 day)
#   powershell -ExecutionPolicy Bypass -File real\run_laptop.ps1 -Seeds 1   # seed 0 only: 14 runs (~3-5 h)
param([int]$Seeds = 5)
python real/ed_baseline.py
foreach ($line in Get-Content darwin/jobs_real.txt) {
    $seed = [int]($line -replace '.*--seed (\d+).*', '$1')
    if ($seed -ge $Seeds) { continue }
    Write-Host "=== $line"
    python real/real_pinn.py $line.Split(' ')
}
python real/summarize_real.py
python real/real_figs.py
