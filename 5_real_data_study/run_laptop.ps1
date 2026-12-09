# Runs the real-data study on a laptop (Windows PowerShell), from the repository root:
#   powershell -ExecutionPolicy Bypass -File 5_real_data_study\run_laptop.ps1            # all 80 runs (~1 day)
#   powershell -ExecutionPolicy Bypass -File 5_real_data_study\run_laptop.ps1 -Seeds 1   # seed 0 only: 16 runs (~3-5 h)
param([int]$Seeds = 5)
python 5_real_data_study/ed_baseline.py
foreach ($line in Get-Content cluster/jobs_real.txt) {
    $seed = [int]($line -replace '.*--seed (\d+).*', '$1')
    if ($seed -ge $Seeds) { continue }
    Write-Host "=== $line"
    python 5_real_data_study/real_pinn.py $line.Split(' ')
}
python 5_real_data_study/summarize_real.py
python 5_real_data_study/real_figs.py
