# Retrain the three denoisers (E2, E3, E4) with the n2n_rec checkpoint selection (config default)
# and copy the selected weights. Each run resumes from last.pth if interrupted; rerun this script.
# Usage (repository root, venv active or not): powershell -File scripts\run_rec_selection.ps1
$ErrorActionPreference = "Continue"
$py = ".\.venv\Scripts\python.exe"
$runs = @(
    @{ name = "E2r_noise_aware_rec"; out = "checkpoints/noise_aware_rec"; weights = "weights\denoiser.pth"; args = @() },
    @{ name = "E3r_noise_aware_nogain_rec"; out = "checkpoints/noise_aware_nogain_rec"; weights = "weights\denoiser_nogain.pth"; args = @("--no-gain") },
    @{ name = "E4r_noise_aware_pp_rec"; out = "checkpoints/noise_aware_pp_rec"; weights = "weights\denoiser_pp.pth";
       args = @("--enhancer-weights", "weights/zerodcepp.pth", "--enhancer-arch", "dce++", "--enhancer-scale-factor", "4") }
)
foreach ($r in $runs) {
    $log = "logs\$($r.name).log"
    $t0 = Get-Date
    "START $t0" | Out-File -Append -Encoding utf8 $log
    # Out-File -Encoding utf8: a bare *>> in Windows PowerShell 5.1 appends UTF-16.
    & $py -u -m src.train_denoiser @($r.args) --output-dir $r.out --device cuda --num-workers 0 2>&1 |
        Out-File -Append -Encoding utf8 $log
    $code = $LASTEXITCODE
    "END $(Get-Date) exit=$code elapsed_min=$([math]::Round(((Get-Date)-$t0).TotalMinutes,1))" | Out-File -Append -Encoding utf8 $log
    if ($code -ne 0) { exit $code }
    Copy-Item "$($r.out)\denoiser.pth" $r.weights
}
