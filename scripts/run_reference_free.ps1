# Fully reference-free pipelines: denoisers trained on the LAST-epoch curve networks
# (weights/zerodce_last.pth, weights/zerodcepp_last.pth; no validation PSNR anywhere), with the
# default n2n_rec checkpoint selection. Each run resumes from last.pth; rerun to continue.
# Usage (repository root): powershell -ExecutionPolicy Bypass -File scripts\run_reference_free.ps1
$ErrorActionPreference = "Continue"
$py = ".\.venv\Scripts\python.exe"
$runs = @(
    @{ name = "RF1_noise_aware_rf"; out = "checkpoints/noise_aware_rf"; weights = "weights\denoiser_rf.pth";
       args = @("--enhancer-weights", "weights/zerodce_last.pth") },
    @{ name = "RF2_noise_aware_pp_rf"; out = "checkpoints/noise_aware_pp_rf"; weights = "weights\denoiser_pp_rf.pth";
       args = @("--enhancer-weights", "weights/zerodcepp_last.pth", "--enhancer-arch", "dce++", "--enhancer-scale-factor", "4") }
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
