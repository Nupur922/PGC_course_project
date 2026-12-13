param(
    [string]$GpuManagerPath = ".\build\gpu_manager.exe",
    [string]$NcuPath = "C:\Program Files\NVIDIA Corporation\Nsight Compute 2026.3.1\ncu.bat",
    [string]$ReportsDir = "results\nsight_reports",
    [string]$CsvOutputPath = "results\nsight_compute_results.csv"
)

$ErrorActionPreference = "Continue"

New-Item -ItemType Directory -Force -Path $ReportsDir | Out-Null
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $CsvOutputPath) | Out-Null

$metrics = @(
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__bytes.sum.per_second",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "smsp__sass_average_branch_targets_threads_uniform.pct"
) -join ","

$cases = @(
    @{ Id = "matmul_medium"; Args = @("--workload", "matmul", "--m", "1024", "--k", "1024", "--n", "1024", "--warmup", "0", "--reps", "1", "--no-validate") },
    @{ Id = "conv2d_medium"; Args = @("--workload", "conv2d", "--height", "1024", "--width", "1024", "--kh", "5", "--kw", "5", "--warmup", "0", "--reps", "1", "--no-validate") },
    @{ Id = "vecadd_medium"; Args = @("--workload", "vecadd", "--elements", "4194304", "--warmup", "0", "--reps", "1", "--no-validate") },
    @{ Id = "reduction_medium"; Args = @("--workload", "reduction", "--elements", "4194307", "--warmup", "0", "--reps", "1", "--no-validate") }
)

# Capture offline metric support catalog for GB206 (RTX 5060 Ti).
$catalogLog = Join-Path $ReportsDir "gb206_metric_catalog.txt"
& $NcuPath --query-metrics --chip gb206 2>&1 | Out-File -FilePath $catalogLog -Encoding utf8

$csvRows = New-Object System.Collections.Generic.List[string]
$csvRows.Add("workload_id,kernel_name,status,sm_throughput_pct,dram_throughput_pct,dram_bandwidth_gb_s,achieved_occupancy_pct,warp_uniform_branch_pct,raw_log_path,notes")

foreach ($c in $cases) {
    $id = $c.Id
    $repPath = Join-Path $ReportsDir "$id.ncu-rep"
    $rawLog = Join-Path $ReportsDir "$id.log"

    $ncuArgs = @(
        "--export", $repPath,
        "--force-overwrite",
        "--csv",
        "--metrics", $metrics,
        "--launch-count", "2",
        $GpuManagerPath
    ) + $c.Args

    $output = & $NcuPath @ncuArgs 2>&1
    $output | Out-File -FilePath $rawLog -Encoding utf8
    $joined = ($output | Out-String)

    if ($joined -match "ERR_NVGPUCTRPERM") {
        $csvRows.Add("$id,,ERR_NVGPUCTRPERM,,,,,,$rawLog,NVIDIA GPU Performance Counter permission denied for current user")
        Write-Host "[$id] Nsight Compute blocked by ERR_NVGPUCTRPERM (logged to $rawLog)"
    } else {
        # Parse ncu --csv lines when counters are accessible
        $parsedAny = $false
        $metricMap = @{}
        $kernelName = ""
        foreach ($line in $output) {
            if ($line -match '^"[^"]+","[^"]+","([^"]+)".*"([^"]+)","([^"]+)","([^"]+)"$') {
                # Defer complex CSV parsing if present; capture raw CSV lines cleanly
            }
        }
        $csvLines = $output | Where-Object { $_ -is [string] -and $_ -match '^"' }
        if ($csvLines.Count -gt 1) {
            $parsed = $csvLines | ConvertFrom-Csv
            foreach ($row in $parsed) {
                $k = $row.'Kernel Name'
                if (-not $kernelName -and $k) { $kernelName = $k }
                $mName = $row.'Metric Name'
                $mVal = $row.'Metric Value'
                if ($mName) { $metricMap[$mName] = $mVal; $parsedAny = $true }
            }
        }
        if ($parsedAny) {
            $sm = $metricMap["sm__throughput.avg.pct_of_peak_sustained_elapsed"]
            $dram = $metricMap["dram__throughput.avg.pct_of_peak_sustained_elapsed"]
            $bwRaw = $metricMap["dram__bytes.sum.per_second"]
            $bwGbps = if ($bwRaw -and ($bwRaw -as [double])) { [math]::Round(([double]$bwRaw) / 1e9, 3) } else { "" }
            $occ = $metricMap["sm__warps_active.avg.pct_of_peak_sustained_active"]
            $warp = $metricMap["smsp__sass_average_branch_targets_threads_uniform.pct"]
            $csvRows.Add("$id,`"$kernelName`",OK,$sm,$dram,$bwGbps,$occ,$warp,$rawLog,Collected via ncu --csv")
            Write-Host "[$id] Nsight Compute metrics collected."
        } else {
            $csvRows.Add("$id,,NO_DATA,,,,,,$rawLog,No CSV metric rows returned by ncu")
            Write-Host "[$id] No Nsight Compute metric rows returned (logged to $rawLog)"
        }
    }
}

$csvRows | Out-File -FilePath $CsvOutputPath -Encoding utf8
Write-Host "Saved Nsight Compute summary CSV to $CsvOutputPath"
