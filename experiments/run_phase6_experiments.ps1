param(
    [string]$GpuManager = ".\build\gpu_manager.exe",
    [string]$RootOut = "results\phase6",
    [int]$Warmup = 2,
    [int]$Reps = 10,
    [int]$SampleMs = 5
)

$ErrorActionPreference = "Stop"

$tiers = @(
    @{ Name = "small";  Config = "experiments\phase6_small.csv";  Order = @("sequential", "concurrent", "heuristic") },
    @{ Name = "medium"; Config = "experiments\phase6_medium.csv"; Order = @("concurrent", "heuristic", "sequential") },
    @{ Name = "large";  Config = "experiments\phase6_large.csv";  Order = @("heuristic", "sequential", "concurrent") }
)

Write-Host "=== Phase 6 Step 1: Calibration (Solo Profiling + 18 Pairwise Experiments) ==="
foreach ($t in $tiers) {
    $calDir = Join-Path $RootOut "calibration\$($t.Name)"
    New-Item -ItemType Directory -Force -Path $calDir | Out-Null

    Write-Host "[Calibration][$($t.Name)] Solo profiling..."
    & $GpuManager --profile --config $t.Config --warmup $Warmup --reps $Reps --sample-ms $SampleMs --output-dir $calDir
    if ($LASTEXITCODE -ne 0) { throw "Solo profiling failed for $($t.Name)" }

    Write-Host "[Calibration][$($t.Name)] 6 pairwise interference experiments..."
    & $GpuManager --mode pairwise --config $t.Config --warmup $Warmup --reps $Reps --sample-ms $SampleMs --output-dir $calDir
    if ($LASTEXITCODE -ne 0) { throw "Pairwise profiling failed for $($t.Name)" }
}

Write-Host "=== Phase 6 Step 2: Evaluation Runs (Telemetry Enabled, Alternating Scheduler Order) ==="
foreach ($t in $tiers) {
    $calDir = Join-Path $RootOut "calibration\$($t.Name)"
    $profCsv = Join-Path $calDir "profiling_results.csv"
    $compatCsv = Join-Path $calDir "compatibility_matrix.csv"

    foreach ($strat in $t.Order) {
        $evalDir = Join-Path $RootOut "eval\$($t.Name)\$strat"
        New-Item -ItemType Directory -Force -Path $evalDir | Out-Null
        $runId = "p6_$($t.Name)_$strat"

        Write-Host "[Eval][$($t.Name)][$strat] Executing via ExecutionManager..."
        & $GpuManager --exec $strat --config $t.Config --warmup $Warmup --reps $Reps --sample-ms $SampleMs `
            --profile-csv $profCsv --compat-csv $compatCsv --run-id $runId --output-dir $evalDir
        if ($LASTEXITCODE -ne 0) { throw "Eval failed for $($t.Name)/$strat" }
    }
}

Write-Host "=== Phase 6 Step 3: Telemetry Overhead Isolation (--no-telemetry) ==="
foreach ($t in $tiers | Where-Object { $_.Name -in @("medium", "large") }) {
    $calDir = Join-Path $RootOut "calibration\$($t.Name)"
    $profCsv = Join-Path $calDir "profiling_results.csv"
    $compatCsv = Join-Path $calDir "compatibility_matrix.csv"

    foreach ($strat in $t.Order) {
        $noTelDir = Join-Path $RootOut "no_telemetry\$($t.Name)\$strat"
        New-Item -ItemType Directory -Force -Path $noTelDir | Out-Null
        $runId = "p6_notel_$($t.Name)_$strat"

        Write-Host "[NoTelemetry][$($t.Name)][$strat] Executing..."
        & $GpuManager --exec $strat --config $t.Config --warmup $Warmup --reps $Reps --no-telemetry `
            --profile-csv $profCsv --compat-csv $compatCsv --run-id $runId --output-dir $noTelDir
        if ($LASTEXITCODE -ne 0) { throw "No-telemetry run failed for $($t.Name)/$strat" }
    }
}

Write-Host "=== Phase 6 Step 4: Heuristic Threshold Sensitivity Sweep ==="
$slowThresholds = @("1.15", "1.25", "1.35", "1.50")
$impThresholds  = @("0.0", "2.5", "5.0", "10.0")

foreach ($t in $tiers) {
    $calDir = Join-Path $RootOut "calibration\$($t.Name)"
    $profCsv = Join-Path $calDir "profiling_results.csv"
    $compatCsv = Join-Path $calDir "compatibility_matrix.csv"

    foreach ($sVal in $slowThresholds) {
        $sTag = $sVal.Replace(".", "_")
        $outDir = Join-Path $RootOut "sensitivity\$($t.Name)\slow_$sTag"
        New-Item -ItemType Directory -Force -Path $outDir | Out-Null
        $runId = "p6_sens_$($t.Name)_slow_$sTag"

        Write-Host "[Sensitivity][$($t.Name)] max_slowdown=$sVal, min_improvement=5.0..."
        & $GpuManager --exec heuristic --config $t.Config --warmup $Warmup --reps $Reps --no-telemetry `
            --max-slowdown $sVal --min-improvement 5.0 --profile-csv $profCsv --compat-csv $compatCsv `
            --run-id $runId --output-dir $outDir
        if ($LASTEXITCODE -ne 0) { throw "Sensitivity slow=$sVal failed for $($t.Name)" }
    }

    foreach ($iVal in $impThresholds) {
        $iTag = $iVal.Replace(".", "_")
        $outDir = Join-Path $RootOut "sensitivity\$($t.Name)\imp_$iTag"
        New-Item -ItemType Directory -Force -Path $outDir | Out-Null
        $runId = "p6_sens_$($t.Name)_imp_$iTag"

        Write-Host "[Sensitivity][$($t.Name)] max_slowdown=1.50, min_improvement=$iVal..."
        & $GpuManager --exec heuristic --config $t.Config --warmup $Warmup --reps $Reps --no-telemetry `
            --max-slowdown 1.50 --min-improvement $iVal --profile-csv $profCsv --compat-csv $compatCsv `
            --run-id $runId --output-dir $outDir
        if ($LASTEXITCODE -ne 0) { throw "Sensitivity imp=$iVal failed for $($t.Name)" }
    }
}

Write-Host "Phase 6 experiments completed successfully."
