# Limitations and Future Work

## 1. Current System Limitations

1. **SM Wave Saturation on Large Grids**:
   Our RTX 5060 Ti has 36 SMs. Because our `large` workloads launch `1,024`–`65,535` thread blocks at `83.33%`–`100%` theoretical SM occupancy, co-locating them causes block-wave queuing rather than unused-SM backfill, leading to `12.17x–33.18x` tail slowdowns under uncontrolled concurrency.

2. **Pairwise-Only Greedy Scope**:
   `HeuristicScheduler` evaluates 2-workload pairs (`CO_LOCATE`) greedily using calibrated pairwise compatibility data. Pairwise interference measurements do not capture 3-way or 4-way contention nonlinearities.

3. **Calibration Outlier Sensitivity**:
   Static arithmetic-mean calibration can be skewed by single-repetition WDDM latency spikes (observed on `reduction_small`, where a `0.244 ms` calibration spike led to an optimistic `+5.06%` predicted gain vs evaluation sequential).

4. **Windows WDDM, Pageable Memory & Single Copy Engine**:
   - `cudaDeviceProp::asyncEngineCount = 1` on RTX 5060 Ti limits simultaneous H2D/D2H transfers.
   - Host buffers use pageable `std::vector<float>`, preventing full asynchronous DMA overlap across streams and introducing occasional host-side WDDM jitter.

5. **NVML Sampling Granularity & Telemetry Overhead**:
   - `nvmlDeviceGetUtilizationRates` reports device-wide driver-windowed averages that lag sub-10 ms kernels.
   - Windows' default `15.625 ms` timer tick causes `GpuTelemetrySession::stop()` thread joins to contribute `28.15–41.10 ms` of host-side `telemetry_overhead_ms` when telemetry is enabled.

6. **Nsight Compute Hardware Counter Access (`ERR_NVGPUCTRPERM`)**:
   Live SM/DRAM hardware counters (`sm__throughput`, `dram__throughput`, `sm__warps_active`) could not be collected on this non-admin Windows token; derived operational intensity and effective bandwidth are used as calculated alternatives without fabricating hardware-counter values.

---

## 2. Future Work

1. **Pinned Host Memory (`cudaHostAlloc`) & Multi-Stage Streams**: Replace pageable host vectors with pinned memory to measure true asynchronous H2D/kernel/D2H pipelining across streams.
2. **Robust Calibration Statistics**: Use median and interquartile-range (IQR) baselines instead of raw arithmetic means to immunize compatibility predictions against WDDM outliers.
3. **Runtime Feedback & Adaptive Re-calibration**: Update compatibility table entries online when `ExecutionManager` detects repeated prediction-versus-actual slowdown discrepancies.
4. **Under-Saturated / Small-Grid Multi-Tenancy**: Evaluate workloads explicitly sized below 36 SMs (e.g., persistent inference micro-batches) where true spatial SM sharing is unsaturated.
5. **Hardware Counter Cross-Validation**: Enable NVIDIA GPU Performance Counters in NVIDIA Control Panel to correlate Nsight Compute `SpeedOfLight` and `Occupancy` hardware metrics with our heuristic decisions.
