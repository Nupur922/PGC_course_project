"""Live GPU hardware telemetry via NVML (with nvidia-smi fallback and graceful UNAVAILABLE state)."""

from __future__ import annotations

import re
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from backend.config import DEFAULT_EXE_PATH


@dataclass
class LiveGpuTelemetry:
    telemetry_state: str  # "LIVE" or "UNAVAILABLE"
    source: str
    timestamp_iso: str
    device_name: str
    driver_version: str
    vram_total_mib: Optional[float]
    vram_used_mib: Optional[float]
    vram_free_mib: Optional[float]
    vram_used_pct: Optional[float]
    gpu_util_pct: Optional[float]
    mem_util_pct: Optional[float]
    temperature_c: Optional[float]
    power_w: Optional[float]
    power_limit_w: Optional[float]
    error_message: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _unavailable_telemetry(reason: str) -> LiveGpuTelemetry:
    return LiveGpuTelemetry(
        telemetry_state="UNAVAILABLE",
        source="Unavailable",
        timestamp_iso=datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S"),
        device_name="Unavailable",
        driver_version="Unavailable",
        vram_total_mib=None,
        vram_used_mib=None,
        vram_free_mib=None,
        vram_used_pct=None,
        gpu_util_pct=None,
        mem_util_pct=None,
        temperature_c=None,
        power_w=None,
        power_limit_w=None,
        error_message=reason,
    )


def poll_live_telemetry(device_index: int = 0) -> LiveGpuTelemetry:
    """Queries live device-level GPU telemetry using NVML (never fabricates values)."""
    now_str = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")

    # 1. Primary path: pynvml (nvidia-ml-py)
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8", errors="replace")
            driver = pynvml.nvmlSystemGetDriverVersion()
            if isinstance(driver, bytes):
                driver = driver.decode("utf-8", errors="replace")

            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            total_mib = float(mem.total) / (1024.0 * 1024.0)
            used_mib = float(mem.used) / (1024.0 * 1024.0)
            free_mib = float(mem.free) / (1024.0 * 1024.0)
            used_pct = (used_mib / total_mib * 100.0) if total_mib > 0 else None

            gpu_util = None
            mem_util = None
            try:
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                gpu_util = float(util.gpu)
                mem_util = float(util.memory)
            except Exception:
                pass

            temp_c = None
            try:
                temp_c = float(
                    pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
                )
            except Exception:
                pass

            power_w = None
            try:
                power_w = float(pynvml.nvmlDeviceGetPowerUsage(handle)) / 1000.0
            except Exception:
                pass

            power_limit_w = None
            try:
                power_limit_w = float(pynvml.nvmlDeviceGetPowerManagementLimit(handle)) / 1000.0
            except Exception:
                pass

            return LiveGpuTelemetry(
                telemetry_state="LIVE",
                source="NVML (nvidia-ml-py)",
                timestamp_iso=now_str,
                device_name=str(name),
                driver_version=str(driver),
                vram_total_mib=round(total_mib, 2),
                vram_used_mib=round(used_mib, 2),
                vram_free_mib=round(free_mib, 2),
                vram_used_pct=round(used_pct, 2) if used_pct is not None else None,
                gpu_util_pct=gpu_util,
                mem_util_pct=mem_util,
                temperature_c=temp_c,
                power_w=round(power_w, 2) if power_w is not None else None,
                power_limit_w=round(power_limit_w, 2) if power_limit_w is not None else None,
            )
        finally:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
    except Exception as nvml_err:
        nvml_reason = str(nvml_err)

    # 2. Fallback path: nvidia-smi CLI
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                f"--id={device_index}",
                "--query-gpu=name,driver_version,memory.total,memory.used,memory.free,utilization.gpu,utilization.memory,temperature.gpu,power.draw,power.limit",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 10:
                def parse_opt(val: str) -> Optional[float]:
                    if not val or val in {"[N/A]", "N/A", "[Not Supported]"}:
                        return None
                    try:
                        return float(val)
                    except ValueError:
                        return None

                total_m = parse_opt(parts[2])
                used_m = parse_opt(parts[3])
                free_m = parse_opt(parts[4])
                used_pct = (
                    round((used_m / total_m) * 100.0, 2)
                    if (total_m and used_m is not None)
                    else None
                )
                return LiveGpuTelemetry(
                    telemetry_state="LIVE",
                    source="nvidia-smi",
                    timestamp_iso=now_str,
                    device_name=parts[0],
                    driver_version=parts[1],
                    vram_total_mib=total_m,
                    vram_used_mib=used_m,
                    vram_free_mib=free_m,
                    vram_used_pct=used_pct,
                    gpu_util_pct=parse_opt(parts[5]),
                    mem_util_pct=parse_opt(parts[6]),
                    temperature_c=parse_opt(parts[7]),
                    power_w=parse_opt(parts[8]),
                    power_limit_w=parse_opt(parts[9]),
                )
    except Exception as smi_err:
        return _unavailable_telemetry(f"NVML failed ({nvml_reason}); nvidia-smi failed ({smi_err})")

    return _unavailable_telemetry(f"NVML unavailable ({nvml_reason})")


def query_cuda_device_info(exe_path: Path = DEFAULT_EXE_PATH) -> Dict[str, str]:
    """Queries static CUDA device properties via gpu_manager.exe --device-info."""
    if not exe_path.exists():
        return {"status": "UNAVAILABLE", "error": f"Executable not found: {exe_path}"}

    try:
        proc = subprocess.run(
            [str(exe_path), "--device-info"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode != 0:
            return {
                "status": "UNAVAILABLE",
                "error": proc.stderr.strip() or proc.stdout.strip() or f"Exit code {proc.returncode}",
            }

        parsed: Dict[str, str] = {"status": "LIVE"}
        for line in proc.stdout.splitlines():
            m = re.match(r"^\s*([^:]+?)\s*:\s*(.+?)\s*$", line)
            if m:
                parsed[m.group(1).strip()] = m.group(2).strip()
        return parsed
    except Exception as exc:
        return {"status": "UNAVAILABLE", "error": str(exc)}
