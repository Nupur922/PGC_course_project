"""CSV & grayscale image parsing, strict numeric/dimension/VRAM validation,
binary float32 serialization, and GPU output deserialization for Custom Workload Lab.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, IO, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image

from backend.config import DEFAULT_EXE_PATH
from backend.gpu_monitor import poll_live_telemetry, query_cuda_device_info


SUPPORTED_IMAGE_SCALINGS = ("normalized_0_1", "raw_0_255")

PRESET_CONV_KERNELS: Dict[str, np.ndarray] = {
    "Identity (3x3)": np.array(
        [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32
    ),
    "Box Blur (3x3)": np.full((3, 3), 1.0 / 9.0, dtype=np.float32),
    "Gaussian Blur (3x3)": np.array(
        [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]], dtype=np.float32
    )
    / np.float32(16.0),
    "Edge Detect (3x3)": np.array(
        [[-1.0, -1.0, -1.0], [-1.0, 8.0, -1.0], [-1.0, -1.0, -1.0]], dtype=np.float32
    ),
    "Sharpen (3x3)": np.array(
        [[0.0, -1.0, 0.0], [-1.0, 5.0, -1.0], [0.0, -1.0, 0.0]], dtype=np.float32
    ),
    "Sobel Horizontal (3x3)": np.array(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=np.float32
    ),
}

_NON_HEADER_INVALID_TOKENS = {
    "",
    "nan",
    "+nan",
    "-nan",
    "inf",
    "+inf",
    "-inf",
    "infinity",
    "+infinity",
    "-infinity",
    "na",
    "n/a",
    "null",
    "none",
}


class DatasetValidationError(ValueError):
    """Raised when an uploaded dataset fails format, numeric, dimension, or VRAM checks."""


@dataclass
class CustomWorkloadSpec:
    workload_id: str
    workload_type: str  # "matmul" | "conv2d" | "vecadd" | "reduction"
    input_a: np.ndarray
    input_b: Optional[np.ndarray]
    m: int = 0
    k: int = 0
    n: int = 0
    height: int = 0
    width: int = 0
    kernel_height: int = 0
    kernel_width: int = 0
    num_elements: int = 0
    estimated_vram_bytes: int = 0
    output_shape: Tuple[int, ...] = ()
    output_dtype: str = "float32"
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def dimensions_label(self) -> str:
        if self.workload_type == "matmul":
            return f"{self.m}x{self.k} * {self.k}x{self.n}"
        if self.workload_type == "conv2d":
            return f"{self.height}x{self.width} * {self.kernel_height}x{self.kernel_width}"
        return f"{self.num_elements} elements"


def sanitize_workload_id(raw_id: str, fallback: str = "custom_wl") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", (raw_id or "").strip()).strip("_")
    return cleaned or fallback


def _read_raw_bytes(source: Union[bytes, bytearray, str, Path, IO[bytes], IO[str]]) -> bytes:
    if isinstance(source, (bytes, bytearray)):
        return bytes(source)
    if isinstance(source, Path):
        return source.read_bytes()
    if isinstance(source, str):
        p = Path(source)
        if p.exists() and p.is_file():
            return p.read_bytes()
        return source.encode("utf-8")
    if hasattr(source, "read"):
        data = source.read()
        if isinstance(data, str):
            return data.encode("utf-8")
        return bytes(data)
    raise DatasetValidationError(f"Unsupported upload source type: {type(source).__name__}")


def _parse_strict_float(cell: str, row_idx: int, col_idx: int, filename: str) -> float:
    tok = cell.strip()
    low = tok.lower()
    if tok == "":
        raise DatasetValidationError(
            f"{filename}: missing/empty cell at row {row_idx + 1}, column {col_idx + 1}."
        )
    if low in _NON_HEADER_INVALID_TOKENS:
        raise DatasetValidationError(
            f"{filename}: invalid value '{tok}' at row {row_idx + 1}, column {col_idx + 1}."
        )
    try:
        val = float(tok)
    except ValueError as exc:
        raise DatasetValidationError(
            f"{filename}: non-numeric value '{tok}' at row {row_idx + 1}, column {col_idx + 1}."
        ) from exc
    if not math.isfinite(val):
        raise DatasetValidationError(
            f"{filename}: non-finite value '{tok}' at row {row_idx + 1}, column {col_idx + 1}."
        )
    f32_max = float(np.finfo(np.float32).max)
    if abs(val) > f32_max:
        raise DatasetValidationError(
            f"{filename}: value '{tok}' overflows float32 range at row {row_idx + 1}, column {col_idx + 1}."
        )
    return float(np.float32(val))


def _is_likely_header_row(row0: List[str], row1: List[str]) -> bool:
    if len(row0) != len(row1) or not row0:
        return False
    cleaned0 = [c.strip() for c in row0]
    if any(c == "" or c.lower() in _NON_HEADER_INVALID_TOKENS for c in cleaned0):
        return False

    # Row 0 must contain at least one non-numeric identifier, and row 1 must be purely numeric.
    row0_all_numeric = True
    for c in cleaned0:
        try:
            v = float(c)
            if not math.isfinite(v):
                row0_all_numeric = False
        except ValueError:
            row0_all_numeric = False
            break
    if row0_all_numeric:
        return False

    for c in row1:
        tok = c.strip()
        if tok == "" or tok.lower() in _NON_HEADER_INVALID_TOKENS:
            return False
        try:
            v = float(tok)
            if not math.isfinite(v):
                return False
        except ValueError:
            return False
    return True


def _array_stats(arr: np.ndarray) -> Dict[str, float]:
    return {
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
    }


def parse_csv_numeric_2d(
    source: Union[bytes, bytearray, str, Path, IO[bytes], IO[str]],
    filename: str = "uploaded.csv",
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Parses a 2D numeric CSV (with or without headers) into a C-contiguous float32 ndarray."""
    raw = _read_raw_bytes(source)
    if not raw.strip():
        raise DatasetValidationError(f"{filename}: CSV file is empty.")

    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DatasetValidationError(f"{filename}: file is not valid UTF-8 text CSV.") from exc

    rows = list(csv.reader(io.StringIO(text)))
    if not rows:
        raise DatasetValidationError(f"{filename}: no rows found in CSV.")
    for idx, r in enumerate(rows):
        if len(r) == 0:
            raise DatasetValidationError(f"{filename}: blank/empty row found at line {idx + 1}.")

    has_header = False
    headers: List[str] = []
    data_start_idx = 0

    if len(rows) == 1:
        # Single row could be header-only (non-numeric) or a 1xN numeric row.
        # _parse_strict_float below will reject header-only CSV clearly.
        pass
    elif _is_likely_header_row(rows[0], rows[1]):
        has_header = True
        headers = [c.strip() for c in rows[0]]
        data_start_idx = 1

    data_rows = rows[data_start_idx:]
    if not data_rows:
        raise DatasetValidationError(f"{filename}: CSV contains no numeric data rows.")

    expected_cols = len(data_rows[0])
    if expected_cols == 0:
        raise DatasetValidationError(f"{filename}: CSV contains 0 columns.")

    numeric_matrix: List[List[float]] = []
    for offset, row in enumerate(data_rows):
        orig_row_idx = offset + data_start_idx
        if len(row) != expected_cols:
            raise DatasetValidationError(
                f"{filename}: jagged CSV row at line {orig_row_idx + 1} "
                f"(expected {expected_cols} columns, found {len(row)})."
            )
        numeric_matrix.append(
            [_parse_strict_float(cell, orig_row_idx, col_idx, filename) for col_idx, cell in enumerate(row)]
        )

    arr = np.asarray(numeric_matrix, dtype=np.float32, order="C")
    if arr.size == 0 or arr.ndim != 2:
        raise DatasetValidationError(f"{filename}: parsed CSV array is empty.")
    if not np.isfinite(arr).all():
        raise DatasetValidationError(f"{filename}: parsed float32 matrix contains non-finite values.")

    meta: Dict[str, Any] = {
        "filename": filename,
        "source_kind": "csv",
        "shape": [int(arr.shape[0]), int(arr.shape[1])],
        "dtype": "float32",
        "has_header": has_header,
        "headers": headers,
        "image_scaling": None,
        "stats": _array_stats(arr),
    }
    return arr, meta


def parse_csv_vector_1d(
    source: Union[bytes, bytearray, str, Path, IO[bytes], IO[str]],
    filename: str = "vector.csv",
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Parses a 1D vector CSV (single column Nx1 or single row 1xN, optional header) into 1D float32."""
    arr2d, meta = parse_csv_numeric_2d(source, filename=filename)
    rows, cols = arr2d.shape
    if rows != 1 and cols != 1:
        raise DatasetValidationError(
            f"{filename}: expected a 1D vector (1xN or Nx1), but got 2D matrix of shape {rows}x{cols}."
        )
    vec = np.ascontiguousarray(arr2d.reshape(-1), dtype=np.float32)
    meta["shape"] = [int(vec.shape[0])]
    meta["original_2d_shape"] = [int(rows), int(cols)]
    return vec, meta


def parse_grayscale_image(
    source: Union[bytes, bytearray, str, Path, IO[bytes], IO[str]],
    filename: str = "image.png",
    scaling: str = "normalized_0_1",
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Loads an uploaded image as a 2D grayscale float32 array with explicit scaling."""
    if scaling not in SUPPORTED_IMAGE_SCALINGS:
        raise DatasetValidationError(
            f"Unsupported image scaling '{scaling}'. Must be one of {SUPPORTED_IMAGE_SCALINGS}."
        )

    raw = _read_raw_bytes(source)
    if not raw:
        raise DatasetValidationError(f"{filename}: uploaded image file is empty.")

    try:
        with Image.open(io.BytesIO(raw)) as img:
            orig_mode = img.mode
            gray = img.convert("L")
            arr_u8 = np.asarray(gray, dtype=np.uint8)
    except Exception as exc:
        raise DatasetValidationError(f"{filename}: failed to decode image ({exc}).") from exc

    if arr_u8.ndim != 2 or arr_u8.shape[0] <= 0 or arr_u8.shape[1] <= 0:
        raise DatasetValidationError(f"{filename}: decoded grayscale image has invalid shape {arr_u8.shape}.")

    arr_f32 = arr_u8.astype(np.float32)
    if scaling == "normalized_0_1":
        arr_f32 = np.ascontiguousarray(arr_f32 / np.float32(255.0), dtype=np.float32)
    else:
        arr_f32 = np.ascontiguousarray(arr_f32, dtype=np.float32)

    if not np.isfinite(arr_f32).all():
        raise DatasetValidationError(f"{filename}: image contains non-finite pixel values.")

    meta: Dict[str, Any] = {
        "filename": filename,
        "source_kind": "grayscale_image",
        "original_image_mode": orig_mode,
        "shape": [int(arr_f32.shape[0]), int(arr_f32.shape[1])],
        "dtype": "float32",
        "has_header": False,
        "headers": [],
        "image_scaling": scaling,
        "stats": _array_stats(arr_f32),
    }
    return arr_f32, meta


def estimate_custom_vram_bytes(spec: CustomWorkloadSpec) -> int:
    """Exact device memory requirement matching the C++/CUDA workload estimators."""
    if spec.workload_type == "matmul":
        return int((spec.m * spec.k + spec.k * spec.n + spec.m * spec.n) * 4)
    if spec.workload_type == "conv2d":
        return int((2 * spec.height * spec.width + spec.kernel_height * spec.kernel_width) * 4)
    if spec.workload_type == "vecadd":
        return int(3 * spec.num_elements * 4)
    if spec.workload_type == "reduction":
        blocks = min((spec.num_elements + 255) // 256, 1024)
        return int(spec.num_elements * 4 + (blocks + 1) * 8)
    raise DatasetValidationError(f"Unsupported workload type '{spec.workload_type}'.")


def build_custom_matmul_spec(
    workload_id: str,
    matrix_a: np.ndarray,
    meta_a: Dict[str, Any],
    matrix_b: np.ndarray,
    meta_b: Dict[str, Any],
) -> CustomWorkloadSpec:
    if matrix_a.ndim != 2 or matrix_b.ndim != 2:
        raise DatasetValidationError("Matrix Multiplication requires two 2D matrices.")
    m, k_a = int(matrix_a.shape[0]), int(matrix_a.shape[1])
    k_b, n = int(matrix_b.shape[0]), int(matrix_b.shape[1])
    if k_a != k_b:
        raise DatasetValidationError(
            f"Incompatible matrix dimensions for MatMul: A is {m}x{k_a} (K={k_a}), "
            f"but B is {k_b}x{n} (K={k_b}). Columns of A must equal rows of B."
        )
    if m <= 0 or k_a <= 0 or n <= 0:
        raise DatasetValidationError("Matrix dimensions M, K, and N must all be > 0.")

    a_f32 = np.ascontiguousarray(matrix_a, dtype=np.float32)
    b_f32 = np.ascontiguousarray(matrix_b, dtype=np.float32)
    if not (np.isfinite(a_f32).all() and np.isfinite(b_f32).all()):
        raise DatasetValidationError("Matrix inputs contain non-finite values.")

    wid = sanitize_workload_id(workload_id, "custom_matmul")
    spec = CustomWorkloadSpec(
        workload_id=wid,
        workload_type="matmul",
        input_a=a_f32,
        input_b=b_f32,
        m=m,
        k=k_a,
        n=n,
        output_shape=(m, n),
        output_dtype="float32",
        metadata={"input_a": meta_a, "input_b": meta_b, "image_scaling": None},
    )
    spec.estimated_vram_bytes = estimate_custom_vram_bytes(spec)
    return spec


def build_custom_conv2d_spec(
    workload_id: str,
    input_2d: np.ndarray,
    meta_in: Dict[str, Any],
    filter_2d: np.ndarray,
    meta_flt: Dict[str, Any],
) -> CustomWorkloadSpec:
    if input_2d.ndim != 2 or filter_2d.ndim != 2:
        raise DatasetValidationError("2D Convolution requires a 2D input matrix/image and a 2D filter kernel.")
    h, w = int(input_2d.shape[0]), int(input_2d.shape[1])
    kh, kw = int(filter_2d.shape[0]), int(filter_2d.shape[1])
    if h <= 0 or w <= 0 or kh <= 0 or kw <= 0:
        raise DatasetValidationError("Convolution input and filter dimensions must all be > 0.")

    in_f32 = np.ascontiguousarray(input_2d, dtype=np.float32)
    flt_f32 = np.ascontiguousarray(filter_2d, dtype=np.float32)
    if not (np.isfinite(in_f32).all() and np.isfinite(flt_f32).all()):
        raise DatasetValidationError("Convolution input or filter contains non-finite values.")

    wid = sanitize_workload_id(workload_id, "custom_conv2d")
    spec = CustomWorkloadSpec(
        workload_id=wid,
        workload_type="conv2d",
        input_a=in_f32,
        input_b=flt_f32,
        height=h,
        width=w,
        kernel_height=kh,
        kernel_width=kw,
        output_shape=(h, w),
        output_dtype="float32",
        metadata={
            "input_a": meta_in,
            "input_b": meta_flt,
            "image_scaling": meta_in.get("image_scaling"),
        },
    )
    spec.estimated_vram_bytes = estimate_custom_vram_bytes(spec)
    return spec


def build_custom_vecadd_spec(
    workload_id: str,
    vec_a: np.ndarray,
    meta_a: Dict[str, Any],
    vec_b: np.ndarray,
    meta_b: Dict[str, Any],
) -> CustomWorkloadSpec:
    if vec_a.ndim != 1 or vec_b.ndim != 1:
        raise DatasetValidationError("Vector Addition requires two 1D vectors.")
    n_a, n_b = int(vec_a.shape[0]), int(vec_b.shape[0])
    if n_a != n_b:
        raise DatasetValidationError(
            f"Vector lengths do not match for Vector Addition: Vector A has {n_a} elements, "
            f"Vector B has {n_b} elements."
        )
    if n_a <= 0:
        raise DatasetValidationError("Vector length must be > 0.")

    a_f32 = np.ascontiguousarray(vec_a, dtype=np.float32)
    b_f32 = np.ascontiguousarray(vec_b, dtype=np.float32)
    if not (np.isfinite(a_f32).all() and np.isfinite(b_f32).all()):
        raise DatasetValidationError("Vector inputs contain non-finite values.")

    wid = sanitize_workload_id(workload_id, "custom_vecadd")
    spec = CustomWorkloadSpec(
        workload_id=wid,
        workload_type="vecadd",
        input_a=a_f32,
        input_b=b_f32,
        num_elements=n_a,
        output_shape=(n_a,),
        output_dtype="float32",
        metadata={"input_a": meta_a, "input_b": meta_b, "image_scaling": None},
    )
    spec.estimated_vram_bytes = estimate_custom_vram_bytes(spec)
    return spec


def build_custom_reduction_spec(
    workload_id: str,
    vec_a: np.ndarray,
    meta_a: Dict[str, Any],
) -> CustomWorkloadSpec:
    if vec_a.ndim != 1:
        raise DatasetValidationError("Parallel Reduction requires a 1D vector.")
    n_a = int(vec_a.shape[0])
    if n_a <= 0:
        raise DatasetValidationError("Reduction vector length must be > 0.")

    a_f32 = np.ascontiguousarray(vec_a, dtype=np.float32)
    if not np.isfinite(a_f32).all():
        raise DatasetValidationError("Reduction vector contains non-finite values.")

    wid = sanitize_workload_id(workload_id, "custom_reduction")
    spec = CustomWorkloadSpec(
        workload_id=wid,
        workload_type="reduction",
        input_a=a_f32,
        input_b=None,
        num_elements=n_a,
        output_shape=(1,),
        output_dtype="float64",
        metadata={"input_a": meta_a, "input_b": None, "image_scaling": None},
    )
    spec.estimated_vram_bytes = estimate_custom_vram_bytes(spec)
    return spec


def query_available_vram_bytes() -> Optional[int]:
    """Queries live free VRAM bytes via NVML or gpu_manager.exe --device-info."""
    tel = poll_live_telemetry(0)
    if tel.telemetry_state == "LIVE" and tel.vram_free_mib is not None:
        return int(tel.vram_free_mib * 1024.0 * 1024.0)

    cuda_info = query_cuda_device_info(DEFAULT_EXE_PATH)
    free_str = cuda_info.get("VRAM free  (CUDA)", "")
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*MiB", str(free_str))
    if m:
        return int(float(m.group(1)) * 1024.0 * 1024.0)
    return None


def validate_vram_budget(
    specs: Sequence[CustomWorkloadSpec],
    concurrent: bool = True,
    vram_margin: float = 0.10,
    available_vram_bytes: Optional[int] = None,
) -> Dict[str, int]:
    """Validates that estimated VRAM fits within available GPU VRAM minus margin."""
    if not specs:
        raise DatasetValidationError("At least one custom workload is required.")
    if vram_margin < 0.0 or vram_margin >= 1.0:
        raise DatasetValidationError(f"VRAM safety margin must be in [0.0, 1.0), got {vram_margin}.")

    required_bytes = (
        sum(s.estimated_vram_bytes for s in specs)
        if concurrent
        else max(s.estimated_vram_bytes for s in specs)
    )

    free_bytes = available_vram_bytes if available_vram_bytes is not None else query_available_vram_bytes()
    if free_bytes is not None:
        usable_bytes = int(float(free_bytes) * (1.0 - vram_margin))
        if required_bytes > usable_bytes:
            req_mib = required_bytes / (1024.0 * 1024.0)
            use_mib = usable_bytes / (1024.0 * 1024.0)
            raise DatasetValidationError(
                f"Estimated GPU VRAM requirement ({req_mib:.2f} MiB) exceeds usable free GPU VRAM "
                f"({use_mib:.2f} MiB after {vram_margin * 100:.0f}% margin)."
            )
    return {
        "required_vram_bytes": int(required_bytes),
        "available_vram_bytes": int(free_bytes) if free_bytes is not None else -1,
    }


def serialize_custom_inputs(
    specs: Sequence[CustomWorkloadSpec],
    inputs_dir: Path,
) -> Dict[str, Tuple[Path, Optional[Path]]]:
    """Serializes validated float32 arrays to little-endian binary files cleanly once per batch."""
    seen_ids = set()
    for s in specs:
        if s.workload_id in seen_ids:
            raise DatasetValidationError(f"Duplicate workload_id '{s.workload_id}' in custom batch.")
        seen_ids.add(s.workload_id)

    inputs_dir.mkdir(parents=True, exist_ok=True)
    written: Dict[str, Tuple[Path, Optional[Path]]] = {}
    for s in specs:
        path_a = inputs_dir / f"{s.workload_id}_a.bin"
        np.ascontiguousarray(s.input_a, dtype="<f4").tofile(path_a)
        path_b: Optional[Path] = None
        if s.input_b is not None:
            path_b = inputs_dir / f"{s.workload_id}_b.bin"
            np.ascontiguousarray(s.input_b, dtype="<f4").tofile(path_b)
        written[s.workload_id] = (path_a, path_b)
    return written


def write_custom_manifest_and_metadata(
    specs: Sequence[CustomWorkloadSpec],
    input_paths: Dict[str, Tuple[Path, Optional[Path]]],
    run_dir: Path,
    run_id: str,
    warmup: int,
    reps: int,
    settings: Optional[Dict[str, Any]] = None,
) -> Tuple[Path, Path, Dict[str, Path]]:
    """Writes 15-column custom_workloads.csv and custom_metadata.json inside run_dir."""
    run_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir = run_dir / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = run_dir / "custom_workloads.csv"
    metadata_path = run_dir / "custom_metadata.json"
    output_paths: Dict[str, Path] = {}
    workload_meta_entries: List[Dict[str, Any]] = []

    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "workload_id", "workload_type", "size_tier", "m", "k", "n",
            "height", "width", "kernel_height", "kernel_width", "num_elements",
            "repetitions", "input_a_path", "input_b_path", "output_bin_path",
        ])
        for s in specs:
            in_a, in_b = input_paths[s.workload_id]
            out_bin = outputs_dir / f"{s.workload_id}_out.bin"
            output_paths[s.workload_id] = out_bin
            writer.writerow([
                s.workload_id,
                s.workload_type,
                "custom",
                s.m,
                s.k,
                s.n,
                s.height,
                s.width,
                s.kernel_height,
                s.kernel_width,
                s.num_elements,
                reps,
                str(in_a.resolve()),
                str(in_b.resolve()) if in_b is not None else "",
                str(out_bin.resolve()),
            ])

            workload_meta_entries.append({
                "workload_id": s.workload_id,
                "workload_type": s.workload_type,
                "dimensions": s.dimensions_label,
                "m": s.m,
                "k": s.k,
                "n": s.n,
                "height": s.height,
                "width": s.width,
                "kernel_height": s.kernel_height,
                "kernel_width": s.kernel_width,
                "num_elements": s.num_elements,
                "input_dtype": "float32",
                "output_dtype": s.output_dtype,
                "output_shape": list(s.output_shape),
                "estimated_vram_bytes": s.estimated_vram_bytes,
                "image_scaling": s.metadata.get("image_scaling"),
                "input_a_meta": s.metadata.get("input_a"),
                "input_b_meta": s.metadata.get("input_b"),
                "input_a_bin": str(in_a.resolve()),
                "input_b_bin": str(in_b.resolve()) if in_b is not None else None,
                "output_bin": str(out_bin.resolve()),
            })

    metadata_payload: Dict[str, Any] = {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S %z"),
        "warmup_runs": warmup,
        "repetitions": reps,
        "total_estimated_vram_bytes": sum(s.estimated_vram_bytes for s in specs),
        "settings": settings or {},
        "workloads": workload_meta_entries,
    }
    with metadata_path.open("w", encoding="utf-8") as mf:
        json.dump(metadata_payload, mf, indent=2)

    return manifest_path, metadata_path, output_paths


def load_custom_output_array(
    output_bin_path: Path,
    workload_type: str,
    expected_shape: Tuple[int, ...],
) -> Tuple[Optional[float], np.ndarray]:
    """Deserializes GPU output binary: float64 scalar for reduction, float32 ndarray otherwise."""
    if not output_bin_path.exists():
        raise DatasetValidationError(f"Output binary not found: {output_bin_path}")

    raw_bytes = output_bin_path.stat().st_size
    if workload_type == "reduction":
        if raw_bytes != 8:
            raise DatasetValidationError(
                f"Expected 8 bytes (float64 scalar) for reduction output '{output_bin_path}', got {raw_bytes}."
            )
        arr64 = np.fromfile(output_bin_path, dtype="<f8")
        if arr64.size != 1 or not np.isfinite(arr64).all():
            raise DatasetValidationError(f"Invalid float64 scalar in reduction output '{output_bin_path}'.")
        return float(arr64[0]), arr64

    expected_elems = 1
    for d in expected_shape:
        expected_elems *= int(d)
    expected_bytes = expected_elems * 4
    if raw_bytes != expected_bytes:
        raise DatasetValidationError(
            f"Output binary size mismatch in '{output_bin_path}': expected {expected_bytes} bytes "
            f"({expected_shape} float32), got {raw_bytes} bytes."
        )
    arr32 = np.fromfile(output_bin_path, dtype="<f4").reshape(expected_shape)
    return None, arr32
