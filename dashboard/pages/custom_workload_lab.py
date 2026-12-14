"""Page 4: Custom Workload Lab (User-Uploaded Datasets on Real CUDA Kernels & Schedulers)."""

from __future__ import annotations

import io
import json
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from backend.analytics import build_live_comparison_df
from backend.config import DEFAULT_EXE_PATH, DEFAULT_HEURISTIC_POLICY
from backend.dataset_loader import (
    PRESET_CONV_KERNELS,
    SUPPORTED_IMAGE_SCALINGS,
    CustomWorkloadSpec,
    DatasetValidationError,
    build_custom_conv2d_spec,
    build_custom_matmul_spec,
    build_custom_reduction_spec,
    build_custom_vecadd_spec,
    parse_csv_numeric_2d,
    parse_csv_vector_1d,
    parse_grayscale_image,
    query_available_vram_bytes,
    validate_vram_budget,
)
from backend.executor import (
    SubprocessExecutionResult,
    run_custom_scheduler_comparison,
    run_custom_scheduler_experiment,
    run_custom_workload_single,
)
from components.charts import (
    fig_custom_matrix_heatmap,
    fig_custom_single_timing,
    fig_custom_timing_breakdown,
    fig_custom_vector_plot,
    fig_live_scheduler_bars,
    fig_live_slowdown_bars,
)
from components.metric_cards import render_kpi_card
from components.status import badge_html, render_provenance_banner
from components.tables import render_csv_download, render_json_download


OP_LABELS = {
    "matmul": "Matrix Multiplication (C = A x B)",
    "conv2d": "2D Convolution (Zero-Padded Spatial Filter)",
    "vecadd": "Vector Addition (C[i] = A[i] + B[i])",
    "reduction": "Parallel Reduction (Sum Over Vector)",
}


def _array_to_csv_bytes(arr: np.ndarray, header_prefix: str = "c") -> bytes:
    df = pd.DataFrame(arr)
    if arr.ndim == 2:
        df.columns = [f"{header_prefix}{i}" for i in range(arr.shape[1])]
    else:
        df.columns = [header_prefix]
    return df.to_csv(index=False).encode("utf-8")


def _sample_grayscale_png_bytes(height: int = 16, width: int = 16) -> bytes:
    ys = np.linspace(0, 255, height, dtype=np.float32)[:, None]
    xs = np.linspace(0, 255, width, dtype=np.float32)[None, :]
    checker = ((np.arange(height)[:, None] // 4 + np.arange(width)[None, :] // 4) % 2) * 60.0
    img = np.clip(0.4 * ys + 0.4 * xs + checker, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def _render_sample_downloads(op_key: str, key_prefix: str) -> None:
    with st.expander("Sample Datasets (Download or Test Quickly)"):
        if op_key == "matmul":
            a = np.arange(1, 25, dtype=np.float32).reshape(4, 6) * 0.25
            b = np.arange(1, 19, dtype=np.float32).reshape(6, 3) * 0.5
            c1, c2 = st.columns(2)
            c1.download_button(
                "Download Sample Matrix A (4x6 CSV)",
                data=_array_to_csv_bytes(a, "a"),
                file_name="sample_matrix_a_4x6.csv",
                mime="text/csv",
                key=f"{key_prefix}_dl_mm_a",
            )
            c2.download_button(
                "Download Sample Matrix B (6x3 CSV)",
                data=_array_to_csv_bytes(b, "b"),
                file_name="sample_matrix_b_6x3.csv",
                mime="text/csv",
                key=f"{key_prefix}_dl_mm_b",
            )
        elif op_key == "conv2d":
            img_bytes = _sample_grayscale_png_bytes(16, 16)
            mat_csv = _array_to_csv_bytes(np.arange(1, 65, dtype=np.float32).reshape(8, 8), "px")
            flt_csv = _array_to_csv_bytes(PRESET_CONV_KERNELS["Sobel Horizontal (3x3)"], "k")
            c1, c2, c3 = st.columns(3)
            c1.download_button(
                "Download Sample Grayscale PNG (16x16)",
                data=img_bytes,
                file_name="sample_grayscale_16x16.png",
                mime="image/png",
                key=f"{key_prefix}_dl_cv_png",
            )
            c2.download_button(
                "Download Sample Input CSV (8x8)",
                data=mat_csv,
                file_name="sample_conv_input_8x8.csv",
                mime="text/csv",
                key=f"{key_prefix}_dl_cv_csv",
            )
            c3.download_button(
                "Download Sample Filter CSV (3x3)",
                data=flt_csv,
                file_name="sample_conv_kernel_3x3.csv",
                mime="text/csv",
                key=f"{key_prefix}_dl_cv_flt",
            )
        elif op_key == "vecadd":
            va = np.linspace(1.0, 64.0, 64, dtype=np.float32)
            vb = np.linspace(0.5, 32.0, 64, dtype=np.float32)
            c1, c2 = st.columns(2)
            c1.download_button(
                "Download Sample Vector A (64 CSV)",
                data=_array_to_csv_bytes(va, "vec_a"),
                file_name="sample_vec_a_64.csv",
                mime="text/csv",
                key=f"{key_prefix}_dl_va_a",
            )
            c2.download_button(
                "Download Sample Vector B (64 CSV)",
                data=_array_to_csv_bytes(vb, "vec_b"),
                file_name="sample_vec_b_64.csv",
                mime="text/csv",
                key=f"{key_prefix}_dl_va_b",
            )
        else:
            vr = np.linspace(0.5, 65.0, 65, dtype=np.float32)
            st.download_button(
                "Download Sample Reduction Vector (65 elements CSV)",
                data=_array_to_csv_bytes(vr, "val"),
                file_name="sample_reduction_65.csv",
                mime="text/csv",
                key=f"{key_prefix}_dl_rd_a",
            )


def _preview_array_stats(label: str, arr: np.ndarray, meta: Dict[str, Any]) -> None:
    stats = meta.get("stats", {})
    shape_txt = " x ".join(str(x) for x in arr.shape)
    extra = []
    if meta.get("has_header"):
        extra.append("Header detected")
    if meta.get("image_scaling"):
        extra.append(f"Scaling: {meta['image_scaling']}")
    extra_txt = " | ".join(extra) if extra else "Raw CSV numeric"
    st.markdown(
        f"**{label}** (`{meta.get('filename', '')}`) — Shape: `{shape_txt}` | Dtype: `float32` | {extra_txt}  \n"
        f"Min: `{stats.get('min', float(np.min(arr))):.4f}` | Max: `{stats.get('max', float(np.max(arr))):.4f}` | "
        f"Mean: `{stats.get('mean', float(np.mean(arr))):.4f}`"
    )
    if arr.ndim == 2:
        st.dataframe(pd.DataFrame(arr[:8, :8]), width="stretch", height=160)
    else:
        st.dataframe(pd.DataFrame({"value (preview)": arr[:12]}), width="stretch", height=160)


def _render_operation_builder(key_prefix: str, default_op_index: int = 0) -> Optional[CustomWorkloadSpec]:
    """Shared interactive uploader, validator, and preview builder for Tab 1 & Tab 2."""
    c_op, c_id, c_sample = st.columns([1.6, 1.2, 1.2])
    with c_op:
        op_key = st.selectbox(
            "CUDA Operation",
            list(OP_LABELS.keys()),
            index=default_op_index,
            format_func=lambda k: OP_LABELS[k],
            key=f"{key_prefix}_op",
        )
    with c_id:
        workload_id = st.text_input(
            "Workload ID",
            value=f"custom_{op_key}",
            key=f"{key_prefix}_wid",
        )
    with c_sample:
        use_sample = st.checkbox(
            "Use Built-in Sample Inputs",
            value=False,
            help="Quickly test with deterministic sample data if you haven't uploaded your own CSV/image yet.",
            key=f"{key_prefix}_use_sample",
        )

    _render_sample_downloads(op_key, key_prefix)

    spec: Optional[CustomWorkloadSpec] = None
    try:
        if op_key == "matmul":
            if use_sample:
                a_bytes = _array_to_csv_bytes(np.arange(1, 25, dtype=np.float32).reshape(4, 6) * 0.25, "a")
                b_bytes = _array_to_csv_bytes(np.arange(1, 19, dtype=np.float32).reshape(6, 3) * 0.5, "b")
                a_name, b_name = "sample_matrix_a_4x6.csv", "sample_matrix_b_6x3.csv"
            else:
                u1, u2 = st.columns(2)
                up_a = u1.file_uploader("Upload Matrix A (CSV)", type=["csv"], key=f"{key_prefix}_mm_a")
                up_b = u2.file_uploader("Upload Matrix B (CSV)", type=["csv"], key=f"{key_prefix}_mm_b")
                if not up_a or not up_b:
                    st.info("Upload both Matrix A and Matrix B CSV files (columns of A must equal rows of B).")
                    return None
                a_bytes, a_name = up_a.getvalue(), up_a.name
                b_bytes, b_name = up_b.getvalue(), up_b.name

            arr_a, meta_a = parse_csv_numeric_2d(a_bytes, a_name)
            arr_b, meta_b = parse_csv_numeric_2d(b_bytes, b_name)
            spec = build_custom_matmul_spec(workload_id, arr_a, meta_a, arr_b, meta_b)
            p1, p2 = st.columns(2)
            with p1:
                _preview_array_stats("Matrix A", arr_a, meta_a)
            with p2:
                _preview_array_stats("Matrix B", arr_b, meta_b)

        elif op_key == "conv2d":
            c_src, c_scale, c_flt_src = st.columns([1.1, 1.1, 1.2])
            with c_src:
                in_mode = st.radio(
                    "Input Data Type",
                    ["Grayscale Image (PNG/JPG/BMP)", "2D Numerical Matrix (CSV)"],
                    key=f"{key_prefix}_cv_inmode",
                )
            with c_scale:
                img_scaling = st.selectbox(
                    "Grayscale Image Scaling",
                    list(SUPPORTED_IMAGE_SCALINGS),
                    index=0,
                    disabled=(in_mode != "Grayscale Image (PNG/JPG/BMP)"),
                    help="Default is normalized [0, 1] float32; optional raw [0, 255].",
                    key=f"{key_prefix}_cv_scale",
                )
            with c_flt_src:
                flt_mode = st.radio(
                    "Convolution Kernel Source",
                    ["Preset + Editable Kernel", "Upload Kernel CSV"],
                    key=f"{key_prefix}_cv_fltmode",
                )

            if use_sample:
                if in_mode == "Grayscale Image (PNG/JPG/BMP)":
                    arr_in, meta_in = parse_grayscale_image(
                        _sample_grayscale_png_bytes(16, 16), "sample_grayscale_16x16.png", scaling=img_scaling
                    )
                else:
                    mat_bytes = _array_to_csv_bytes(np.arange(1, 65, dtype=np.float32).reshape(8, 8), "px")
                    arr_in, meta_in = parse_csv_numeric_2d(mat_bytes, "sample_conv_input_8x8.csv")
            else:
                if in_mode == "Grayscale Image (PNG/JPG/BMP)":
                    up_img = st.file_uploader(
                        "Upload Grayscale/Color Image (converted to grayscale L)",
                        type=["png", "jpg", "jpeg", "bmp"],
                        key=f"{key_prefix}_cv_up_img",
                    )
                    if not up_img:
                        st.info("Upload a PNG/JPG/BMP image or switch to 2D Matrix CSV.")
                        return None
                    arr_in, meta_in = parse_grayscale_image(up_img.getvalue(), up_img.name, scaling=img_scaling)
                else:
                    up_csv = st.file_uploader("Upload 2D Input Matrix (CSV)", type=["csv"], key=f"{key_prefix}_cv_up_csv")
                    if not up_csv:
                        st.info("Upload a 2D numerical CSV matrix.")
                        return None
                    arr_in, meta_in = parse_csv_numeric_2d(up_csv.getvalue(), up_csv.name)

            if flt_mode == "Upload Kernel CSV" and not use_sample:
                up_flt = st.file_uploader("Upload Filter Kernel (CSV)", type=["csv"], key=f"{key_prefix}_cv_up_flt")
                if not up_flt:
                    st.info("Upload a 2D filter kernel CSV or switch to Preset Kernel.")
                    return None
                base_flt, meta_flt = parse_csv_numeric_2d(up_flt.getvalue(), up_flt.name)
            else:
                preset_name = st.selectbox(
                    "Preset Convolution Kernel",
                    list(PRESET_CONV_KERNELS.keys()),
                    index=2,
                    key=f"{key_prefix}_cv_preset",
                )
                base_flt = PRESET_CONV_KERNELS[preset_name].copy()
                meta_flt = {
                    "filename": f"preset:{preset_name}",
                    "source_kind": "preset",
                    "has_header": False,
                    "image_scaling": None,
                }

            st.markdown("**Editable Convolution Kernel Matrix**")
            edited_df = st.data_editor(
                pd.DataFrame(base_flt.astype(float)),
                key=f"{key_prefix}_cv_editor_{base_flt.shape}_{meta_flt['filename']}",
                width="stretch",
            )
            # Re-validate edited values strictly through parse_csv_numeric_2d so NaN/empty/Inf edits are rejected cleanly
            edited_csv_bytes = edited_df.to_csv(index=False, header=False).encode("utf-8")
            arr_flt, edited_meta = parse_csv_numeric_2d(edited_csv_bytes, meta_flt["filename"])
            meta_flt["stats"] = edited_meta["stats"]
            meta_flt["shape"] = edited_meta["shape"]

            spec = build_custom_conv2d_spec(workload_id, arr_in, meta_in, arr_flt, meta_flt)
            p1, p2 = st.columns(2)
            with p1:
                _preview_array_stats("Conv2D Input", arr_in, meta_in)
            with p2:
                _preview_array_stats("Filter Kernel", arr_flt, meta_flt)

        elif op_key == "vecadd":
            if use_sample:
                va_bytes = _array_to_csv_bytes(np.linspace(1.0, 64.0, 64, dtype=np.float32), "vec_a")
                vb_bytes = _array_to_csv_bytes(np.linspace(0.5, 32.0, 64, dtype=np.float32), "vec_b")
                va_name, vb_name = "sample_vec_a_64.csv", "sample_vec_b_64.csv"
            else:
                u1, u2 = st.columns(2)
                up_va = u1.file_uploader("Upload Vector A (CSV, 1xN or Nx1)", type=["csv"], key=f"{key_prefix}_va_a")
                up_vb = u2.file_uploader("Upload Vector B (CSV, 1xN or Nx1)", type=["csv"], key=f"{key_prefix}_va_b")
                if not up_va or not up_vb:
                    st.info("Upload both Vector A and Vector B CSV files of equal length.")
                    return None
                va_bytes, va_name = up_va.getvalue(), up_va.name
                vb_bytes, vb_name = up_vb.getvalue(), up_vb.name

            vec_a, meta_a = parse_csv_vector_1d(va_bytes, va_name)
            vec_b, meta_b = parse_csv_vector_1d(vb_bytes, vb_name)
            spec = build_custom_vecadd_spec(workload_id, vec_a, meta_a, vec_b, meta_b)
            p1, p2 = st.columns(2)
            with p1:
                _preview_array_stats("Vector A", vec_a, meta_a)
            with p2:
                _preview_array_stats("Vector B", vec_b, meta_b)

        else:  # reduction
            if use_sample:
                rd_bytes = _array_to_csv_bytes(np.linspace(0.5, 65.0, 65, dtype=np.float32), "val")
                rd_name = "sample_reduction_65.csv"
            else:
                up_rd = st.file_uploader(
                    "Upload Input Vector (CSV, 1xN or Nx1; supports non-power-of-two)",
                    type=["csv"],
                    key=f"{key_prefix}_rd_a",
                )
                if not up_rd:
                    st.info("Upload a 1D numerical vector CSV file.")
                    return None
                rd_bytes, rd_name = up_rd.getvalue(), up_rd.name

            vec_r, meta_r = parse_csv_vector_1d(rd_bytes, rd_name)
            spec = build_custom_reduction_spec(workload_id, vec_r, meta_r)
            _preview_array_stats("Reduction Vector", vec_r, meta_r)

    except DatasetValidationError as exc:
        st.error(f"Dataset Validation Error: {exc}")
        return None
    except Exception as exc:
        st.error(f"Unexpected dataset parsing error: {exc}")
        return None

    return spec


def _parse_timing_ms(val_str: Any) -> float:
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)", str(val_str))
    return float(m.group(1)) if m else 0.0


def _render_single_tab() -> None:
    st.subheader("Configure & Validate Custom Dataset")
    spec = _render_operation_builder("tab1", default_op_index=0)

    if spec is not None:
        # Live Pre-Execution VRAM Check
        vram_ok = True
        vram_msg = ""
        avail_bytes = query_available_vram_bytes()
        try:
            vinfo = validate_vram_budget([spec], concurrent=False, vram_margin=0.10, available_vram_bytes=avail_bytes)
            req_mib = vinfo["required_vram_bytes"] / (1024.0 * 1024.0)
            avail_mib = (
                f"{vinfo['available_vram_bytes'] / (1024.0 * 1024.0):,.1f} MiB"
                if vinfo["available_vram_bytes"] >= 0
                else "Unavailable"
            )
            vram_msg = f"VRAM Check PASS — Estimated Buffer Footprint: {req_mib:.4f} MiB | Free GPU VRAM: {avail_mib}"
        except DatasetValidationError as vex:
            vram_ok = False
            vram_msg = str(vex)

        if vram_ok:
            st.success(vram_msg)
        else:
            st.error(f"VRAM Check FAILED: {vram_msg}")

        cfg_left, req_right = st.columns([1.35, 1.0])
        with cfg_left:
            c1, c2 = st.columns(2)
            warmup = int(c1.number_input("Warm-up Runs", min_value=0, max_value=20, value=1, step=1, key="t1_warm"))
            reps = int(c2.number_input("Repetitions", min_value=1, max_value=50, value=5, step=1, key="t1_reps"))
        with req_right:
            st.markdown(
                """
                <div class="dash-card" style="padding:14px 16px;">
                    <div style="font-size:12px;font-weight:600;text-transform:uppercase;color:var(--text-muted);margin-bottom:6px;">
                        Input requirements
                    </div>
                    <div style="font-size:12px;color:var(--text);line-height:1.45;">
                        <b>MatMul:</b> CSV A(MxK) and B(KxN) with matching K.<br>
                        <b>Conv2D:</b> PNG/JPG/BMP grayscale ([0,1] or [0,255]) or 2D CSV + filter.<br>
                        <b>VecAdd / Reduction:</b> Equal-length 1D CSV vectors; no NaN, Inf, or jagged rows.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with st.container(key="action_dock_custom"):
            d_info, d_btn = st.columns([3.0, 1.4])
            with d_info:
                st.markdown(
                    "<div style='font-size:13px;color:var(--text-muted);padding-top:10px;'>"
                    "Serializes validated <code>float32</code> buffers cleanly to an isolated run folder and validates GPU output vs. CPU."
                    "</div>",
                    unsafe_allow_html=True,
                )
            with d_btn:
                run_clicked = st.button(
                    "Run Custom CUDA Operation",
                    type="primary",
                    disabled=(not vram_ok or not DEFAULT_EXE_PATH.exists()),
                    width="stretch",
                    key="t1_run_btn",
                )

        if run_clicked:
            with st.spinner(f"Executing {spec.workload_type} ({spec.dimensions_label}) on RTX 5060 Ti..."):
                res = run_custom_workload_single(spec, warmup=warmup, reps=reps)
            st.session_state["custom_single_run"] = (spec, res)

    saved = st.session_state.get("custom_single_run")
    if saved is None:
        return

    run_spec, run_res = saved
    st.divider()
    st.subheader("Live Execution Results & CPU Validation")

    if not run_res.ok:
        render_provenance_banner("FAIL", f"Execution failed: {run_res.error_message}")
        if run_res.stderr:
            st.code(run_res.stderr, language="text")
        return

    blk = run_res.parsed_workload_reports[0] if run_res.parsed_workload_reports else {}
    val_status = blk.get("Validation status", "UNKNOWN")
    render_provenance_banner(
        "LIVE_EXECUTION",
        f"Run {run_res.run_id} completed via gpu_manager.exe | CPU Validation: {val_status} "
        f"| Max Abs Error: {blk.get('Max absolute error', 'N/A')}",
    )

    timing = {
        "alloc_ms": _parse_timing_ms(blk.get("Avg Alloc time")),
        "h2d_ms": _parse_timing_ms(blk.get("Avg H2D transfer")),
        "kernel_ms": _parse_timing_ms(blk.get("Avg Kernel time")),
        "d2h_ms": _parse_timing_ms(blk.get("Avg D2H transfer")),
        "free_ms": _parse_timing_ms(blk.get("Avg Free time")),
        "e2e_ms": _parse_timing_ms(blk.get("Avg End-to-End time")),
    }

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("H2D Transfer", f"{timing['h2d_ms']:.4f} ms")
    m2.metric("Kernel Time", f"{timing['kernel_ms']:.4f} ms")
    m3.metric("D2H Transfer", f"{timing['d2h_ms']:.4f} ms")
    m4.metric("End-to-End", f"{timing['e2e_ms']:.4f} ms")
    m5.metric("CPU Validation", f"{val_status} ({blk.get('Max absolute error', 'N/A')})")

    ch_col, out_col = st.columns(2)
    with ch_col:
        st.plotly_chart(
            fig_custom_single_timing(timing, f"Stage Timing Breakdown ({run_spec.workload_type})"),
            width="stretch",
        )
        st.caption(
            "What this shows: Separates PCIe host-to-device/device-to-host data transfer overhead from pure CUDA kernel compute time (CUDA Events) and full wall-clock End-to-End latency."
        )

    out_entry = run_res.custom_outputs.get(run_spec.workload_id)
    with out_col:
        if out_entry is not None:
            out_arr = out_entry["array"]
            if run_spec.workload_type == "matmul":
                st.plotly_chart(
                    fig_custom_matrix_heatmap(out_arr, f"GPU Result Matrix C ({out_arr.shape[0]}x{out_arr.shape[1]})"),
                    width="stretch",
                )
                st.caption("What this shows: Heatmap of the output matrix C computed on the GPU and validated against CPU reference.")
            elif run_spec.workload_type == "vecadd":
                st.plotly_chart(
                    fig_custom_vector_plot(run_spec.input_a, run_spec.input_b, out_arr, "GPU Vector Addition C = A + B"),
                    width="stretch",
                )
                st.caption("What this shows: Input vectors A and B compared against their element-wise GPU sum C.")
            elif run_spec.workload_type == "reduction":
                scalar_val = out_entry["scalar"]
                render_kpi_card(
                    "GPU Parallel Reduction Sum (float64)",
                    f"{scalar_val:.6f}",
                    f"Computed over {run_spec.num_elements} float32 inputs | CPU Validation: {val_status}",
                    badge_label=val_status,
                    badge_tone="live" if val_status == "PASS" else "fail",
                    accent_color="var(--teal)",
                )
                st.plotly_chart(
                    fig_custom_vector_plot(run_spec.input_a, None, None, "Uploaded Reduction Input Values"),
                    width="stretch",
                )
                st.caption("What this shows: Uploaded input elements summed on GPU using double-precision tree accumulation.")
        else:
            st.info("No binary output was returned.")

    if run_spec.workload_type == "conv2d" and out_entry is not None:
        st.subheader("2D Convolution Before vs. After Visualization")
        g1, g2 = st.columns(2)
        with g1:
            st.plotly_chart(
                fig_custom_matrix_heatmap(run_spec.input_a, "Input Matrix / Image", colorscale="gray"),
                width="stretch",
            )
            st.caption("What this shows: Uploaded 2D input matrix or grayscale image prior to filtering.")
        with g2:
            st.plotly_chart(
                fig_custom_matrix_heatmap(out_entry["array"], "GPU Convolved Output", colorscale="gray"),
                width="stretch",
            )
            st.caption("What this shows: Spatial convolution output computed on the GPU with zero-padded boundaries.")

    if out_entry is not None:
        dl1, dl2 = st.columns(2)
        with dl1:
            if out_entry["array"].ndim <= 2:
                out_df = pd.DataFrame(out_entry["array"])
                render_csv_download(out_df, f"{run_spec.workload_id}_output.csv", "Download GPU Output CSV", key="t1_dl_out")
        with dl2:
            render_json_download(run_res.custom_metadata, f"{run_spec.workload_id}_metadata.json", "Download Run Metadata JSON", key="t1_dl_meta")


def _build_default_sample_pair() -> List[CustomWorkloadSpec]:
    a, am = parse_csv_numeric_2d(_array_to_csv_bytes(np.arange(1, 25, dtype=np.float32).reshape(4, 6) * 0.25, "a"), "sample_a.csv")
    b, bm = parse_csv_numeric_2d(_array_to_csv_bytes(np.arange(1, 19, dtype=np.float32).reshape(6, 3) * 0.5, "b"), "sample_b.csv")
    va, vam = parse_csv_vector_1d(_array_to_csv_bytes(np.linspace(1.0, 64.0, 64, dtype=np.float32), "va"), "sample_va.csv")
    vb, vbm = parse_csv_vector_1d(_array_to_csv_bytes(np.linspace(0.5, 32.0, 64, dtype=np.float32), "vb"), "sample_vb.csv")
    return [
        build_custom_matmul_spec("suite_matmul_1", a, am, b, bm),
        build_custom_vecadd_spec("suite_vecadd_2", va, vam, vb, vbm),
    ]


def _render_multi_suite_tab() -> None:
    st.subheader("Step 1: Build suite")
    if "custom_suite_queue" not in st.session_state:
        st.session_state["custom_suite_queue"] = []

    queue: List[CustomWorkloadSpec] = st.session_state["custom_suite_queue"]

    with st.expander("Configure & Add a Custom Workload to Queue", expanded=(len(queue) < 2)):
        cand_spec = _render_operation_builder("tab2", default_op_index=min(len(queue), 3))
        b_add, b_sample = st.columns([1.2, 1.2])
        with b_add:
            if st.button("Add Workload to Suite", disabled=(cand_spec is None or len(queue) >= 4), width="stretch", key="t2_add_btn"):
                if cand_spec is not None:
                    existing_ids = {s.workload_id for s in queue}
                    if cand_spec.workload_id in existing_ids:
                        cand_spec.workload_id = f"{cand_spec.workload_id}_{len(queue) + 1}"
                    queue.append(cand_spec)
                    st.rerun()
        with b_sample:
            if st.button("Load Sample Custom Pair (MatMul + VecAdd)", width="stretch", key="t2_sample_pair_btn"):
                st.session_state["custom_suite_queue"] = _build_default_sample_pair()
                st.rerun()

    if not queue:
        st.info("Add 2 to 4 custom workloads above (or load the sample pair) to compare Sequential, Concurrent, and Heuristic schedulers.")
        return

    q_rows = []
    for i, s in enumerate(queue):
        q_rows.append({
            "#": i + 1,
            "Workload ID": s.workload_id,
            "Operation": s.workload_type,
            "Dimensions": s.dimensions_label,
            "Image Scaling": s.metadata.get("image_scaling") or "N/A",
            "Output Dtype": s.output_dtype,
            "Est. VRAM (MiB)": round(s.estimated_vram_bytes / (1024.0 * 1024.0), 4),
        })
    st.dataframe(pd.DataFrame(q_rows), width="stretch", hide_index=True)

    c_rm1, c_rm2 = st.columns([1, 3])
    if c_rm1.button("Clear Suite Queue", width="stretch", key="t2_clear_btn"):
        st.session_state["custom_suite_queue"] = []
        st.session_state.pop("custom_suite_results", None)
        st.rerun()

    # Combined VRAM Check across Concurrent (all) vs Sequential (max single)
    vram_ok = True
    avail_bytes = query_available_vram_bytes()
    try:
        conc_v = validate_vram_budget(queue, concurrent=True, vram_margin=0.10, available_vram_bytes=avail_bytes)
        seq_v = validate_vram_budget(queue, concurrent=False, vram_margin=0.10, available_vram_bytes=avail_bytes)
        avail_txt = (
            f"{conc_v['available_vram_bytes'] / (1024.0 * 1024.0):,.1f} MiB"
            if conc_v["available_vram_bytes"] >= 0
            else "Unavailable"
        )
        c_rm2.success(
            f"Combined Concurrent VRAM: {conc_v['required_vram_bytes'] / (1024.0 * 1024.0):.4f} MiB | "
            f"Max Sequential VRAM: {seq_v['required_vram_bytes'] / (1024.0 * 1024.0):.4f} MiB | Free GPU VRAM: {avail_txt}"
        )
    except DatasetValidationError as vex:
        vram_ok = False
        c_rm2.error(f"Batch VRAM Check FAILED: {vex}")

    if len(queue) < 2:
        st.warning("Queue at least 2 workloads to run pairwise co-location & scheduler comparison.")
        return

    st.subheader("Step 2: Compare")
    s1, s2, s3, s4 = st.columns([1, 1, 1.3, 1.3])
    warmup = int(s1.number_input("Warm-up Runs", min_value=0, max_value=20, value=1, step=1, key="t2_warm"))
    reps = int(s2.number_input("Repetitions", min_value=1, max_value=50, value=3, step=1, key="t2_reps"))
    calibrate = s3.checkbox(
        "Enable Custom Calibration",
        value=True,
        help="Measures solo baselines and pairwise compatibility using your exact uploaded binaries before scheduling.",
        key="t2_cal",
    )
    enable_tel = s4.checkbox(
        "Enable NVML Telemetry",
        value=False,
        help="Unchecked omits ~28-41 ms NVML setup/join overhead from host makespan.",
        key="t2_tel",
    )

    with st.expander("Heuristic Policy Thresholds (Unchanged Defaults)"):
        h1, h2, h3, h4 = st.columns(4)
        max_slowdown = float(h1.number_input("Max Slowdown (x)", 1.0, 5.0, float(DEFAULT_HEURISTIC_POLICY["max_slowdown"]), 0.05, key="t2_ms"))
        min_imp = float(h2.number_input("Min Gain (%)", 0.0, 50.0, float(DEFAULT_HEURISTIC_POLICY["min_improvement"]), 0.5, key="t2_mi"))
        vram_margin = float(h3.number_input("VRAM Margin", 0.0, 0.90, float(DEFAULT_HEURISTIC_POLICY["vram_margin"]), 0.05, key="t2_vm"))
        metric_target = h4.selectbox("Target Metric", ["kernel", "end_to_end"], index=0, key="t2_met")
        use_zero_cal = st.checkbox(
            "Zero-Calibration Predictor (Skip pairwise calibration for unseen shapes)",
            value=False,
            key="t2_zcal",
            help="Predicts contention from CUDA kernel attributes & SM waves instead of pre-running pairwise calibration.",
        )

    with st.container(key="action_dock_custom_cmp"):
        btn1, btn2, btn3, btn4 = st.columns([1, 1, 1, 1.35])
    can_run = vram_ok and DEFAULT_EXE_PATH.exists()

    def _exec_single_strat(strat_key: str) -> None:
        with st.spinner(f"Executing custom suite under {strat_key} scheduler..."):
            res = run_custom_scheduler_experiment(
                specs=queue,
                strategy=strat_key,
                warmup=warmup,
                reps=reps,
                enable_telemetry=enable_tel,
                calibrate=(calibrate and not use_zero_cal),
                max_slowdown=max_slowdown,
                min_improvement=min_imp,
                vram_margin=vram_margin,
                metric=metric_target,
                zero_cal=use_zero_cal,
            )
        cur = st.session_state.get("custom_suite_results", {})
        cur[strat_key] = res
        st.session_state["custom_suite_results"] = cur

    if btn1.button("Run Sequential", disabled=not can_run, width="stretch", key="t2_btn_seq"):
        _exec_single_strat("sequential")
    if btn2.button("Run Concurrent", disabled=not can_run, width="stretch", key="t2_btn_conc"):
        _exec_single_strat("concurrent")
    if btn3.button("Run Heuristic", disabled=not can_run, width="stretch", key="t2_btn_heur"):
        _exec_single_strat("heuristic")
    if btn4.button("Compare All 3 Strategies", type="primary", disabled=not can_run, width="stretch", key="t2_btn_all"):
        with st.spinner("Calibrating & comparing Sequential, Concurrent, and Heuristic on identical uploaded inputs..."):
            all_res = run_custom_scheduler_comparison(
                specs=queue,
                warmup=warmup,
                reps=reps,
                enable_telemetry=enable_tel,
                calibrate=(calibrate and not use_zero_cal),
                max_slowdown=max_slowdown,
                min_improvement=min_imp,
                vram_margin=vram_margin,
                metric=metric_target,
                zero_cal=use_zero_cal,
            )
        st.session_state["custom_suite_results"] = all_res

    results: Dict[str, SubprocessExecutionResult] = st.session_state.get("custom_suite_results", {})
    if not results:
        return

    st.divider()
    st.subheader("Live Custom Comparison & Transfer Breakdown")
    failures = [f"{k}: {v.error_message}" for k, v in results.items() if not v.ok]
    if failures:
        render_provenance_banner("FAIL", " | ".join(failures))
        for k, v in results.items():
            if not v.ok and v.stderr:
                st.code(f"[{k} stderr]\n{v.stderr}", language="text")

    comp_df = build_live_comparison_df(results)
    if comp_df.empty:
        return

    render_provenance_banner(
        "LIVE_EXECUTION",
        f"Executed {len(comp_df)} scheduler run(s) using identical uploaded binary inputs in isolated directories under results/dashboard_runs/.",
    )

    show_cols = [
        "strategy", "kernel_makespan_ms", "host_makespan_ms", "avg_kernel_slowdown",
        "max_kernel_slowdown", "host_throughput_wps", "device_peak_vram_mib",
        "hardware_overlap", "all_validated",
    ]
    st.dataframe(comp_df[show_cols], width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            fig_live_scheduler_bars(comp_df, "kernel_makespan_ms", "kernel_makespan_stddev_ms", "Kernel Makespan (ms)", "Kernel Makespan (ms)"),
            width="stretch",
        )
        st.caption("What this shows: Total GPU kernel execution duration across your custom workloads (lower is faster).")
    with c2:
        st.plotly_chart(fig_live_slowdown_bars(comp_df), width="stretch")
        st.caption("What this shows: Worst workload kernel slowdown vs. solo baseline (1.0x = no interference). Heuristic aims to stay below 1.35x.")

    # Pick heuristic or latest available records for transfer-vs-kernel breakdown & decisions
    rep_key = "heuristic" if "heuristic" in results and results["heuristic"].ok else next(iter(results.keys()))
    rep_res = results[rep_key]
    if not rep_res.records_df.empty:
        st.plotly_chart(
            fig_custom_timing_breakdown(rep_res.records_df, f"Stage Timing Breakdown ({rep_res.report_json.get('scheduler_name', rep_key)})"),
            width="stretch",
        )
        st.caption(
            "What this shows: Per-workload breakdown separating H2D/D2H PCIe data transfer and Alloc/Free host overhead from pure GPU Kernel execution."
        )

    if "heuristic" in results and results["heuristic"].ok and results["heuristic"].report_json:
        decisions = results["heuristic"].report_json.get("decisions", [])
        if decisions:
            st.subheader("Heuristic Scheduling Decisions (CO_LOCATE / REJECT_PAIR)")
            st.dataframe(pd.DataFrame(decisions), width="stretch", hide_index=True)

    dl1, dl2, dl3 = st.columns(3)
    with dl1:
        render_csv_download(rep_res.records_df, f"{rep_res.run_id}_records.csv", "Download Execution CSV", key="t2_dl_csv")
    with dl2:
        render_json_download(rep_res.report_json, f"{rep_res.run_id}_report.json", "Download Execution JSON", key="t2_dl_json")
    with dl3:
        render_json_download(rep_res.custom_metadata, f"{rep_res.run_id}_metadata.json", "Download Custom Metadata JSON", key="t2_dl_meta")


def render() -> None:
    st.title("Custom Workload Lab")
    st.caption(
        "Upload custom CSV matrices, vectors, or grayscale images and execute real CUDA kernels & schedulers on your RTX 5060 Ti."
    )

    if not DEFAULT_EXE_PATH.exists():
        render_provenance_banner(
            "UNAVAILABLE",
            f"Compiled CUDA executable missing at '{DEFAULT_EXE_PATH}'. Build the project before executing workloads.",
        )

    tab1, tab2 = st.tabs(["Single Custom Operation", "Multi-Workload Suite & Scheduler Comparison"])
    with tab1:
        _render_single_tab()
    with tab2:
        _render_multi_suite_tab()
