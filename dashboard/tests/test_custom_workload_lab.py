"""Unit and live GPU integration tests for Custom Workload Lab backend (Step 2)."""

from __future__ import annotations

import io
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

DASHBOARD_DIR = Path(__file__).resolve().parents[1]
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

from backend.analytics import build_live_comparison_df
from backend.config import DASHBOARD_RUNS_DIR, PHASE6_DIR
from backend.dataset_loader import (
    PRESET_CONV_KERNELS,
    CustomWorkloadSpec,
    DatasetValidationError,
    build_custom_conv2d_spec,
    build_custom_matmul_spec,
    build_custom_reduction_spec,
    build_custom_vecadd_spec,
    load_custom_output_array,
    parse_csv_numeric_2d,
    parse_csv_vector_1d,
    parse_grayscale_image,
    serialize_custom_inputs,
    validate_vram_budget,
    write_custom_manifest_and_metadata,
)
from backend.executor import (
    run_custom_scheduler_comparison,
    run_custom_scheduler_experiment,
    run_custom_workload_single,
)


def _make_png_bytes(arr_u8: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr_u8, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def test_csv_parsing_with_and_without_headers_and_vectors() -> None:
    arr_no_hdr, meta_no_hdr = parse_csv_numeric_2d("1.0, 2.5, -3.0\n4, 5.5, 6\n", "no_hdr.csv")
    assert arr_no_hdr.shape == (2, 3)
    assert arr_no_hdr.dtype == np.float32
    assert meta_no_hdr["has_header"] is False
    assert np.allclose(arr_no_hdr, [[1.0, 2.5, -3.0], [4.0, 5.5, 6.0]])

    arr_hdr, meta_hdr = parse_csv_numeric_2d("\ufeffc1, c2\n10.0, 20.0\n30.0, 40.0\n", "hdr.csv")
    assert arr_hdr.shape == (2, 2)
    assert meta_hdr["has_header"] is True
    assert meta_hdr["headers"] == ["c1", "c2"]
    assert np.allclose(arr_hdr, [[10.0, 20.0], [30.0, 40.0]])

    vec_col, _ = parse_csv_vector_1d("val\n1.5\n2.5\n3.5\n", "col_vec.csv")
    assert vec_col.shape == (3,)
    assert np.allclose(vec_col, [1.5, 2.5, 3.5])

    vec_row, _ = parse_csv_vector_1d("1.0, 2.0, 3.0, 4.0\n", "row_vec.csv")
    assert vec_row.shape == (4,)
    assert np.allclose(vec_row, [1.0, 2.0, 3.0, 4.0])


@pytest.mark.parametrize(
    "bad_csv",
    [
        "",
        "   \n",
        "col_a,col_b\n",  # header only
        "1.0,,3.0\n4.0,5.0,6.0\n",  # empty cell
        "1.0,abc\n2.0,3.0\n",  # partial header/non-numeric mixed with numeric in row 0? Actually row0=['1.0','abc'], row1=['2.0','3.0'] -> wait: header check! Let's check below!
        "1.0,2.0\n3.0,NaN\n",  # NaN
        "1.0,2.0\nInf,4.0\n",  # Inf
        "1.0,2.0\n-Infinity,4.0\n",  # -Inf
        "1.0,2.0\n3.0\n",  # jagged row
        "1.0,2.0\n\n3.0,4.0\n",  # blank row inside CSV
        "1e45,2.0\n",  # float32 overflow
    ],
)
def test_csv_rejects_invalid_contents(bad_csv: str) -> None:
    if bad_csv == "1.0,abc\n2.0,3.0\n":
        # Explicit non-numeric data inside body must also be rejected cleanly
        bad_csv = "1.0,2.0\n3.0,abc\n"
    with pytest.raises(DatasetValidationError):
        parse_csv_numeric_2d(bad_csv, "bad.csv")


def test_vector_rejects_2d_matrix() -> None:
    with pytest.raises(DatasetValidationError):
        parse_csv_vector_1d("1,2\n3,4\n", "not_a_vector.csv")


def test_grayscale_image_scaling_default_and_raw() -> None:
    img_u8 = np.array([[0, 255], [51, 102]], dtype=np.uint8)
    png_bytes = _make_png_bytes(img_u8)

    norm_arr, norm_meta = parse_grayscale_image(png_bytes, "sample.png")
    assert norm_arr.shape == (2, 2)
    assert norm_arr.dtype == np.float32
    assert norm_meta["image_scaling"] == "normalized_0_1"
    assert np.allclose(norm_arr, [[0.0, 1.0], [51.0 / 255.0, 102.0 / 255.0]], atol=1e-5)

    raw_arr, raw_meta = parse_grayscale_image(png_bytes, "sample.png", scaling="raw_0_255")
    assert raw_meta["image_scaling"] == "raw_0_255"
    assert np.allclose(raw_arr, [[0.0, 255.0], [51.0, 102.0]], atol=1e-5)

    with pytest.raises(DatasetValidationError):
        parse_grayscale_image(png_bytes, "sample.png", scaling="invalid_mode")

    with pytest.raises(DatasetValidationError):
        parse_grayscale_image(b"not_an_image_bytes", "broken.png")


def test_incompatible_dimensions_and_vram_limits() -> None:
    a = np.ones((2, 3), dtype=np.float32)
    b_bad = np.ones((4, 2), dtype=np.float32)
    with pytest.raises(DatasetValidationError):
        build_custom_matmul_spec("mm_bad", a, {"filename": "a.csv"}, b_bad, {"filename": "b.csv"})

    va = np.ones((5,), dtype=np.float32)
    vb_bad = np.ones((6,), dtype=np.float32)
    with pytest.raises(DatasetValidationError):
        build_custom_vecadd_spec("va_bad", va, {"filename": "va.csv"}, vb_bad, {"filename": "vb.csv"})

    b_ok = np.ones((3, 4), dtype=np.float32)
    mm_ok = build_custom_matmul_spec("mm_ok", a, {"filename": "a.csv"}, b_ok, {"filename": "b.csv"})
    assert mm_ok.estimated_vram_bytes == (2 * 3 + 3 * 4 + 2 * 4) * 4

    with pytest.raises(DatasetValidationError):
        validate_vram_budget([mm_ok], concurrent=False, vram_margin=0.10, available_vram_bytes=64)

    res_fail = run_custom_workload_single(mm_ok, warmup=1, reps=1, available_vram_bytes=64)
    assert res_fail.ok is False
    assert "vram" in res_fail.error_message.lower()


def test_serialization_metadata_and_output_deserialization(tmp_path: Path) -> None:
    img, meta_in = parse_grayscale_image(
        _make_png_bytes(np.array([[0, 128, 255], [64, 192, 32], [10, 20, 30]], dtype=np.uint8)),
        "tile.png",
        scaling="normalized_0_1",
    )
    flt = PRESET_CONV_KERNELS["Identity (3x3)"]
    conv_spec = build_custom_conv2d_spec(
        "conv_test", img, meta_in, flt, {"filename": "preset_identity.csv", "source_kind": "preset"}
    )
    red_spec = build_custom_reduction_spec("red_test", np.array([1.0, 2.5, 3.5], dtype=np.float32), {"filename": "r.csv"})

    in_paths = serialize_custom_inputs([conv_spec, red_spec], tmp_path / "inputs")
    manifest, meta_path, _ = write_custom_manifest_and_metadata(
        [conv_spec, red_spec], in_paths, tmp_path, run_id="unit_meta_run", warmup=1, reps=2
    )
    assert manifest.exists()
    meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta_obj["run_id"] == "unit_meta_run"
    assert meta_obj["workloads"][0]["image_scaling"] == "normalized_0_1"
    assert meta_obj["workloads"][0]["output_dtype"] == "float32"
    assert meta_obj["workloads"][1]["output_dtype"] == "float64"

    # Simulated float32 & float64 outputs
    f32_out = tmp_path / "f32.bin"
    img.astype("<f4").tofile(f32_out)
    sc32, arr32 = load_custom_output_array(f32_out, "conv2d", (3, 3))
    assert sc32 is None and arr32.dtype == np.float32 and np.allclose(arr32, img)

    f64_out = tmp_path / "f64.bin"
    np.array([7.0], dtype="<f8").tofile(f64_out)
    sc64, arr64 = load_custom_output_array(f64_out, "reduction", (1,))
    assert abs(sc64 - 7.0) < 1e-12 and arr64.dtype == np.float64


def test_live_custom_single_and_multi_workload_schedulers() -> None:
    created_dirs = []
    before_phase6_mtimes = {p: p.stat().st_mtime for p in PHASE6_DIR.rglob("*.csv")}
    try:
        # 1. Build 4 custom workloads from parsed CSV & grayscale image inputs
        a_arr, a_meta = parse_csv_numeric_2d("a,b,c\n1,2,3\n4,5,6\n", "mat_a.csv")
        b_arr, b_meta = parse_csv_numeric_2d("7,8\n9,10\n11,12\n", "mat_b.csv")
        mm_spec = build_custom_matmul_spec("c_matmul", a_arr, a_meta, b_arr, b_meta)

        img_u8 = np.array([[0, 128, 255, 64], [10, 20, 30, 40], [50, 60, 70, 80], [90, 100, 110, 120]], dtype=np.uint8)
        img_arr, img_meta = parse_grayscale_image(_make_png_bytes(img_u8), "patch.png", scaling="normalized_0_1")
        flt = PRESET_CONV_KERNELS["Identity (3x3)"]
        conv_spec = build_custom_conv2d_spec("c_conv", img_arr, img_meta, flt, {"filename": "identity.csv"})

        va_arr, va_meta = parse_csv_vector_1d("1.5, -2.0, 3.25, 4.0, 5.5\n", "vec_a.csv")
        vb_arr, vb_meta = parse_csv_vector_1d("2.5,  6.0,-1.25, 0.5, 4.5\n", "vec_b.csv")
        vec_spec = build_custom_vecadd_spec("c_vecadd", va_arr, va_meta, vb_arr, vb_meta)

        rd_arr, rd_meta = parse_csv_vector_1d("x\n1.5\n2.5\n3.0\n4.0\n5.0\n6.0\n7.0\n", "red.csv")
        red_spec = build_custom_reduction_spec("c_red", rd_arr, rd_meta)

        # 2. Individual custom workload execution checks
        for spec, check_fn in [
            (mm_spec, lambda out: np.allclose(out["array"], [[58.0, 64.0], [139.0, 154.0]], atol=1e-4)),
            (conv_spec, lambda out: np.allclose(out["array"], img_arr, atol=1e-4)),
            (vec_spec, lambda out: np.allclose(out["array"], va_arr + vb_arr, atol=1e-5)),
            (red_spec, lambda out: out["scalar"] is not None and abs(out["scalar"] - 29.0) < 1e-6),
        ]:
            res = run_custom_workload_single(spec, warmup=1, reps=2)
            if res.output_dir:
                created_dirs.append(res.output_dir)
            assert res.ok is True, f"{spec.workload_id} failed: {res.error_message}"
            assert res.parsed_workload_reports[0].get("Validation status") == "PASS"
            assert spec.workload_id in res.custom_outputs
            assert check_fn(res.custom_outputs[spec.workload_id])

        # 3. Multi-workload custom suite across all 3 schedulers + calibration on identical inputs
        specs = [mm_spec, conv_spec, vec_spec, red_spec]
        comp = run_custom_scheduler_comparison(
            specs=specs,
            warmup=1,
            reps=2,
            enable_telemetry=False,
            calibrate=True,
        )
        assert set(comp.keys()) == {"sequential", "concurrent", "heuristic"}

        bundle_parent = None
        for strat, s_res in comp.items():
            assert s_res.ok is True, f"{strat} failed: {s_res.error_message}"
            assert s_res.output_dir is not None
            bundle_parent = s_res.output_dir.parent
            rep = s_res.report_json
            assert rep is not None
            assert rep["all_succeeded"] is True
            assert rep["all_validated"] is True
            assert len(rep["records"]) == 4
            for rec in rep["records"]:
                assert "h2d_time_ms" in rec and "kernel_time_ms" in rec and "d2h_time_ms" in rec
                assert "host_total_time_ms" in rec and "workload_vram_bytes" in rec
            assert np.allclose(s_res.custom_outputs["c_matmul"]["array"], [[58.0, 64.0], [139.0, 154.0]], atol=1e-4)
            assert abs(s_res.custom_outputs["c_red"]["scalar"] - 29.0) < 1e-6

        if bundle_parent is not None:
            created_dirs.append(bundle_parent)
            assert (bundle_parent / "calibration" / "profiling_results.csv").exists()
            assert (bundle_parent / "calibration" / "compatibility_matrix.csv").exists()

        comp_df = build_live_comparison_df(comp)
        assert len(comp_df) == 3

        # 4. Unavailable executable handling on custom scheduler
        missing_res = run_custom_scheduler_experiment(
            specs=[mm_spec],
            strategy="sequential",
            exe_path=Path("C:/missing_cuda_bin/gpu_manager.exe"),
            calibrate=False,
        )
        if missing_res.output_dir:
            created_dirs.append(missing_res.output_dir)
        assert missing_res.ok is False

        # 5. Historical CSV integrity check
        for p, old_mtime in before_phase6_mtimes.items():
            assert p.stat().st_mtime == old_mtime
    finally:
        for d in created_dirs:
            if d.exists() and (DASHBOARD_RUNS_DIR in d.parents or d.parent == DASHBOARD_RUNS_DIR):
                shutil.rmtree(d, ignore_errors=True)


def test_streamlit_custom_workload_lab_ui_and_all_pages() -> None:
    from streamlit.testing.v1 import AppTest

    before_runs = set(DASHBOARD_RUNS_DIR.iterdir()) if DASHBOARD_RUNS_DIR.exists() else set()
    try:
        app_path = DASHBOARD_DIR / "app.py"
        at = AppTest.from_file(str(app_path), default_timeout=60)
        at.run()
        assert not at.exception

        expected_pages = [
            "Overview",
            "Live GPU Monitor",
            "Run Workloads",
            "Custom Workload Lab",
            "Compare Schedulers",
            "Research Results",
            "Execution Logs",
        ]
        assert list(at.sidebar.radio[0].options) == expected_pages
        for page_name in expected_pages:
            at.sidebar.radio[0].set_value(page_name).run()
            assert not at.exception, f"Page '{page_name}' raised exception: {at.exception}"

        # Test Custom Workload Lab Tab 1 across all 4 operations + live GPU execution
        at.sidebar.radio[0].set_value("Custom Workload Lab").run()
        assert [t.label for t in at.tabs] == [
            "Single Custom Operation",
            "Multi-Workload Suite & Scheduler Comparison",
        ]
        cb_sample = [c for c in at.checkbox if c.key == "tab1_use_sample"][0]
        cb_sample.set_value(True).run()
        assert not at.exception

        for op_key in ("matmul", "conv2d", "vecadd", "reduction"):
            op_sb = [s for s in at.selectbox if s.key == "tab1_op"][0]
            op_sb.set_value(op_key).run()
            assert not at.exception, f"UI selection failed for {op_key}: {at.exception}"
            assert not at.error, f"Unexpected UI error for {op_key}: {[e.value for e in at.error]}"
            assert any("VRAM Check PASS" in s.value for s in at.success)

            run_btn = [b for b in at.button if b.key == "t1_run_btn"][0]
            run_btn.click().run()
            assert not at.exception, f"UI execution failed for {op_key}: {at.exception}"
            spec_saved, res_saved = at.session_state["custom_single_run"]
            assert spec_saved.workload_type == op_key
            assert res_saved.ok is True
            assert res_saved.parsed_workload_reports[0].get("Validation status") == "PASS"

        # Test Tab 2: load sample pair and run Compare All 3 Strategies
        sample_pair_btn = [b for b in at.button if b.key == "t2_sample_pair_btn"][0]
        sample_pair_btn.click().run()
        assert not at.exception
        assert len(at.session_state["custom_suite_queue"]) == 2

        cmp_btn = [b for b in at.button if b.key == "t2_btn_all"][0]
        cmp_btn.click().run()
        assert not at.exception, f"Tab 2 comparison raised: {at.exception}"
        suite_res = at.session_state["custom_suite_results"]
        assert set(suite_res.keys()) == {"sequential", "concurrent", "heuristic"}
        for strat, sres in suite_res.items():
            assert sres.ok is True, f"UI {strat} failed: {sres.error_message}"
            assert sres.report_json is not None and sres.report_json["all_validated"] is True
    finally:
        if DASHBOARD_RUNS_DIR.exists():
            after_runs = set(DASHBOARD_RUNS_DIR.iterdir())
            for d in after_runs - before_runs:
                if d.is_dir():
                    shutil.rmtree(d, ignore_errors=True)
