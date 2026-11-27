"""Quality checks: abnormal inputs must raise the right verdict. All data here are synthetic (built in memory
from tests/data/map_sample.csv, itself synthetic); no measured data are used or stored."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pl_io import read_pl
from pl_qc import (QCLimits, Check, overall, check_read, check_units, check_orientation, check_flat_top,
                   check_normalization, PASS, CAUTION, WARNING, FAIL, NOT_EVALUATED)

DATA = Path(__file__).resolve().parent / "data"
MAP = (DATA / "map_sample.csv").read_bytes()
BLANK = (DATA / "map_blank.csv").read_bytes()
SPEC = (DATA / "spectrum_ex390.csv").read_bytes()
LINES = MAP.decode().split("\r\n")
DATA_START = LINES.index("XYDATA") + 2          # first matrix row (after the excitation row)


def edit(lines):
    return "\r\n".join(lines).encode()


def statuses(checks):
    return {c.key: c.status for c in checks}


def build_map(ex, em, z, header=True):
    head = ["ORIGIN,JASCO", "XUNITS,NANOMETERS", f"FIRSTX,{em[0]}", f"LASTX,{em[-1]}", f"NPOINTS,{len(em)}", "XYDATA"] if header else []
    rows = ["," + ",".join(f"{v:g}" for v in ex)] + [f"{e:g}," + ",".join(f"{v:.6g}" for v in r) for e, r in zip(em, z)]
    return "\r\n".join(head + rows).encode()


# ------------------------------------------------------------------------------------------------ overall rule
def test_overall_is_worst_and_never_offset():
    ok = [Check("a", "a", "t", PASS, required=True)] * 5
    assert overall(ok) == PASS
    assert overall(ok + [Check("b", "b", "t", FAIL)]) == FAIL
    assert overall(ok + [Check("b", "b", "t", CAUTION), Check("c", "c", "t", WARNING)]) == WARNING
    # a required item left unevaluated stops PASS, but does not hide a worse state
    assert overall(ok + [Check("n", "n", "t", NOT_EVALUATED, required=True)]) == NOT_EVALUATED
    assert overall([Check("n", "n", "t", NOT_EVALUATED, required=True), Check("c", "c", "t", CAUTION)]) == CAUTION
    assert overall([Check("n", "n", "t", NOT_EVALUATED, required=False)] + ok) == PASS
    assert overall([]) == NOT_EVALUATED


# ------------------------------------------------------------------------------------------------- reading (A1)
def test_normal_map_passes():
    item = read_pl("m", MAP)
    s = statuses(check_read(item) + [check_units(item), check_orientation(item, QCLimits()), check_flat_top(item, QCLimits())])
    assert s == {"read_complete": PASS, "read_finite": PASS, "units": PASS, "orientation": PASS, "flat_top": PASS}


def test_truncated_file_fails_with_line():
    cut = edit(LINES[:DATA_START + 200] + [LINES[DATA_START + 200][:40]])
    item = read_pl("t", cut)                        # still readable …
    checks = check_read(item)
    assert statuses(checks)["read_complete"] == FAIL  # … but flagged
    assert f"{DATA_START + 201}" in checks[0].reason and "200/501" in checks[0].value


def test_empty_cell_fails():
    lines = list(LINES)
    cells = lines[DATA_START + 10].split(",")
    cells[5] = ""
    lines[DATA_START + 10] = ",".join(cells)
    item = read_pl("e", edit(lines))
    c = check_read(item)[0]
    assert c.status == FAIL and str(DATA_START + 11) in c.reason


def test_nan_and_inf_cells_fail_with_location():
    lines = list(LINES)
    for k, text in ((20, "nan"), (30, "inf")):
        cells = lines[DATA_START + k].split(",")
        cells[3] = text
        lines[DATA_START + k] = ",".join(cells)
    item = read_pl("n", edit(lines))
    finite = [c for c in check_read(item) if c.key == "read_finite"][0]
    assert finite.status == FAIL and finite.value == "2" and str(DATA_START + 21) in finite.reason


def test_header_range_mismatch_fails():
    item = read_pl("r", MAP.replace(b"LASTX,800.0", b"LASTX,900.0"))
    assert statuses(check_read(item))["read_complete"] == FAIL


def test_no_header_is_not_evaluated():
    item = read_pl("h", MAP[MAP.index(b"XYDATA") + len(b"XYDATA\r\n"):])
    s = statuses(check_read(item) + [check_units(item)])
    assert s["read_complete"] == NOT_EVALUATED and s["units"] == NOT_EVALUATED and s["read_finite"] == PASS


# ------------------------------------------------------------------------------------------ units & orientation
def test_wrong_unit_fails():
    item = read_pl("u", MAP.replace(b"XUNITS,NANOMETERS", b"XUNITS,1/CM"))
    assert check_units(item).status == FAIL


def test_swapped_orientation_warns():
    item = read_pl("s", MAP, transpose=True)
    assert check_orientation(item, QCLimits()).status == WARNING


def test_too_few_columns_not_evaluated():
    ex, em = np.array([300.0, 310.0, 320.0]), np.arange(300.0, 801.0)
    z = 10 + 1000 * np.exp(-((em[:, None] - ex[None, :]) / 5) ** 2)
    assert check_orientation(read_pl("f", build_map(ex, em, z)), QCLimits()).status == NOT_EVALUATED


def test_flat_top_cautions_on_clipped_band():
    ex, em = np.arange(300.0, 451.0, 10.0), np.arange(250.0, 801.0)
    scatter = 1e5 * np.exp(-((em[:, None] - ex[None, :]) / 12) ** 2)
    clipped = np.minimum(scatter, 5e3) + 10                          # a detector that saturates at 5000
    assert check_flat_top(read_pl("c", build_map(ex, em, clipped)), QCLimits()).status == CAUTION
    assert check_flat_top(read_pl("c", build_map(ex, em, scatter / 20 + 10)), QCLimits()).status == PASS


# ---------------------------------------------------------------------------------------------- normalisation
def test_normalization_rules():
    x = np.arange(400.0, 701.0)
    peak = 100 * np.exp(-((x - 612) / 8) ** 2) + 1
    gap = np.zeros(len(x), bool)
    c, d = check_normalization("p", x, peak, gap, (400, 700), QCLimits())
    assert c.status == PASS and d == pytest.approx(101.0)
    edge = peak + 500 * np.exp(-((x - 460) / 3) ** 2)
    gap_edge = (x >= 430) & (x <= 457)
    edge[gap_edge] = np.nan
    assert check_normalization("p", x, edge, gap_edge, (400, 700), QCLimits())[0].status == WARNING
    assert check_normalization("p", x, x - 1000, gap, (400, 700), QCLimits()) == (check_normalization("p", x, x - 1000, gap, (400, 700), QCLimits())[0], None)
    assert check_normalization("p", x, np.zeros(len(x)), gap, (400, 700), QCLimits())[0].status == FAIL      # zero division avoided
    assert check_normalization("p", x, np.full(len(x), np.nan), gap, (400, 700), QCLimits())[0].status == FAIL


# --------------------------------------------------------------------------------------------- the app (AppTest)
def run_app(files, blanks=None, **state):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.session_state["_files"] = files
    if blanks:
        at.session_state["_blank_files"] = blanks
    for k, v in state.items():
        at.session_state[k] = v
    at.run()
    assert not at.exception, at.exception
    return at


def qc(at):
    quality = at.session_state["_qc"]
    return quality["overall"], {(c["key"], c["target"]): c["status"] for c in quality["checks"]}


def test_app_normal_map_is_pass():
    at = run_app({"m.csv": MAP}, mode="map")
    assert qc(at)[0] == PASS


def test_app_known_band_recovered():
    """Theory: blank-subtracted slice at λex = 390 nm is a Gaussian of height 300 at 612 nm on zero background."""
    at = run_app({"m.csv": MAP}, {"b.csv": BLANK}, mode="emission", ex_slices="390")
    record = at.session_state["_record"]
    assert record["quality"]["overall"] == PASS
    csv = at.session_state["_table_csv"].decode("utf-8-sig").splitlines()
    values = {float(r.split(",")[0]): float(r.split(",")[1]) for r in csv[1:] if r.split(",")[1] != ""}
    top = max(values, key=values.get)
    assert top == 612 and values[top] == pytest.approx(300 * np.exp(0), abs=0.01)
    assert len(record["inputs"][0]["sha256"]) == 64 and record["blank"][0]["name"] == "b.csv"


def test_app_damaged_file_excluded_and_no_figure():
    lines = list(LINES)
    lines[DATA_START + 50] = lines[DATA_START + 50].rsplit(",", 3)[0]
    at = run_app({"bad.csv": edit(lines)}, mode="map")
    assert "_preview_png" not in at.session_state and len(at.sidebar.error) == 1 and len(at.main.error) == 1
    # a good file alongside: figure made, the bad file listed, result named _QC-FAIL
    at = run_app({"bad.csv": edit(lines), "m.csv": MAP}, mode="emission", ex_slices="390")
    overall_status, items = qc(at)
    assert overall_status == FAIL and items[("read_complete", "bad.csv")] == FAIL
    assert any(e["step"] in ("除外", "Excluded") for e in at.session_state["_record"]["processing"])


def test_app_wrong_unit_excluded():
    at = run_app({"u.csv": MAP.replace(b"XUNITS,NANOMETERS", b"XUNITS,1/CM")}, mode="map")
    assert "_preview_png" not in at.session_state


def test_app_swapped_reading_warns():
    at = run_app({"m.csv": MAP}, mode="map", transpose=True)
    assert qc(at)[0] == WARNING


def test_app_blank_narrower_and_extra_blank():
    narrow = build_map(np.arange(300.0, 451.0, 10.0), np.arange(300.0, 801.0), np.full((501, 16), 20.0))
    at = run_app({"m.csv": MAP}, {"narrow.csv": narrow, "b.csv": BLANK}, mode="emission", ex_slices="390")
    _, items = qc(at)
    assert items[("blank", "m.csv")] == WARNING                     # 250–290 nm excitation not covered (first blank used)
    reason = [c for c in at.session_state["_qc"]["checks"] if c["key"] == "blank"][0]["reason"]
    assert "b.csv" in reason                                       # the unused blank is named


def test_app_noisy_negative_on_log_scale():
    item = read_pl("m", MAP)
    rng = np.random.default_rng(0)
    noisy = build_map(item.ex, item.em, item.z + rng.normal(0, 30, item.z.shape))
    at = run_app({"noisy.csv": noisy}, {"b.csv": BLANK}, mode="map")
    overall_status, items = qc(at)
    assert items[("nonpositive", "noisy.csv")] == CAUTION and items[("orientation", "noisy.csv")] == PASS
    assert overall_status == CAUTION


def test_app_outlier_passes_through_unchanged():
    item = read_pl("m", MAP)
    z = item.z.copy()
    z[312, 14] = 1e9                                             # λem 612, λex 390
    at = run_app({"spike.csv": build_map(item.ex, item.em, z)}, mode="emission", ex_slices="390", remove_scatter=False)
    rows = at.session_state["_table_csv"].decode("utf-8-sig").splitlines()
    assert any(r.startswith("612.0,") and float(r.split(",")[1]) == 1e9 for r in rows)   # not removed or smoothed


def test_app_normalization_fail_and_warning():
    item = read_pl("m", MAP)
    at = run_app({"neg.csv": build_map(item.ex, item.em, -item.z)}, mode="emission", ex_slices="390", normalize=True)
    overall_status, items = qc(at)
    assert overall_status == FAIL
    assert at.session_state["_record"]["settings"]["normalize_applied"] is False
    at = run_app({"m.csv": MAP}, mode="emission", ex_slices="300", normalize=True)     # max beside the 2nd-order band
    assert qc(at)[1][("normalization", "300 nm")] == WARNING


def test_app_duplicate_labels_and_interpolation_flags():
    at = run_app({"m.csv": MAP}, mode="emission", ex_slices="390, 392", scatter_fill="interpolate")
    header = at.session_state["_table_csv"].decode("utf-8-sig").splitlines()[0].split(",")
    assert "390 nm" in header and "390 nm (2)" in header
    assert "390 nm [interpolated]" in header and "390 nm (2) [interpolated]" in header
    steps = [e["step"] for e in at.session_state["_record"]["processing"]]
    assert "除いた部分の補間" in steps and "CSV の列名" in steps


def test_app_overflow_values_do_not_crash():
    item = read_pl("m", MAP)
    at = run_app({"big.csv": build_map(item.ex, item.em, item.z * 1e300)}, mode="map")
    assert "_preview_png" in at.session_state


def test_app_same_input_same_output():
    a = run_app({"m.csv": MAP}, {"b.csv": BLANK}, mode="emission", ex_slices="390, 254", slice_width=5.0)
    b = run_app({"m.csv": MAP}, {"b.csv": BLANK}, mode="emission", ex_slices="390, 254", slice_width=5.0)
    assert a.session_state["_table_csv"] == b.session_state["_table_csv"]
    ra, rb = a.session_state["_record"], b.session_state["_record"]
    assert {k: v for k, v in ra.items() if k != "created"} == {k: v for k, v in rb.items() if k != "created"}
