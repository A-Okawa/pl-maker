"""Readers, processing and the real UI (AppTest) for PL Maker."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pl_io import read_pl, PLParseError
from pl_processing import scatter_mask, fill_gaps, blank_on_grid, slice_at, bin_emission, normalize_max

DATA = Path(__file__).resolve().parent / "data"


def load(name, **kw):
    return read_pl(name, (DATA / name).read_bytes(), **kw)


def test_reads_map_and_spectrum():
    m = load("map_sample.csv")
    assert m.is_map and m.z.shape == (501, 21)
    assert (m.em[0], m.em[-1], m.ex[0], m.ex[-1]) == (300, 800, 250, 450)
    s = load("spectrum_ex390.csv")                       # footer after the data is ignored
    assert not s.is_map and len(s.em) == 501
    assert np.allclose(s.z, m.z[:, list(m.ex).index(390.0)], atol=1e-3)
    t = load("map_sample.csv", transpose=True)
    assert t.z.shape == (21, 501) and t.em[-1] == 450


def test_rejects_text():
    with pytest.raises(PLParseError):
        read_pl("x.csv", b"hello\nworld\n")


def test_scatter_mask_and_fill():
    m = load("map_sample.csv")
    mask = scatter_mask(m.ex, m.em, {1: 30, 2: 30, 3: 0})
    j = list(m.ex).index(300.0)
    assert set(m.em[mask[:, j]]) == set(np.arange(300, 331)) | set(np.arange(570, 631))
    z = np.where(mask, np.nan, m.z)
    # with the bands removed only the flat background and the 612 nm band remain
    assert np.nanmax(z[:, list(m.ex).index(250.0)]) < 25
    y = fill_gaps(m.em, z[:, j])
    assert np.isnan(y[:31]).all() and np.isfinite(y[31:]).all()      # the gap at the edge stays empty


def test_blank_subtraction_leaves_the_band():
    m, b = load("map_sample.csv"), load("map_blank.csv")
    d = m.z - blank_on_grid(m.ex, m.em, b.ex, b.em, b.z)
    i, j = np.unravel_index(np.argmax(d), d.shape)
    assert (m.em[i], m.ex[j]) == (612, 390) and abs(d[i, j] - 300) < 1
    coarse = blank_on_grid(m.ex, m.em, b.ex[::2], b.em[::2], b.z[::2, ::2])   # other grid: interpolated
    assert coarse.shape == m.z.shape


def test_slice_bin_normalize():
    m = load("map_sample.csv")
    y, used, n = slice_at(m.ex, m.z, 392, 0, axis=1)
    assert used == 390 and n == 1 and np.allclose(y, m.z[:, 14])
    y, used, n = slice_at(m.ex, m.z, 390, 10, axis=1)
    assert n == 3
    em, z = bin_emission(m.em, m.z, 5)
    assert z.shape == (100, 21) and em[0] == 302
    assert np.nanmax(normalize_max(m.em, m.z[:, 0])) == 1


def run_app(files, blank=None, **state):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.session_state["_files"] = {n: (DATA / n).read_bytes() if isinstance(n, str) and (DATA / n).exists() else Path(n).read_bytes() for n in files}
    if blank:
        at.session_state["_blank_files"] = {blank: (DATA / blank).read_bytes()}
    for k, v in state.items():
        at.session_state[k] = v
    at.run()
    assert not at.exception, at.exception
    return at


@pytest.mark.parametrize("mode", ["map", "emission", "excitation"])
def test_app_modes(mode):
    at = run_app(["map_sample.csv"], blank="map_blank.csv", mode=mode, ex_slices="250, 390", em_slices="612")
    assert not at.error and not at.warning
    assert at.session_state["_preview_png"][:4] == b"\x89PNG"
    at.radio(key="lang_radio").set_value("English").run()
    assert not at.exception


def test_app_spectrum_only_and_options():
    at = run_app(["spectrum_ex390.csv"])
    assert not at.exception and not at.error
    at.number_input(key="spectrum_ex_spectrum_ex390.csv").set_value(390.0).run()
    at.radio(key="scatter_fill").set_value("interpolate").run()
    at.checkbox(key="log_emission").set_value(True).run()
    at.checkbox(key="normalize").set_value(True).run()
    assert not at.exception and not at.error


def test_app_map_options():
    at = run_app(["map_sample.csv", "spectrum_ex390.csv"], mode="map")
    at.checkbox(key="swap_axes").set_value(True).run()
    at.radio(key="scatter_fill").set_value("interpolate").run()
    at.checkbox(key="log_map").set_value(False).run()
    at.selectbox(key="figure_preset").set_value("double").run()
    assert not at.exception and not at.error


def test_app_warns_outside_range():
    at = run_app(["map_sample.csv"], mode="emission", ex_slices="390, 600")
    assert len(at.sidebar.warning) == 1
