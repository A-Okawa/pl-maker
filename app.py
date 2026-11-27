import streamlit as st
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import plotly.graph_objects as go
import inspect
import os
import re
import sys
import json
import hashlib
import platform
from datetime import datetime, timezone
from pathlib import Path

from pl_io import read_pl, PLParseError, SUPPORTED_EXTENSIONS, excitation_hint
from pl_processing import (
    SCATTER_ORDERS, scatter_mask, fill_gaps, fill_map_gaps, blank_on_grid, blank_on_axis, slice_at, bin_emission, normalize_max,
)
from figure_style import (
    STYLE_DEFAULTS, STYLE_KEYS, FIGURE_PRESETS_MM, FONT_FAMILIES, METRIC_COMPATIBLE, mm_to_inches, inches_to_mm,
    font_rcparams, apply_mpl_style, export_figure, resolve_font, validate_style_settings,
)
from palettes import PALETTES, PALETTE_NAMES, DEFAULT_PALETTE, palette_sequence, load_colors, is_shade_palette
from rich_text import rich, to_html, plain
from pl_qc import (
    QCLimits, Check, overall, check_read, check_units, check_orientation, check_flat_top, check_blank,
    check_nonpositive, check_normalization, PASS, CAUTION, WARNING, FAIL, NOT_EVALUATED,
)

APP_VERSION = "0.2"
LAST_UPDATED = "2026-11-27"
LOCAL_MODE = os.environ.get("PL_MAKER_LOCAL") == "1"
COLORS_FILE = Path(__file__).resolve().parent / "colors.csv"
LANGUAGES = {"日本語": "ja", "English": "en"}
MODES = ("map", "emission", "excitation")
LEGEND_LOCATIONS = ("best", "upper right", "upper left", "lower right", "lower left", "center right", "center left")
# The graph app's look, as in XRD Maker, Raman Maker and UV-Vis-NIR Maker:
# Arial 7 pt labels, 6.5 pt ticks and legend, 0.5 pt axes, 0.9 pt lines, 2.5 pt outward ticks, no top/right frame.
FIGAPP_STYLE = dict(font_family="Arial", font_size=7.0, tick_font_size=6.5, legend_font_size=6.5,
                    line_width=0.9, reference_line_width=0.6, axes_line_width=0.5, tick_length=2.5, tick_direction="out",
                    axes_box=False, margin_left=.15, margin_right=.965, margin_bottom=.14, margin_top=.97)
PLOTLY_SCALES = {"blues": "Blues", "oranges": "Oranges", "greens": "Greens", "greys": "Greys", "viridis": "Viridis",
                 "yellows": "YlOrBr", "purples": "Purples"}
MAP_CMAPS = [name for name, value in PALETTES.items() if isinstance(value, str)]

st.set_page_config(page_title="PL Maker", page_icon="💡", layout="wide")
_IMAGE_PARAMETERS = inspect.signature(st.image).parameters
FULL_WIDTH_IMAGE = ({"width": "stretch"} if "int" not in str(_IMAGE_PARAMETERS["width"].annotation)
                    else {"use_container_width": True} if "use_container_width" in _IMAGE_PARAMETERS
                    else {"use_column_width": True})


def _full_width(widget):
    width = inspect.signature(widget).parameters.get("width")
    return {"width": "stretch"} if width is not None and isinstance(width.default, str) else {"use_container_width": True}


FULL_WIDTH = {name: _full_width(getattr(st, name)) for name in ("button", "download_button", "plotly_chart", "data_editor")}

# ===== 言語 =====
_lang_option = st.sidebar.radio("🌐 Language / 言語", list(LANGUAGES), horizontal=True, key="lang_radio")
_lang_code = LANGUAGES.get(_lang_option, "ja")


def ui(ja, en):
    return ja if _lang_code == "ja" else en


# ===== パスワード認証（secrets に password があるときだけ） =====
def _configured_password():
    try:
        return st.secrets.get("password", "")
    except Exception:
        return ""


def check_password():
    password = _configured_password()
    if LOCAL_MODE or not password or st.session_state.get("authenticated"):
        return True
    st.title("💡 PL Maker")
    entered = st.text_input(ui("パスワードを入力してください", "Enter the password"), type="password")
    if st.button(ui("ログイン", "Log in")):
        if entered == password:
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error(ui("パスワードが違います。", "Wrong password."))
    return False


if not check_password():
    st.stop()

st.title("PL Maker")
st.caption(ui("蛍光（PL）の励起–発光マップとスペクトルを、他の Maker と同じ体裁の論文図にします。散乱光の帯の除去とブランクの差し引きができます。",
              "Publication figures of photoluminescence excitation–emission maps and spectra, in the look of the other Makers. "
              "Scattering bands can be removed and a blank subtracted."))


# ===== 読み込み =====
@st.cache_data(show_spinner=False, max_entries=8)
def _parse(name: str, raw: bytes, transpose: bool):
    return read_pl(name, raw, transpose=transpose)


def _sync_files(widget_key, state_key):
    st.session_state[state_key] = {f.name: f.getvalue() for f in (st.session_state.get(widget_key) or [])}


def _numbers(text: str) -> list[float]:
    return [float(v) for v in re.findall(r"\d+(?:\.\d+)?", text or "")]


st.sidebar.caption(f"v{APP_VERSION} · Last updated: {LAST_UPDATED}")
st.sidebar.header(ui("データ", "Data"))
st.sidebar.file_uploader(ui("試料のファイル（JASCO FP の CSV / TXT）", "Sample files (JASCO FP CSV / TXT)"),
                         type=list(SUPPORTED_EXTENSIONS), accept_multiple_files=True, key="_upload",
                         on_change=_sync_files, args=("_upload", "_files"),
                         help=ui("3次元測定（励起–発光マトリクス）と、1本のスペクトル（2列）を読みます。",
                                 "Reads 3-D measurements (excitation–emission matrices) and single spectra (two columns)."))
st.sidebar.file_uploader(ui("ブランクのファイル（任意）", "Blank file (optional)"),
                         type=list(SUPPORTED_EXTENSIONS), accept_multiple_files=True, key="_blank_upload",
                         on_change=_sync_files, args=("_blank_upload", "_blank_files"),
                         help=ui("試料なし、または標準白板を同じ条件で測ったファイル。マップにはマップ、スペクトルにはスペクトルのブランクを使います。",
                                 "The same measurement without the sample, or of a white standard. A map blank is used for maps, a spectrum blank for spectra."))
with st.sidebar.expander(ui("読み方", "Reading")):
    transpose = st.checkbox(ui("マップの行と列を入れ替えて読む", "Swap the rows and columns of maps"), key="transpose",
                            help=ui("初期値は FP-8500 の出力どおり、行＝発光波長、列＝励起波長です。",
                                    "By default rows are emission and columns are excitation wavelengths, as the FP-8500 writes them."))


def _load(state_key):
    loaded = []
    for name, raw in (st.session_state.get(state_key) or {}).items():
        try:
            loaded.append(_parse(name, raw, transpose))
        except PLParseError as error:
            st.sidebar.error(f"{name}: {error}")
    return loaded


samples = _load("_files")
blanks = _load("_blank_files")
# 読み込みの完全性・数値でない値・単位（A1・B6）。FAIL のファイルは図に使わない（データは変えない）。
FILE_CHECKS = {}
excluded = []
for _item in samples + blanks:
    FILE_CHECKS[id(_item)] = check_read(_item, _lang_code) + [check_units(_item, _lang_code)]
    if any(c.status == FAIL for c in FILE_CHECKS[id(_item)]):
        excluded.append(_item)
        st.sidebar.error(ui(f"{_item.name}: 品質評価で FAIL のため図に使いません（詳細は Data Reliability）。",
                            f"{_item.name}: left out of the figure because a quality check failed (see Data Reliability)."))
excluded_ids = {id(i) for i in excluded}
samples = [s for s in samples if id(s) not in excluded_ids]
blanks = [b for b in blanks if id(b) not in excluded_ids]
for _item in samples:
    st.sidebar.caption(f"{_item.name}: {ui('マップ', 'map') if _item.is_map else ui('スペクトル', 'spectrum')} · {_item.summary()}")
for _item in blanks:
    st.sidebar.caption(f"{ui('ブランク', 'Blank')} {_item.name}: {_item.summary()}")

if not samples:
    if excluded:
        st.error(ui("読み込んだファイルはすべて品質評価で FAIL でした。図は作っていません。", "Every file failed a quality check, so no figure was made."))
        st.dataframe(pd.DataFrame([c.row() for i in excluded for c in FILE_CHECKS[id(i)]]))
    else:
        st.info(ui("左のサイドバーから PL のファイルを読み込んでください。", "Load PL files from the sidebar on the left."))
    st.stop()

maps = [s for s in samples if s.is_map]
spectra = [s for s in samples if not s.is_map]
blank_map = next((b for b in blanks if b.is_map), None)
blank_spectrum = next((b for b in blanks if not b.is_map), None)

# ===== 表示の種類 =====
st.sidebar.header(ui("表示", "View"))
_available = [m for m in MODES if maps or m == "emission"]
mode = st.sidebar.radio(ui("図の種類", "Figure type"), _available, key="mode",
                        format_func=lambda m: {"map": ui("励起–発光マップ", "Excitation–emission map"),
                                               "emission": ui("発光スペクトル（励起波長を指定）", "Emission spectra (chosen excitation)"),
                                               "excitation": ui("励起スペクトル（発光波長を指定）", "Excitation spectra (chosen emission)")}[m])
if mode == "map":
    _names = [m.name for m in maps]
    map_name = st.sidebar.selectbox(ui("表示するマップ", "Map to show"), _names, key="map_name") if len(_names) > 1 else _names[0]
    current_map = next(m for m in maps if m.name == map_name)
elif mode == "emission":
    slice_text = st.sidebar.text_input(ui("励起波長 (nm)、カンマ区切り", "Excitation wavelengths (nm), comma separated"),
                                       "254, 365, 395, 465", key="ex_slices") if maps else ""
else:
    slice_text = st.sidebar.text_input(ui("発光波長 (nm)、カンマ区切り", "Emission wavelengths (nm), comma separated"), "545, 612", key="em_slices")
slice_width = 0.0
if mode != "map" and maps:
    slice_width = st.sidebar.number_input(ui("平均する幅 ± (nm)", "Averaging half width ± (nm)"), 0.0, 50.0, 0.0, step=0.5, key="slice_width",
                                          help=ui("0 なら最も近い 1 点。指定した波長の前後をこの幅で平均します。",
                                                  "0 takes the nearest point; otherwise the mean over this range around each wavelength."))
spectrum_ex = {}
if mode == "emission" and spectra:
    st.sidebar.caption(ui("1本のスペクトルの励起波長（散乱帯の除去に使います。0 なら除去しません）",
                          "Excitation wavelength of each single spectrum (used to remove scattering bands; 0 leaves it as it is)"))
    for _item in spectra:
        spectrum_ex[_item.name] = st.sidebar.number_input(_item.name, 0.0, 1500.0, float(excitation_hint(_item.header) or 0.0),
                                                          step=1.0, key=f"spectrum_ex_{_item.name}")

# ===== 散乱光・ブランク =====
st.sidebar.header(ui("散乱光とブランク", "Scattering and blank"))
remove_scatter = st.sidebar.checkbox(ui("散乱光の帯を除く", "Remove the scattering bands"), value=True, key="remove_scatter")
half_widths = {}
scatter_fill = "gap"
if remove_scatter:
    _columns = st.sidebar.columns(3)
    for _column, _order, _default in zip(_columns, SCATTER_ORDERS, (30.0, 30.0, 30.0)):
        half_widths[_order] = _column.number_input(ui(f"{_order}次 ± (nm)", f"Order {_order} ± (nm)"), 0.0, 200.0, _default, step=5.0,
                                                   key=f"scatter_width_{_order}")
    st.sidebar.caption(ui("発光波長が 励起波長 × 次数 からこの幅以内の点を除きます。0 の次数は除きません。",
                          "Points whose emission wavelength lies within this range of order × excitation wavelength are removed. 0 keeps that order."))
    scatter_fill = st.sidebar.radio(ui("除いた部分", "Removed part"), ["gap", "interpolate"], horizontal=True, key="scatter_fill",
                                    format_func=lambda v: {"gap": ui("空ける", "Leave a gap"), "interpolate": ui("直線でつなぐ", "Join with a line")}[v])
subtract_blank = False
blank_scale = 1.0
if blanks:
    subtract_blank = st.sidebar.checkbox(ui("ブランクを差し引く", "Subtract the blank"), value=True, key="subtract_blank")
    if subtract_blank:
        blank_scale = st.sidebar.number_input(ui("ブランクの倍率", "Blank scale factor"), 0.0, 100.0, 1.0, step=0.05, key="blank_scale")


def _same_grid(a, b):
    return len(a) == len(b) and np.allclose(a, b, rtol=0, atol=1e-6)


def _span(values):
    values = np.asarray(values, float)
    return f"{values.min():g}–{values.max():g} nm" if len(values) else "—"


def processed_map(item):
    """The map after blank subtraction and scattering removal, the fraction of points removed,
    and a record of what the blank did (the original item.z is never changed)."""
    z = np.array(item.z, float)
    blank_info = None
    if subtract_blank and blank_map is not None:
        background = blank_on_grid(item.ex, item.em, blank_map.ex, blank_map.em, blank_map.z)
        lost = ~np.isfinite(background) & np.isfinite(z)
        lost_rows, lost_cols = np.nonzero(lost)
        blank_info = dict(name=blank_map.name, interpolated=not (_same_grid(item.ex, blank_map.ex) and _same_grid(item.em, blank_map.em)),
                          lost=int(lost.sum()),
                          lost_text=(f"EM {_span(item.em[lost_rows])}, EX {_span(item.ex[lost_cols])}" if lost.any() else ""))
        z = z - blank_scale * background
    removed = 0.0
    if remove_scatter:
        mask = scatter_mask(item.ex, item.em, half_widths)
        removed = float(mask.mean())
        z[mask] = np.nan
    return z, removed, blank_info


# ===== 系列（スペクトル） =====
BLANK_INFO = {}       # sample name -> what the blank subtraction did (or None)


def build_curves():
    """Curves for the spectrum modes: dicts with x, y (raw), default label, source."""
    curves = []
    targets = _numbers(slice_text)
    several_files = len(samples) > 1
    for item in maps:
        z, _, blank_info = processed_map(item)
        BLANK_INFO[item.name] = blank_info
        for target in targets:
            if mode == "emission":
                y, used, count = slice_at(item.ex, z, target, slice_width, axis=1)
                x = item.em
                outside = not (item.ex[0] - 1e-9 <= target <= item.ex[-1] + 1e-9)
            else:
                y, used, count = slice_at(item.em, z, target, slice_width, axis=0)
                x = item.ex
                outside = not (item.em[0] - 1e-9 <= target <= item.em[-1] + 1e-9)
            if outside:
                st.sidebar.warning(ui(f"{item.name}: {target:g} nm は測定範囲の外です。", f"{item.name}: {target:g} nm is outside the measured range."))
                continue
            gap = ~np.isfinite(y)
            if scatter_fill == "interpolate":
                y = fill_gaps(x, y)
            label = f"{used:g} nm"
            curves.append(dict(x=x, y=y, gap=gap, interp=gap & np.isfinite(y),
                               label=f"{Path(item.name).stem}, {label}" if several_files else label,
                               source=item.name, requested=target, wavelength=used, points=count))
    if mode == "emission":
        for item in spectra:
            y = np.array(item.z, float)
            if subtract_blank and blank_spectrum is not None:
                background = blank_on_axis(item.em, blank_spectrum.em, blank_spectrum.z)
                lost = ~np.isfinite(background) & np.isfinite(y)
                BLANK_INFO[item.name] = dict(name=blank_spectrum.name, interpolated=not _same_grid(item.em, blank_spectrum.em),
                                             lost=int(lost.sum()), lost_text=_span(item.em[lost]) if lost.any() else "")
                y = y - blank_scale * background
            ex0 = spectrum_ex.get(item.name, 0.0)
            gap = ~np.isfinite(y)
            if remove_scatter and ex0 > 0:
                y[scatter_mask([ex0], item.em, half_widths)[:, 0]] = np.nan
                gap = ~np.isfinite(y)
                if scatter_fill == "interpolate":
                    y = fill_gaps(item.em, y)
            curves.append(dict(x=item.em, y=y, gap=gap, interp=gap & np.isfinite(y), label=Path(item.name).stem, source=item.name,
                               requested=None, wavelength=ex0 or None, points=1))
    return curves


# ===== グラフ設定 =====
st.sidebar.header(ui("グラフ設定", "Graph settings"))
_em_lo = float(min(s.em[0] for s in samples))
_em_hi = float(max(s.em[-1] for s in samples))
_ex_lo = float(min(m.ex[0] for m in maps)) if maps else 0.0
_ex_hi = float(max(m.ex[-1] for m in maps)) if maps else 0.0
em_range, ex_range = (_em_lo, _em_hi), (_ex_lo, _ex_hi)
if mode in ("map", "emission"):
    em_range = st.sidebar.slider(ui("発光波長の範囲 (nm)", "Emission range (nm)"), _em_lo, _em_hi, (_em_lo, _em_hi), step=1.0,
                                 key=f"em_range_{_em_lo}_{_em_hi}")
if mode in ("map", "excitation"):
    ex_range = st.sidebar.slider(ui("励起波長の範囲 (nm)", "Excitation range (nm)"), _ex_lo, _ex_hi, (_ex_lo, _ex_hi), step=1.0,
                                 key=f"ex_range_{_ex_lo}_{_ex_hi}")
log_scale = st.sidebar.checkbox(ui("強度を対数で表示", "Logarithmic intensity"), value=(mode == "map"), key=f"log_{mode}")
normalize = False
if mode != "map":
    normalize = st.sidebar.checkbox(ui("各スペクトルを最大値で規格化", "Normalise each spectrum to its maximum"), key="normalize",
                                    help=ui("表示している波長範囲の中の最大値で割ります。", "Divides by the maximum inside the shown range."))
intensity_auto = st.sidebar.checkbox(ui("強度の範囲を自動にする", "Automatic intensity range"), value=True, key=f"intensity_auto_{mode}")
intensity_range = None
if not intensity_auto:
    _c1, _c2 = st.sidebar.columns(2)
    _low = _c1.number_input(ui("下端", "Minimum"), value=10.0 if log_scale else 0.0, format="%g", key=f"intensity_min_{mode}")
    _high = _c2.number_input(ui("上端", "Maximum"), value=1e4, format="%g", key=f"intensity_max_{mode}")
    if _high > _low and (not log_scale or _low > 0):
        intensity_range = (_low, _high)
    else:
        st.sidebar.warning(ui("下端は上端より小さく、対数表示では 0 より大きくしてください。",
                              "The minimum must be below the maximum, and above 0 on a logarithmic scale."))

if mode == "map":
    swap_axes = st.sidebar.checkbox(ui("横軸を励起波長にする", "Excitation wavelength on the x axis"), key="swap_axes")
    map_bin = st.sidebar.number_input(ui("発光方向の平均幅 (nm)", "Emission bin width (nm)"), 0.0, 20.0, 1.0, step=0.5, key="map_bin",
                                      help=ui("マップの表示と CSV はこの幅で平均します。0 なら測定点のまま。", "The map and its CSV are averaged over bins of this width; 0 keeps the measured points."))
    map_cmap = st.sidebar.selectbox(ui("配色", "Colour map"), MAP_CMAPS, key="map_cmap",
                                    format_func=lambda k: PALETTE_NAMES[_lang_code].get(k, k))
    map_cmap_reverse = st.sidebar.checkbox(ui("配色を反転", "Reverse the colour map"), key="map_cmap_reverse")
    gap_color = st.sidebar.color_picker(ui("除いた部分の色", "Colour of the removed part"), "#D9D9D9", key="gap_color")
    nonpositive_color = st.sidebar.color_picker(ui("0 以下の点の色（対数表示）", "Colour of points ≤ 0 (log scale)"), "#E69F00", key="nonpositive_color")
    colorbar_label = st.sidebar.text_input(ui("カラーバーのラベル", "Colour bar label"), "Intensity (a.u.)", key="colorbar_label")
    map_right = st.sidebar.slider(ui("カラーバー用の右余白 (%)", "Right margin for the colour bar (%)"), 8, 35, 17, key="map_right")
else:
    palette = st.sidebar.selectbox(ui("色の組み合わせ", "Colour set"), list(PALETTES), index=list(PALETTES).index(DEFAULT_PALETTE), key="palette",
                                   format_func=lambda k: PALETTE_NAMES[_lang_code].get(k, k))
    palette_reverse = st.sidebar.checkbox(ui("色の順を逆にする", "Reverse the colour order"), key="palette_reverse")
    show_legend = st.sidebar.checkbox(ui("凡例を表示", "Show the legend"), value=True, key="show_legend")
    legend_loc = st.sidebar.selectbox(ui("凡例の位置", "Legend position"), list(LEGEND_LOCATIONS), key="legend_loc")
    legend_title = st.sidebar.text_input(ui("凡例の見出し", "Legend title"),
                                         "<i>λ</i>_{ex}" if mode == "emission" and maps else "<i>λ</i>_{em}" if mode == "excitation" else "",
                                         key=f"legend_title_{mode}")
    show_yticks = st.sidebar.checkbox(ui("縦軸の目盛りを表示", "Show y-axis ticks"), value=True, key="show_yticks")

st.sidebar.subheader(ui("軸のラベルと目盛り", "Axis labels and ticks"))
_EM_LABEL, _EX_LABEL = "Emission wavelength (nm)", "Excitation wavelength (nm)"
if mode == "map":
    _x_default, _y_default = (_EX_LABEL, _EM_LABEL) if swap_axes else (_EM_LABEL, _EX_LABEL)
    _label_key = f"map_{int(swap_axes)}"
else:
    _x_default = _EM_LABEL if mode == "emission" else _EX_LABEL
    _y_default = "Normalized intensity" if normalize else "Intensity (a.u.)"
    _label_key = f"{mode}_{int(normalize)}"
x_title = st.sidebar.text_input(ui("横軸", "x axis"), _x_default, key=f"x_label_{_label_key}")
y_title = st.sidebar.text_input(ui("縦軸", "y axis"), _y_default, key=f"y_label_{_label_key}")
st.sidebar.caption(ui("例：`Wavelength, <i>λ</i> (nm)`、`Eu^{3+}`、`Y_{2}O_{3}`。凡例のラベルも同じ書き方です。",
                      "Examples: `Wavelength, <i>λ</i> (nm)`, `Eu^{3+}`, `Y_{2}O_{3}`. Legend labels use the same notation."))
_t1, _t2 = st.sidebar.columns(2)
major_tick = _t1.number_input(ui("主目盛り (nm)", "Major tick (nm)"), 0.0, 1000.0, 50.0, step=10.0, key="major_tick", help=ui("0 で自動", "0 = automatic"))
minor_tick = _t2.number_input(ui("副目盛り (nm)", "Minor tick (nm)"), 0.0, 1000.0, 10.0, step=5.0, key="minor_tick", help=ui("0 で非表示", "0 = none"))


# ===== 図のサイズ・体裁（他の Maker と同じ） =====
def _apply_figure_preset():
    name = st.session_state["figure_preset"]
    preset = FIGURE_PRESETS_MM.get(name)
    if preset:
        st.session_state["fig_width"], st.session_state["fig_height"] = map(mm_to_inches, preset)
        if name == "figapp":
            st.session_state.update(FIGAPP_STYLE)
        else:
            compact = name == "single"
            size = 9.0 if compact else 11.0
            st.session_state.update(font_size=size, tick_font_size=size, legend_font_size=size,
                                    margin_left=.18 if compact else .13, margin_bottom=.22 if compact else .15)
    st.session_state.pop("_size_signature", None)


def _update_figure_dimension(axis):
    value = st.session_state[f"_figure_{axis}"]
    st.session_state[f"fig_{axis}"] = mm_to_inches(value) if st.session_state["size_unit"] == "mm" else value
    st.session_state["figure_preset"] = "custom"


def _update_margin(key):
    value = st.session_state[f"_percent_{key}"] / 100
    st.session_state[key] = 1 - value if key in ("margin_right", "margin_top") else value


with st.sidebar.expander(ui("品質評価の基準（暫定値）", "Quality-check thresholds (provisional)")):
    st.caption(ui("確立した基準がない項目の暫定値です。変えると判定だけが変わり、図やデータは変わりません。",
                  "Provisional values for items without an established standard. Changing them changes the verdicts only, never the figure or data."))
    qc_limits = QCLimits(
        norm_edge_nm=st.number_input(ui("規格化：除いた帯・範囲の端からの距離 (nm)", "Normalisation: distance from a removed band or range end (nm)"), 0.0, 100.0, QCLimits.norm_edge_nm, step=1.0, key="qc_norm_edge"),
        line_ratio=st.number_input(ui("散乱線：周囲に対する強さの比", "Scattering line: ratio to its surroundings"), 1.0, 100.0, QCLimits.line_ratio, step=0.5, key="qc_line_ratio"),
        flat_level=st.number_input(ui("平らさ：最大値に対する割合", "Flat top: fraction of the maximum"), 0.5, 1.0, QCLimits.flat_level, step=0.01, key="qc_flat_level"),
        flat_fraction=st.number_input(ui("平らさ：帯に占める点の割合", "Flat top: share of band points"), 0.05, 1.0, QCLimits.flat_fraction, step=0.05, key="qc_flat_fraction"),
        flat_half_window=st.number_input(ui("平らさ：帯の幅 ± (nm)", "Flat top: band window ± (nm)"), 1.0, 100.0, QCLimits.flat_half_window, step=1.0, key="qc_flat_window"),
    )

st.sidebar.header(ui("図のサイズ", "Figure size"))
if "figure_preset" not in st.session_state:
    st.session_state["figure_preset"] = "figapp"
    for _key, _value in FIGAPP_STYLE.items():
        st.session_state.setdefault(_key, _value)
for _key, _value in STYLE_DEFAULTS.items():
    st.session_state.setdefault(_key, _value)
st.session_state.setdefault("fig_width", mm_to_inches(88.0))
st.session_state.setdefault("fig_height", mm_to_inches(70.0))
st.sidebar.selectbox(ui("論文図のひな形", "Publication figure preset"), list(FIGURE_PRESETS_MM),
    format_func=lambda key: {"custom": ui("自由指定", "Custom"),
        "single": ui("1段幅の例 · 85 × 70 mm", "Single column example · 85 × 70 mm"),
        "double": ui("2段幅の例 · 180 × 120 mm", "Double column example · 180 × 120 mm"),
        "figapp": ui("グラフ描画appと同じ体裁 · 88 × 70 mm", "Graph app look · 88 × 70 mm")}[key],
    key="figure_preset", on_change=_apply_figure_preset)
size_unit = st.sidebar.radio(ui("寸法の単位", "Size unit"), ["mm", "inch"], horizontal=True, key="size_unit")
_signature = (size_unit, st.session_state["fig_width"], st.session_state["fig_height"])
if st.session_state.get("_size_signature") != _signature:
    for _axis in ("width", "height"):
        _value = st.session_state[f"fig_{_axis}"]
        st.session_state[f"_figure_{_axis}"] = inches_to_mm(_value) if size_unit == "mm" else _value
    st.session_state["_size_signature"] = _signature
for _axis, _label in (("width", ui("図の幅", "Figure width")), ("height", ui("図の高さ", "Figure height"))):
    st.sidebar.number_input(f"{_label} ({size_unit})", min_value=25.0 if size_unit == "mm" else 25 / 25.4,
        max_value=508.0 if size_unit == "mm" else 20.0, step=1.0 if size_unit == "mm" else 0.1,
        format="%.2f", key=f"_figure_{_axis}", on_change=_update_figure_dimension, args=(_axis,))
fig_width, fig_height = st.session_state["fig_width"], st.session_state["fig_height"]
dpi_export = st.sidebar.selectbox(ui("出力 DPI", "Output DPI"), [300, 600], index=0, key="dpi_export")
st.session_state["font_size"] = float(st.session_state.get("font_size") or 7.0)
for _key in ("tick_font_size", "legend_font_size"):
    st.session_state[_key] = float(st.session_state.get(_key) or st.session_state["font_size"])
st.sidebar.caption(ui("文字の大きさ (pt)", "Text sizes (pt)"))
_size_columns = st.sidebar.columns(3)
for _column, _key, _label in ((_size_columns[0], "font_size", ui("軸ラベル", "Axis labels")),
                              (_size_columns[1], "tick_font_size", ui("目盛り", "Ticks")),
                              (_size_columns[2], "legend_font_size", ui("凡例", "Legend"))):
    _column.number_input(_label, min_value=4.0, max_value=28.0, step=0.5, format="%.1f", key=_key)
font_size = st.session_state["font_size"]
tick_font_size = st.session_state["tick_font_size"]
legend_font_size = st.session_state["legend_font_size"]
with st.sidebar.expander(ui("線・フォント・余白", "Lines, fonts and margins")):
    st.selectbox(ui("フォント", "Font family"), list(FONT_FAMILIES), key="font_family")
    _actual_font = resolve_font(st.session_state["font_family"])
    if _actual_font != st.session_state["font_family"]:
        if _actual_font in METRIC_COMPATIBLE.get(st.session_state["font_family"], ()):
            st.caption(ui("この環境には {requested} がないため、字幅が同じ {actual} で描きます。SVG には {requested} と書き込みます。",
                          "{requested} is not installed here, so {actual} (same character widths) is used. SVG files name {requested}.")
                       .format(requested=st.session_state["font_family"], actual=_actual_font))
        else:
            st.caption(ui("この環境では {actual} を使用します。", "This environment uses {actual}.").format(actual=_actual_font))
    for _key, _label in (("line_width", ui("スペクトルの線幅 (pt)", "Spectrum line width (pt)")),
                         ("axes_line_width", ui("軸・目盛りの線幅 (pt)", "Axes and tick width (pt)"))):
        st.number_input(_label, .1, 5., step=.1, key=_key)
    st.number_input(ui("目盛りの長さ (pt)", "Tick length (pt)"), .5, 10., step=.5, key="tick_length")
    st.selectbox(ui("目盛りの向き", "Tick direction"), ["auto", "in", "out"], key="tick_direction",
                 format_func=lambda value: {"auto": ui("内向き（初期値）", "Inward (default)"),
                                            "in": ui("内向き", "Inward"), "out": ui("外向き", "Outward")}[value])
    st.checkbox(ui("上と右の枠線を描く", "Draw the top and right frame"), key="axes_box")
    for _key, _label in (("margin_left", ui("左余白 (%)", "Left margin (%)")),
                         ("margin_right", ui("右余白 (%)", "Right margin (%)")),
                         ("margin_bottom", ui("下余白 (%)", "Bottom margin (%)")),
                         ("margin_top", ui("上余白 (%)", "Top margin (%)"))):
        _fraction = st.session_state[_key]
        st.session_state[f"_percent_{_key}"] = round(100 * (1 - _fraction if _key in ("margin_right", "margin_top") else _fraction), 8)
        st.number_input(_label, 0., 100., step=1., key=f"_percent_{_key}", on_change=_update_margin, args=(_key,))
    st.checkbox(ui("背景を透明にする", "Transparent background"), key="transparent_background")
    st.checkbox(ui("SVGの文字を編集可能にする", "Keep SVG text editable"), key="svg_text_editable")
plot_style = {key: st.session_state[key] for key in STYLE_KEYS}
if mode == "map":
    plot_style["margin_right"] = min(plot_style["margin_right"], 1 - map_right / 100)
try:
    plot_style = validate_style_settings(plot_style, fill_defaults=True)
except ValueError:
    st.sidebar.error(ui("余白の合計が100%未満になるよう調整してください。", "Adjust opposing margins so their sum is below 100%."))
    st.stop()
st.sidebar.divider()


# ===== 図 =====
def _style_axes(ax):
    from matplotlib.ticker import MultipleLocator
    direction = "in" if plot_style["tick_direction"] == "auto" else plot_style["tick_direction"]
    ax.tick_params(which="major", axis="both", length=plot_style["tick_length"], direction=direction)
    ax.tick_params(which="minor", axis="both", length=plot_style["tick_length"] / 2, direction=direction)
    axes = (ax.xaxis, ax.yaxis) if mode == "map" else (ax.xaxis,)
    for axis in axes:
        if major_tick > 0:
            axis.set_major_locator(MultipleLocator(major_tick))
        if minor_tick > 0:
            axis.set_minor_locator(MultipleLocator(minor_tick))
    if not plot_style["axes_box"]:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)


def _rc():
    return {**font_rcparams(plot_style), "font.size": font_size, "axes.labelsize": font_size,
            "xtick.labelsize": tick_font_size, "ytick.labelsize": tick_font_size,
            "legend.fontsize": legend_font_size, "legend.title_fontsize": legend_font_size}


def _positive(values):
    return np.where(np.asarray(values, float) > 0, values, np.nan)


main = st.container()
table_frame = None

qc_checks: list[Check] = []
processing: list[dict] = []        # automatic processing, in the order it was applied


# Stages in the order the data pass through them; the record is listed in this order.
STAGES = ("reading", "blank", "scatter", "interpolation", "slice", "binning", "normalisation", "output", "excluded")


def record(step, target, detail, stage):
    processing.append({"stage": STAGES.index(stage), "step": step, "target": target, "detail": detail})


if mode == "map":
    z_full, removed_fraction, _blank_info = processed_map(current_map)
    BLANK_INFO[current_map.name] = _blank_info
    gap_before_fill = ~np.isfinite(z_full)
    interpolated_points = 0
    if scatter_fill == "interpolate" and remove_scatter:
        z_full = fill_map_gaps(current_map.em, z_full)
        interpolated_points = int((gap_before_fill & np.isfinite(z_full)).sum())
    em_measured = len(current_map.em)
    em_axis, z_map = bin_emission(current_map.em, z_full, map_bin)
    _factor = max(1, int(round(map_bin / float(np.median(np.diff(current_map.em)))))) if map_bin else 1
    if _factor > 1:
        record(ui("発光方向の平均", "Emission binning"), current_map.name,
               ui(f"{map_bin:g} nm（{_factor} 点）ごとに平均。端の {em_measured % _factor} 点は使っていない",
                  f"mean over {map_bin:g} nm ({_factor} points); the last {em_measured % _factor} points are not used"), "binning")
    if interpolated_points:
        record(ui("除いた部分の補間", "Interpolation across removed parts"), current_map.name,
               ui(f"発光方向に直線でつないだ点：{interpolated_points}（図では帯の境界を破線で示す）",
                  f"{interpolated_points} points joined with straight lines along emission (band edges dashed in the figure)"), "interpolation")
    ex_axis = current_map.ex
    rows = (em_axis >= em_range[0]) & (em_axis <= em_range[1])
    columns = (ex_axis >= ex_range[0]) & (ex_axis <= ex_range[1])
    em_axis, ex_axis, z_map = em_axis[rows], ex_axis[columns], z_map[np.ix_(rows, columns)]
    shown = _positive(z_map) if log_scale else z_map
    nonpositive = (np.isfinite(z_map) & (z_map <= 0)) if log_scale else np.zeros(z_map.shape, bool)
    if not np.isfinite(shown).any():
        st.warning(ui("表示できる点がありません。範囲や散乱帯の幅を見直してください。", "Nothing to show. Check the ranges and the scattering widths."))
        st.stop()
    if intensity_range is None:
        low, high = np.nanpercentile(shown, 1), np.nanmax(shown)
        intensity_limits = (float(max(low, high * 1e-4) if log_scale else low), float(high))
    else:
        intensity_limits = intensity_range

    @plt.rc_context()
    def build_figure():
        from matplotlib.colors import LogNorm, Normalize
        from mpl_toolkits.axes_grid1 import make_axes_locatable
        plt.rcParams.update(_rc())
        fig, ax = plt.subplots(figsize=(fig_width, fig_height))
        cmap = matplotlib.colormaps[PALETTES[map_cmap]]
        cmap = (cmap.reversed() if map_cmap_reverse else cmap).with_extremes(bad=gap_color)
        if nonpositive.any():             # only then: on a linear scale values below the minimum keep the lowest colour
            cmap = cmap.with_extremes(under=nonpositive_color)
        norm = (LogNorm if log_scale else Normalize)(*intensity_limits, clip=False)
        data = np.clip(shown, intensity_limits[0], None) if log_scale else shown
        if nonpositive.any():             # ≤ 0 on a log scale: drawn in their own colour, not as removed points
            data = np.where(nonpositive, intensity_limits[0] * 0.5, data)
        data = np.ma.masked_invalid(data)
        if swap_axes:
            mesh = ax.pcolormesh(ex_axis, em_axis, data, cmap=cmap, norm=norm, shading="nearest", rasterized=True)
            ax.set_xlim(*ex_range); ax.set_ylim(*em_range)
        else:
            mesh = ax.pcolormesh(em_axis, ex_axis, data.T, cmap=cmap, norm=norm, shading="nearest", rasterized=True)
            ax.set_xlim(*em_range); ax.set_ylim(*ex_range)
        if interpolated_points:           # interpolated cells are not measurements: outline the bands
            line_ex = np.array([ex_range[0], ex_range[1]])
            for order, width in half_widths.items():
                for edge in (-width, width):
                    if width > 0:
                        line_em = order * line_ex + edge
                        xs, ys = (line_ex, line_em) if swap_axes else (line_em, line_ex)
                        ax.plot(xs, ys, color="#4D4D4D", linestyle=(0, (3, 2)), linewidth=plot_style["reference_line_width"])
            ax.set_xlim(*(ex_range if swap_axes else em_range)); ax.set_ylim(*(em_range if swap_axes else ex_range))
        ax.set_facecolor(gap_color)
        _style_axes(ax)
        ax.set_xlabel(rich(x_title)); ax.set_ylabel(rich(y_title))
        cax = make_axes_locatable(ax).append_axes("right", size="4%", pad="3%")
        bar = fig.colorbar(mesh, cax=cax)
        bar.set_label(rich(colorbar_label))
        bar.outline.set_linewidth(plot_style["axes_line_width"])
        cax.tick_params(which="major", length=plot_style["tick_length"], labelsize=tick_font_size)
        cax.tick_params(which="minor", length=plot_style["tick_length"] / 2)
        apply_mpl_style(fig, plot_style)
        ax.set_facecolor(gap_color)
        return fig

    def build_plotly():
        z_plot = np.log10(np.clip(shown, intensity_limits[0], None)) if log_scale else shown
        x, y, z = (ex_axis, em_axis, z_plot) if swap_axes else (em_axis, ex_axis, z_plot.T)
        custom = shown if swap_axes else shown.T
        pfig = go.Figure(go.Heatmap(x=x, y=y, z=z, customdata=custom, colorscale=PLOTLY_SCALES[map_cmap] + ("_r" if map_cmap_reverse else ""),
                                    zmin=np.log10(intensity_limits[0]) if log_scale else intensity_limits[0],
                                    zmax=np.log10(intensity_limits[1]) if log_scale else intensity_limits[1],
                                    colorbar=dict(title="log10 I" if log_scale else "I"),
                                    hovertemplate="x %{x:.1f} nm<br>y %{y:.1f} nm<br>I %{customdata:.4g}<extra></extra>"))
        pfig.update_layout(xaxis_title=plain(x_title), yaxis_title=plain(y_title), height=520, margin=dict(l=60, r=20, t=20, b=50))
        return pfig

    table_frame = pd.DataFrame(z_map, index=pd.Index(em_axis, name="EM (nm) \\ EX (nm)"), columns=[f"{v:g}" for v in ex_axis])
    notes = [ui(f"表示中：{current_map.name}（{current_map.summary()}）", f"Showing {current_map.name} ({current_map.summary()})")]
    if remove_scatter:
        notes.append(ui(f"散乱帯として除いた点：全体の {100 * removed_fraction:.1f}%", f"Points removed as scattering: {100 * removed_fraction:.1f}% of the map"))
    used_items = [current_map]
    if log_scale:
        _r, _c = np.nonzero(nonpositive)
        qc_checks.append(check_nonpositive(current_map.name, int(nonpositive.sum()),
                                           f"EM {_span(em_axis[_r])}, EX {_span(ex_axis[_c])}" if nonpositive.any() else "", _lang_code))
    if remove_scatter:
        record(ui("散乱帯の除去", "Scattering removal"), current_map.name,
               ui(f"|λem − k·λex| ≤ 幅 の点を除く（{', '.join(f'{k}次 ±{w:g} nm' for k, w in half_widths.items() if w > 0)}）、全体の {100 * removed_fraction:.1f}%",
                  f"points with |λem − k·λex| ≤ width removed ({', '.join(f'order {k} ±{w:g} nm' for k, w in half_widths.items() if w > 0)}), {100 * removed_fraction:.1f}% of the map"), "scatter")
    file_stem = "pl_map"
else:
    curves = build_curves()
    if not curves:
        st.warning(ui("表示するスペクトルがありません。波長の指定を確認してください。", "No spectrum to show. Check the wavelengths."))
        st.stop()
    x_range = em_range if mode == "emission" else ex_range
    for curve in curves:
        keep = (curve["x"] >= x_range[0]) & (curve["x"] <= x_range[1])
        for key in ("x", "y", "gap", "interp"):
            curve[key] = curve[key][keep]
    # 系列の表：ラベル・色・表示
    defaults = palette_sequence(palette, len(curves), palette_reverse)
    series = pd.DataFrame({ui("表示", "Show"): [True] * len(curves),
                           ui("ラベル", "Label"): [c["label"] for c in curves],
                           ui("色", "Colour"): defaults})
    with main.expander(ui("系列（ラベル・色・表示）", "Series (labels, colours, visibility)")):
        st.caption(ui("色は #RRGGBB、または colors.csv の名前（青・朱・緑…）で書けます。",
                      "Colours are #RRGGBB or a name from colors.csv."))
        series = st.data_editor(series, hide_index=True, num_rows="fixed", **FULL_WIDTH["data_editor"],
                                key=f"series_{mode}_{palette}_{int(palette_reverse)}_{'|'.join(c['label'] for c in curves)}")
    named = load_colors(COLORS_FILE) if COLORS_FILE.exists() else {}
    for i, curve in enumerate(curves):
        colour = str(series.iloc[i, 2]).strip()
        colour = named.get(colour, colour)
        curve["color"] = colour if re.fullmatch(r"#[0-9A-Fa-f]{6}", colour) else defaults[i]
        curve["label"] = str(series.iloc[i, 1])
        curve["show"] = bool(series.iloc[i, 0])
    visible = [c for c in curves if c["show"]]
    if not visible:
        st.warning(ui("表示する系列がありません。", "No series is shown."))
        st.stop()
    # 規格化（B2）：基準点を確かめ、1本でも規格化できなければどの系列も規格化しない（縦軸が混在しないように）
    normalized = False
    if normalize:
        divisors = []
        for curve in visible:
            check, divisor = check_normalization(curve["label"], curve["x"], curve["y"], curve["gap"], x_range, qc_limits, _lang_code)
            qc_checks.append(check)
            divisors.append(divisor)
        if all(d is not None for d in divisors):
            for curve, divisor in zip(visible, divisors):
                curve["y"] = curve["y"] / divisor            # the same division as normalize_max
                record(ui("規格化", "Normalisation"), curve["label"], ui(f"最大値 {divisor:.6g} で割った", f"divided by the maximum {divisor:.6g}"), "normalisation")
            normalized = True
        else:
            record(ui("規格化", "Normalisation"), ui("全系列", "all series"),
                   ui("最大値が 0 以下の系列があるため、どの系列も規格化していない", "not applied: a series has a maximum ≤ 0"), "normalisation")
            if y_title == "Normalized intensity":
                y_title = "Intensity (a.u.)"
    for curve in visible:
        if curve["points"] > 1 or (curve["requested"] is not None and abs(curve["requested"] - curve["wavelength"]) > 1e-9):
            record(ui("切り出し", "Slice"), curve["label"],
                   ui(f"指定 {curve['requested']:g} nm → 使用 {curve['wavelength']:g} nm、{curve['points']} 本の平均",
                      f"requested {curve['requested']:g} nm → used {curve['wavelength']:g} nm, mean of {curve['points']}"), "slice")
        if curve["interp"].any():
            record(ui("除いた部分の補間", "Interpolation across removed parts"), curve["label"],
                   ui(f"直線でつないだ点：{int(curve['interp'].sum())}（{_span(curve['x'][curve['interp']])}、図では破線）",
                      f"{int(curve['interp'].sum())} points joined with straight lines ({_span(curve['x'][curve['interp']])}, dashed in the figure)"), "interpolation")
        if remove_scatter and curve["gap"].any():
            record(ui("散乱帯の除去", "Scattering removal"), curve["label"],
                   ui(f"除いた点：{int(curve['gap'].sum())}（{', '.join(f'{k}次 ±{w:g} nm' for k, w in half_widths.items() if w > 0)}）",
                      f"{int(curve['gap'].sum())} points removed ({', '.join(f'order {k} ±{w:g} nm' for k, w in half_widths.items() if w > 0)})"), "scatter")
    if log_scale:
        for curve in visible:
            bad = np.isfinite(curve["y"]) & (curve["y"] <= 0)
            qc_checks.append(check_nonpositive(curve["label"], int(bad.sum()), _span(curve["x"][bad]) if bad.any() else "", _lang_code))
    used_items = [m for m in maps if any(c["source"] == m.name for c in visible)] + \
                 [s for s in spectra if any(c["source"] == s.name for c in visible)]

    @plt.rc_context()
    def build_figure():
        plt.rcParams.update(_rc())
        fig, ax = plt.subplots(figsize=(fig_width, fig_height))
        for curve in visible:
            y = _positive(curve["y"]) if log_scale else curve["y"]
            measured = np.where(curve["interp"], np.nan, y)
            ax.plot(curve["x"], measured, color=curve["color"], linewidth=plot_style["line_width"], label=rich(curve["label"]))
            if curve["interp"].any():          # interpolated: dashed, joined to the measured neighbours
                joined = curve["interp"] | np.roll(curve["interp"], 1) | np.roll(curve["interp"], -1)
                ax.plot(curve["x"], np.where(joined, y, np.nan), color=curve["color"], linewidth=plot_style["line_width"],
                        linestyle=(0, (3, 2)), label="_nolegend_")
        if log_scale:
            ax.set_yscale("log")
        ax.set_xlim(*x_range)
        if intensity_range is not None:
            ax.set_ylim(*intensity_range)
        _style_axes(ax)
        if not show_yticks:
            ax.yaxis.set_major_locator(matplotlib.ticker.NullLocator())
            ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlabel(rich(x_title)); ax.set_ylabel(rich(y_title))
        apply_mpl_style(fig, plot_style)
        if show_legend:
            legend = ax.legend(loc=legend_loc, frameon=False, title=rich(legend_title) or None, handlelength=1.6)
            for text in legend.get_texts() + [legend.get_title()]:
                text.set_fontfamily(plt.rcParams["font.family"])
                text.set_math_fontfamily("custom")
        return fig

    def build_plotly():
        pfig = go.Figure()
        for curve in visible:
            y = _positive(curve["y"]) if log_scale else curve["y"]
            pfig.add_trace(go.Scatter(x=curve["x"], y=np.where(curve["interp"], np.nan, y), mode="lines", name=to_html(curve["label"]),
                                      line=dict(color=curve["color"], width=1.5), connectgaps=False,
                                      hovertemplate="%{x:.1f} nm<br>%{y:.4g}<extra>" + plain(curve["label"]) + "</extra>"))
            if curve["interp"].any():
                joined = curve["interp"] | np.roll(curve["interp"], 1) | np.roll(curve["interp"], -1)
                pfig.add_trace(go.Scatter(x=curve["x"], y=np.where(joined, y, np.nan), mode="lines", showlegend=False,
                                          line=dict(color=curve["color"], width=1.5, dash="dash"), connectgaps=False,
                                          hovertemplate="%{x:.1f} nm<br>%{y:.4g} (interpolated)<extra>" + plain(curve["label"]) + "</extra>"))
        pfig.update_layout(xaxis_title=plain(x_title), yaxis_title=plain(y_title), height=480, margin=dict(l=60, r=20, t=20, b=50),
                           xaxis_range=list(x_range), yaxis_type="log" if log_scale else "linear")
        return pfig

    grid = np.unique(np.concatenate([c["x"] for c in visible]))
    table_frame = pd.DataFrame({plain(x_title): grid})
    for curve in visible:
        column = plain(curve["label"]) or curve["source"]
        if column in table_frame.columns:            # two series with the same label: keep both columns
            k = 2
            while f"{column} ({k})" in table_frame.columns:
                k += 1
            record(ui("CSV の列名", "CSV column name"), column, ui(f"同じラベルの系列があるので「{column} ({k})」にした", f"duplicate label, written as '{column} ({k})'"), "output")
            column = f"{column} ({k})"
        curve["column"] = column
        table_frame[column] = pd.Series(curve["y"], index=curve["x"]).reindex(grid).to_numpy()
    for curve in visible:
        if curve["interp"].any():
            table_frame[f"{curve['column']} [interpolated]"] = pd.Series(curve["interp"].astype(int), index=curve["x"]).reindex(grid).to_numpy()
    notes = []
    for curve in visible:
        if curve["points"] > 1:
            notes.append(ui(f"{curve['label']}：{curve['points']} 点の平均", f"{curve['label']}: mean of {curve['points']} points"))
    file_stem = f"pl_{mode}"

# ===== 品質評価（Data Reliability）=====
for _item in used_items:
    qc_checks[:0] = FILE_CHECKS[id(_item)]
    if _item.is_map:
        qc_checks.append(check_orientation(_item, qc_limits, _lang_code))
        qc_checks.append(check_flat_top(_item, qc_limits, _lang_code))
    if subtract_blank:
        _blank = blank_map if _item.is_map else blank_spectrum
        _info = BLANK_INFO.get(_item.name)
        _same_kind = [b.name for b in blanks if b.is_map == _item.is_map]
        _check = check_blank(_item.name, requested=True, blank_name=_info["name"] if _info else None,
                             reason_missing=ui(f"{'マップ' if _item.is_map else 'スペクトル'}のブランクが読み込まれていない（種類の合うブランクだけを使う）",
                                               f"No {'map' if _item.is_map else 'spectrum'} blank is loaded (only a blank of the same kind is used)"),
                             interpolated=bool(_info and _info["interpolated"]), out_of_range=_info["lost"] if _info else 0,
                             out_range_text=_info["lost_text"] if _info else "",
                             unused=[n for n in _same_kind if _blank is None or n != _blank.name], lang=_lang_code)
        qc_checks.append(_check)
        if _info:
            record(ui("ブランクの差し引き", "Blank subtraction"), _item.name,
                   ui(f"{_info['name']} × {blank_scale:g} を引いた" + ("（直線内挿）" if _info["interpolated"] else ""),
                      f"subtracted {_info['name']} × {blank_scale:g}" + (" (linear interpolation)" if _info["interpolated"] else "")), "blank")
if subtract_blank:
    for _blank in {id(b): b for b in (blank_map, blank_spectrum) if b is not None and b.name in {i["name"] for i in BLANK_INFO.values() if i}}.values():
        qc_checks.extend(FILE_CHECKS[id(_blank)])
for _item in excluded:
    qc_checks.extend(c for c in FILE_CHECKS[id(_item)] if c.status != PASS)
if transpose:
    record(ui("読み方", "Reading"), ui("マップ", "maps"), ui("行と列を入れ替えて読んだ", "rows and columns swapped"), "reading")
for _item in excluded:
    record(ui("除外", "Excluded"), _item.name, ui("品質評価で FAIL のため図に使っていない", "left out: a quality check failed"), "excluded")
processing.sort(key=lambda e: e["stage"])          # stable: the order within a stage is kept
for _entry in processing:
    _entry["stage"] = STAGES[_entry["stage"]]
qc_overall = overall(qc_checks)
if qc_overall == FAIL:
    file_stem += "_QC-FAIL"         # exported results with a failed check are named so they cannot pass for normal ones

fig = build_figure()
export_style = plot_style
png_preview = export_figure(fig, "png", 200, style=export_style)
pdf_bytes = export_figure(fig, "pdf", dpi_export, style=export_style)
svg_bytes = export_figure(fig, "svg", dpi_export, style=export_style)
png_bytes = export_figure(fig, "png", dpi_export, style=export_style)
tiff_bytes = export_figure(fig, "tiff", dpi_export, style=export_style)
plt.close(fig)
_table_csv = table_frame.to_csv(index=(mode == "map")).encode("utf-8-sig")
st.session_state["_preview_png"] = png_preview        # the tests read the rendered figure here
st.session_state["_table_csv"] = _table_csv


def _versions():
    import scipy, matplotlib as _mpl, plotly
    return {"app": f"PL Maker {APP_VERSION} ({LAST_UPDATED})", "python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__, "pandas": pd.__version__, "matplotlib": _mpl.__version__,
            "streamlit": st.__version__, "plotly": plotly.__version__}


def _file_entry(item, raw):
    return {"name": item.name, "sha256": hashlib.sha256(raw).hexdigest() if raw is not None else None,
            "kind": item.kind, "summary": item.summary(), "rows_read": item.diagnostics.get("rows_read"),
            "points": int(np.size(item.z)), "header": item.header}


_raw_files = {**(st.session_state.get("_files") or {})}
_raw_blanks = {**(st.session_state.get("_blank_files") or {})}
processing_record = {
    "format": "pl-maker-processing-record", "version": 1,
    "created": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
    "software": _versions(),
    "inputs": [_file_entry(i, _raw_files.get(i.name)) for i in used_items],
    "blank": [_file_entry(b, _raw_blanks.get(b.name)) for b in blanks if subtract_blank and b in (blank_map, blank_spectrum)],
    "excluded": [i.name for i in excluded],
    "settings": {
        "mode": mode, "transpose": transpose, "remove_scatter": remove_scatter, "scatter_half_widths_nm": {str(k): v for k, v in half_widths.items()},
        "scatter_fill": scatter_fill, "subtract_blank": subtract_blank, "blank_scale": blank_scale,
        "emission_range_nm": list(em_range), "excitation_range_nm": list(ex_range), "log_scale": log_scale,
        "normalize_requested": normalize, "normalize_applied": (normalize and mode != "map" and normalized),
        "intensity_range": list(intensity_range) if intensity_range else None,
        "slices_nm": _numbers(slice_text) if mode != "map" else None, "slice_half_width_nm": slice_width if mode != "map" else None,
        "map_bin_nm": map_bin if mode == "map" else None, "swap_axes": swap_axes if mode == "map" else None,
        "qc_limits": vars(qc_limits),
    },
    "equations": {
        "scattering_removed_where": "|λem − k·λex| ≤ w_k, k = 1, 2, 3",
        "blank": "I = I_sample − s · I_blank (blank linearly interpolated onto the sample grid when the grids differ)",
        "slice": "mean over λ within ±half width of the nearest measured wavelength (NaN ignored)",
        "normalisation": "I / max(I) within the shown range",
        "interpolation": "straight line along the wavelength axis across removed points (not at the ends)",
    },
    "processing": processing,
    "quality": {"overall": qc_overall, "checks": [c.row() for c in qc_checks]},
}
st.session_state["_qc"] = processing_record["quality"]
st.session_state["_record"] = processing_record
_record_json = json.dumps(processing_record, ensure_ascii=False, indent=2, default=float).encode("utf-8")
_qc_csv = pd.DataFrame([c.row() for c in qc_checks] + [{"key": "overall", "status": qc_overall}]).to_csv(index=False).encode("utf-8-sig")

STATUS_TEXT = {PASS: ui("基準を満たす", "meets the criteria"), CAUTION: ui("軽い注意事項がある", "minor points to note"),
               WARNING: ui("使う前に確認・再解析が必要", "check or reanalyse before use"), FAIL: ui("基準を満たさない", "fails a criterion"),
               NOT_EVALUATED: ui("評価できない必須項目がある", "a required item could not be evaluated")}


def render_qc(container):
    box = {PASS: container.success, CAUTION: container.info, WARNING: container.warning, FAIL: container.error,
           NOT_EVALUATED: container.info}[qc_overall]
    counts = {s: sum(c.status == s for c in qc_checks) for s in (FAIL, WARNING, CAUTION, NOT_EVALUATED)}
    box(f"Data Reliability: **{qc_overall}** — {STATUS_TEXT[qc_overall]}"
        + ("（" if _lang_code == "ja" else " (") + ", ".join(f"{s} {n}" for s, n in counts.items() if n) + ("）" if _lang_code == "ja" else ")") * any(counts.values()))
    if qc_overall == FAIL:
        container.caption(ui("保存するファイル名に _QC-FAIL を付けています。", "Saved file names carry _QC-FAIL."))
    with container.expander(ui("Data Reliability（詳細）", "Data Reliability (details)")):
        st.caption(ui("データと処理の品質の評価です。プログラムが正常に終わったこととは別です。総合評価は最も悪い項目で決まり、良い項目で相殺しません。",
                      "This rates the data and processing, not whether the program ran. The overall result is the worst item; good items never offset it."))
        order = {FAIL: 0, WARNING: 1, CAUTION: 2, NOT_EVALUATED: 3, PASS: 4}
        frame = pd.DataFrame([c.row() for c in sorted(qc_checks, key=lambda c: order[c.status])])
        if not frame.empty:
            frame = frame.drop(columns=["key"]).rename(columns={
                "item": ui("項目", "Item"), "target": ui("対象", "Target"), "status": ui("判定", "Status"), "value": ui("値", "Value"),
                "criterion": ui("基準", "Criterion"), "reason": ui("理由", "Reason"), "action": ui("確認すべきこと", "What to check"),
                "required": ui("必須", "Required")})
            st.dataframe(frame, hide_index=True)
        unevaluated = [c for c in qc_checks if c.status == NOT_EVALUATED]
        if unevaluated:
            st.markdown(ui("**未評価の項目**", "**Not evaluated**"))
            for c in unevaluated:
                st.caption(f"{c.item}（{c.target}）: {c.reason}")
        st.markdown(ui("**実施された自動処理（順番どおり）**", "**Automatic processing (in order)**"))
        if processing:
            st.dataframe(pd.DataFrame(processing).drop(columns=["stage"]).rename(columns={"step": ui("処理", "Step"), "target": ui("対象", "Target"), "detail": ui("内容", "Detail")}),
                         hide_index=True)
        else:
            st.caption(ui("なし（元データのまま）", "None (data as measured)"))
        st.caption(ui("元のファイルの値は変更していません。", "The original files' values are never changed."))

with main:
    tab_figure, tab_read, tab_table = st.tabs([ui("論文用の図", "Figure"), ui("値を読む", "Read values"), ui("数値", "Table")])
    with tab_figure:
        _left, _right = st.columns([3, 2])
        _left.image(png_preview, **FULL_WIDTH_IMAGE)
        for note in notes:
            _right.caption(note)
        render_qc(_right)
    with tab_read:
        st.caption(ui("カーソルを合わせると波長と強度が出ます。", "Hover to read wavelengths and intensity."))
        st.plotly_chart(build_plotly(), **FULL_WIDTH["plotly_chart"])
    with tab_table:
        st.dataframe(table_frame.head(200))
        st.caption(ui("先頭 200 行を表示。全体は CSV で保存できます。", "First 200 rows; the CSV holds everything."))

st.sidebar.header(ui("保存", "Save"))
st.sidebar.download_button(ui("📥 PDF として保存", "📥 Save as PDF"), pdf_bytes, file_name=f"{file_stem}.pdf", mime="application/pdf", **FULL_WIDTH["download_button"])
st.sidebar.download_button(ui("📥 SVG として保存", "📥 Save as SVG"), svg_bytes, file_name=f"{file_stem}.svg", mime="image/svg+xml", **FULL_WIDTH["download_button"])
st.sidebar.download_button(ui(f"📥 PNG として保存（{dpi_export} dpi）", f"📥 Save as PNG ({dpi_export} dpi)"), png_bytes, file_name=f"{file_stem}.png",
                           mime="image/png", key=f"dl_png_{dpi_export}", **FULL_WIDTH["download_button"])
st.sidebar.download_button(ui(f"📥 TIFF として保存（{dpi_export} dpi）", f"📥 Save as TIFF ({dpi_export} dpi)"), tiff_bytes, file_name=f"{file_stem}.tiff",
                           mime="image/tiff", key=f"dl_tiff_{dpi_export}", **FULL_WIDTH["download_button"])
st.sidebar.download_button(ui("📥 図の数値を CSV で保存", "📥 Save the plotted data as CSV"),
                           _table_csv, file_name=f"{file_stem}.csv", mime="text/csv",
                           **FULL_WIDTH["download_button"])
st.sidebar.download_button(ui("📥 処理記録（JSON）", "📥 Processing record (JSON)"), _record_json, file_name=f"{file_stem}_record.json",
                           mime="application/json", **FULL_WIDTH["download_button"])
st.sidebar.download_button(ui("📥 QC レポート（CSV）", "📥 QC report (CSV)"), _qc_csv, file_name=f"{file_stem}_qc.csv", mime="text/csv",
                           **FULL_WIDTH["download_button"])
