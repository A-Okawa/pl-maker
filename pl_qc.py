"""Quality checks for PL Maker: they describe the data and the processing, and never change either.

Five states, ordered from best to worst for the overall result:
PASS < CAUTION < WARNING < FAIL. NOT EVALUATED stands apart: a required item that could not be
evaluated keeps the overall result from being PASS, but never hides a CAUTION, WARNING or FAIL.

Thresholds marked "provisional" have no established standard behind them; they are starting values
that the user can change on screen (QCLimits).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np

PASS, CAUTION, WARNING, FAIL, NOT_EVALUATED = "PASS", "CAUTION", "WARNING", "FAIL", "NOT EVALUATED"
SEVERITY = {PASS: 0, CAUTION: 1, WARNING: 2, FAIL: 3}


@dataclass
class QCLimits:
    """Provisional thresholds (changeable in the app)."""
    norm_edge_nm: float = 5.0        # a normalising maximum this close to a removed band or the range end is suspect
    line_ratio: float = 2.0          # a scattering line counts as found when it is this many times its surroundings
    flat_level: float = 0.95         # "flat top": points at or above this fraction of the band maximum …
    flat_fraction: float = 0.5       # … making up more than this fraction of the band
    flat_half_window: float = 15.0   # band window ± (nm) around λem = λex


@dataclass
class Check:
    key: str
    item: str
    target: str
    status: str
    value: str = ""
    criterion: str = ""
    reason: str = ""
    action: str = ""
    required: bool = False

    def row(self) -> dict:
        return asdict(self)


def overall(checks: list[Check]) -> str:
    """The worst evaluated state; a required item left unevaluated stops a PASS (never a worse state)."""
    worst = max((SEVERITY[c.status] for c in checks if c.status in SEVERITY), default=None)
    if worst is not None and worst > 0:
        return next(s for s, v in SEVERITY.items() if v == worst)
    if any(c.required and c.status == NOT_EVALUATED for c in checks) or worst is None:
        return NOT_EVALUATED
    return PASS


def _t(lang, ja, en):
    return ja if lang == "ja" else en


def _close(a: float, b: float, tolerance: float) -> bool:
    return abs(a - b) <= tolerance


# ----------------------------------------------------------------------------------------------- reading (A1)
def check_read(item, lang="ja") -> list[Check]:
    """Completeness of reading and non-finite cells. Both are required items."""
    d, h = item.diagnostics or {}, item.header or {}
    target = item.name
    checks = []

    problems = []
    stop = d.get("stop")
    if stop and stop["kind"] == "damaged":
        problems.append(_t(lang, f"{stop['line']} 行目で読み込みが止まった（{stop['reason']}）: 「{stop['text']}」",
                           f"reading stopped at line {stop['line']} ({stop['reason']}): '{stop['text']}'"))
    expected = h.get("NPOINTS")
    rows = d.get("rows_read")
    compared = []
    if expected not in (None, "") and rows is not None:
        try:
            n_expected = int(float(expected))
            compared.append(f"{rows}/{n_expected}")
            if n_expected != rows:
                problems.append(_t(lang, f"読んだ行数 {rows} がヘッダーの NPOINTS {n_expected} と違う",
                                   f"{rows} rows read, header NPOINTS says {n_expected}"))
        except ValueError:
            pass
    span = d.get("file_rows")
    if span and h.get("FIRSTX") not in (None, "") and h.get("LASTX") not in (None, ""):
        try:
            first, last = sorted((float(h["FIRSTX"]), float(h["LASTX"])))
            step = abs(float(h.get("DELTAX") or 0)) or 1e-3
            compared.append(f"{span[0]:g}–{span[1]:g} nm")
            if not (_close(span[0], first, step / 2) and _close(span[1], last, step / 2)):
                problems.append(_t(lang, f"読んだ範囲 {span[0]:g}–{span[1]:g} nm がヘッダーの {first:g}–{last:g} nm と違う",
                                   f"read range {span[0]:g}–{span[1]:g} nm differs from the header's {first:g}–{last:g} nm"))
        except ValueError:
            pass
    criterion = _t(lang, "行数＝NPOINTS、両端＝FIRSTX・LASTX、途中で止まらない", "rows = NPOINTS, ends = FIRSTX/LASTX, no stop inside the data")
    if problems:
        checks.append(Check("read_complete", _t(lang, "読み込みの完全性", "Completeness of reading"), target, FAIL, " / ".join(compared),
                            criterion, "; ".join(problems),
                            _t(lang, "元のファイルを装置から出力し直す。このファイルは図に使わない。", "Export the file again; it is left out of the figure."), True))
    elif not compared:
        checks.append(Check("read_complete", _t(lang, "読み込みの完全性", "Completeness of reading"), target, NOT_EVALUATED, f"{rows} rows",
                            criterion, _t(lang, "ヘッダー（NPOINTS・FIRSTX・LASTX）がないので照合できない", "No NPOINTS/FIRSTX/LASTX header to compare with"),
                            _t(lang, "行数と波長範囲を装置の設定と見比べる", "Compare the rows and range with the measurement settings"), True))
    else:
        checks.append(Check("read_complete", _t(lang, "読み込みの完全性", "Completeness of reading"), target, PASS, " / ".join(compared), criterion, required=True))

    count = d.get("nonfinite_count", 0)
    criterion = _t(lang, "NaN・Inf・空でない数値以外がない", "no NaN or Inf")
    if count:
        where = ", ".join(f"{_t(lang, '行', 'line')} {c['line']} [{c['column']}]={c['value']}" for c in d["nonfinite"][:5])
        checks.append(Check("read_finite", _t(lang, "数値でない値", "Non-finite values"), target, FAIL, f"{count}", criterion, where + (" …" if count > 5 else ""),
                            _t(lang, "元のファイルを確かめる。このファイルは図に使わない。", "Check the original file; it is left out of the figure."), True))
    else:
        checks.append(Check("read_finite", _t(lang, "数値でない値", "Non-finite values"), target, PASS, "0", criterion, required=True))
    return checks


# ------------------------------------------------------------------------------------------------- units (B6)
def check_units(item, lang="ja") -> Check:
    unit = (item.header or {}).get("XUNITS", "").strip()
    item_name = _t(lang, "波長の単位", "Wavelength unit")
    criterion = _t(lang, "ヘッダーの XUNITS が nm", "header XUNITS is nm")
    if not unit:
        return Check("units", item_name, item.name, NOT_EVALUATED, "—", criterion,
                     _t(lang, "単位の記載がない", "No unit in the file"), _t(lang, "nm で測ったことを確かめる", "Confirm the axis is in nm"), True)
    if unit.upper() in ("NANOMETERS", "NANOMETER", "NM"):
        return Check("units", item_name, item.name, PASS, unit, criterion, required=True)
    return Check("units", item_name, item.name, FAIL, unit, criterion,
                 _t(lang, "nm 以外の単位はこのアプリでは扱えない", "Units other than nm are not handled"),
                 _t(lang, "nm で出力し直す。このファイルは図に使わない。", "Export in nm; the file is left out of the figure."), True)


# ------------------------------------------------------------------------------------------ orientation (B6)
def line_ratio(ex, em, z, order: int, half: float = 2.0, near=(40.0, 60.0), min_columns: int = 5):
    """Median over excitation wavelengths of: highest value within ±half nm of λem = order·λex,
    divided by the median value 40–60 nm away on either side. None when fewer than min_columns can be evaluated."""
    ex, em, z = np.asarray(ex, float), np.asarray(em, float), np.asarray(z, float)
    ratios = []
    for j, e in enumerate(ex):
        centre = order * e
        if centre - half < em[0] or centre + half > em[-1]:
            continue
        on = z[np.abs(em - centre) <= half, j]
        side = z[(np.abs(em - centre) >= near[0]) & (np.abs(em - centre) <= near[1]), j]
        on, side = on[np.isfinite(on)], side[np.isfinite(side)]
        if len(on) == 0 or len(side) < 2:
            continue
        reference = float(np.median(side))
        if reference > 0:
            ratios.append(float(np.max(on)) / reference)
    return float(np.median(ratios)) if len(ratios) >= min_columns else None


def check_orientation(item, limits: QCLimits, lang="ja") -> Check:
    """Rows = emission and columns = excitation is confirmed by the second-order scattering line λem = 2λex,
    which appears only in that orientation (the first-order line λem = λex looks the same either way)."""
    r1 = line_ratio(item.ex, item.em, item.z, 1)
    r2 = line_ratio(item.ex, item.em, item.z, 2)
    r2_swapped = line_ratio(item.em, item.ex, item.z.T, 2)
    fmt = lambda r: "—" if r is None else f"{r:.1f}"
    value = _t(lang, f"1次 {fmt(r1)}、2次 {fmt(r2)}、入れ替えた向きの2次 {fmt(r2_swapped)}",
               f"1st {fmt(r1)}, 2nd {fmt(r2)}, 2nd if swapped {fmt(r2_swapped)}")
    criterion = _t(lang, f"散乱線の強さ ÷ 40–60 nm 離れた所 ≥ {limits.line_ratio:g}（暫定）",
                   f"line ÷ value 40–60 nm away ≥ {limits.line_ratio:g} (provisional)")
    name = _t(lang, "行と列の向き（散乱線の位置）", "Row/column orientation (scattering lines)")
    found = lambda r: r is not None and r >= limits.line_ratio
    if r1 is not None and not found(r1):
        return Check("orientation", name, item.name, CAUTION, value, criterion,
                     _t(lang, "λem = λex に散乱線が見つからない", "No scattering line at λem = λex"),
                     _t(lang, "波長の値と単位、励起・発光の取り違えを確かめる", "Check the wavelengths, unit and which axis is which"), True)
    if found(r2):
        return Check("orientation", name, item.name, PASS, value, criterion, required=True)
    if found(r2_swapped):
        return Check("orientation", name, item.name, WARNING, value, criterion,
                     _t(lang, "2次の散乱線が、行と列を入れ替えた向きでだけ見つかる", "The second-order line appears only with rows and columns swapped"),
                     _t(lang, "サイドバー「読み方」で行と列を入れ替えて確かめる", "Try swapping rows and columns under Reading"), True)
    if r2 is not None:
        return Check("orientation", name, item.name, CAUTION, value, criterion,
                     _t(lang, "2次の散乱線が見つからず、向きを確かめられない（カットフィルターを入れた測定ならありうる）",
                        "No second-order line, so the orientation is unconfirmed (expected with a cut-off filter)"),
                     _t(lang, "測定条件（フィルター）と軸の向きを確かめる", "Check the filter setting and the axes"), True)
    return Check("orientation", name, item.name, NOT_EVALUATED, value, criterion,
                 _t(lang, "2次の散乱線の位置が測定範囲の外で、向きを確かめられない", "The second-order line lies outside the measured range"),
                 _t(lang, "軸の向きを測定条件と見比べる", "Compare the axes with the measurement settings"), True)


# ------------------------------------------------------------------------------------------- flat top (B8)
def flat_top(ex, em, z, limits: QCLimits):
    """Per excitation wavelength whose window λex ± w lies inside the emission range: the fraction of points
    in the window at or above flat_level × the window maximum. Returns (fractions, excitation wavelengths)."""
    fractions, used = [], []
    for j, e in enumerate(np.asarray(ex, float)):
        if e - limits.flat_half_window < em[0] or e + limits.flat_half_window > em[-1]:
            continue
        seg = np.asarray(z[np.abs(em - e) <= limits.flat_half_window, j], float)
        seg = seg[np.isfinite(seg)]
        if len(seg) < 5 or np.max(seg) <= 0:
            continue
        fractions.append(float(np.mean(seg >= limits.flat_level * np.max(seg))))
        used.append(float(e))
    return np.array(fractions), np.array(used)


def check_flat_top(item, limits: QCLimits, lang="ja") -> Check:
    fractions, used = flat_top(item.ex, item.em, item.z, limits)
    name = _t(lang, "散乱帯の頭の平らさ（飽和の疑い）", "Flat top of the scattering band (possible saturation)")
    criterion = _t(lang, f"帯（λex ± {limits.flat_half_window:g} nm）のうち最大値の {100 * limits.flat_level:g}% 以上の点の割合（中央値）≤ {limits.flat_fraction:g}（暫定）",
                   f"median share of band points (λex ± {limits.flat_half_window:g} nm) ≥ {100 * limits.flat_level:g}% of its maximum ≤ {limits.flat_fraction:g} (provisional)")
    if len(fractions) == 0:
        return Check("flat_top", name, item.name, NOT_EVALUATED, "—", criterion,
                     _t(lang, "λem = λex の帯が発光の測定範囲に入っていない", "The λem = λex band is outside the emission range"))
    median = float(np.median(fractions))
    over = int(np.sum(fractions > limits.flat_fraction))
    peak = float(np.nanmax(item.z))
    value = _t(lang, f"中央値 {median:.2f}（{over}/{len(fractions)} 列が基準超）、最大値 {peak:.6g}",
               f"median {median:.2f} ({over}/{len(fractions)} columns over), maximum {peak:.6g}")
    if median > limits.flat_fraction:
        flagged = used[fractions > limits.flat_fraction]
        return Check("flat_top", name, item.name, CAUTION, value, criterion,
                     _t(lang, f"散乱帯の頭が平ら（励起 {flagged.min():g}–{flagged.max():g} nm の範囲）。検出器の飽和でも、スリットが広くても起こるので断定はできない",
                        f"Flat-topped scattering band (excitation {flagged.min():g}–{flagged.max():g} nm); detector saturation and wide slits both cause this"),
                     _t(lang, "測定時の感度（PMT 電圧）とスリット幅を確かめる。散乱帯は除くが、試料の強い発光が同じ強度域にあれば頭打ちの可能性がある",
                        "Check the PMT voltage and slit widths; strong emission at the same level could also be clipped"))
    return Check("flat_top", name, item.name, PASS, value, criterion)


# --------------------------------------------------------------------------------------------- blank (B4)
def check_blank(target, *, requested, blank_name, reason_missing=None, interpolated=False, out_of_range=0,
                out_range_text="", unused=(), lang="ja") -> Check | None:
    if not requested:
        return None
    name = _t(lang, "ブランクの差し引き", "Blank subtraction")
    criterion = _t(lang, "同じ種類のブランクがあり、試料の全測定点を覆う", "a blank of the same kind covering every sample point")
    if blank_name is None:
        return Check("blank", name, target, WARNING, "—", criterion, reason_missing or _t(lang, "種類の合うブランクがない", "No blank of the matching kind"),
                     _t(lang, "差し引いていない。ブランクを読み込み直す", "Nothing was subtracted; load a suitable blank"))
    value = blank_name + (_t(lang, "（内挿）", " (interpolated)") if interpolated else "")
    notes, status = [], PASS
    if out_of_range:
        status = WARNING
        notes.append(_t(lang, f"ブランクの範囲外の {out_of_range} 点が消えた（{out_range_text}）", f"{out_of_range} points outside the blank's range were lost ({out_range_text})"))
    if interpolated:
        status = max(status, CAUTION, key=SEVERITY.get)
        notes.append(_t(lang, "測定点が違うので、ブランクを試料の測定点に直線内挿した", "The blank was linearly interpolated onto the sample's points"))
    if unused:
        status = max(status, CAUTION, key=SEVERITY.get)
        notes.append(_t(lang, f"使わなかったブランク: {', '.join(unused)}", f"Blanks not used: {', '.join(unused)}"))
    action = _t(lang, "ブランクを試料と同じ範囲・刻みで測る", "Measure the blank over the same range and step") if status != PASS else ""
    return Check("blank", name, target, status, value, criterion, "; ".join(notes), action)


# ------------------------------------------------------------------------------- log scale non-positive (B5)
def check_nonpositive(target, count: int, where: str, lang="ja") -> Check:
    name = _t(lang, "対数表示で描けない点（0 以下）", "Points not drawn on the log scale (≤ 0)")
    criterion = _t(lang, "0 以下の点がない", "no point ≤ 0")
    if count:
        return Check("nonpositive", name, target, CAUTION, str(count), criterion, where,
                     _t(lang, "ブランクの倍率や線形表示で確かめる。マップでは別の色で示す", "Check the blank scale or use a linear scale; the map shows them in their own colour"))
    return Check("nonpositive", name, target, PASS, "0", criterion)


# ------------------------------------------------------------------------------------------ normalisation (B2)
def check_normalization(label, x, y, gap, x_range, limits: QCLimits, lang="ja") -> tuple[Check, float | None]:
    """Where the normalising maximum lies. Returns the check and the divisor (None when it cannot be normalised)."""
    name = _t(lang, "規格化の基準点", "Normalising maximum")
    criterion = _t(lang, f"最大値 > 0、除いた帯の縁・表示範囲の端から {limits.norm_edge_nm:g} nm より離れている（暫定）",
                   f"maximum > 0 and more than {limits.norm_edge_nm:g} nm from a removed band or the range end (provisional)")
    x, y = np.asarray(x, float), np.asarray(y, float)
    finite = np.isfinite(y)
    if not finite.any() or np.max(y[finite]) <= 0:
        return Check("normalization", name, label, FAIL, "max ≤ 0" if finite.any() else "—", criterion,
                     _t(lang, "最大値が 0 以下（または値がない）ので規格化できない。規格化せずに描いた", "The maximum is ≤ 0 (or missing), so the curve was drawn without normalising"),
                     _t(lang, "ブランクの差し引きと範囲を見直す", "Check the blank subtraction and the range"), True), None
    i = int(np.flatnonzero(finite)[np.argmax(y[finite])])
    top, at = float(y[i]), float(x[i])
    value = f"{top:.6g} @ {at:g} nm"
    gaps = x[np.asarray(gap, bool)] if gap is not None and np.any(gap) else np.array([])
    reasons = []
    if len(gaps) and np.min(np.abs(gaps - at)) <= limits.norm_edge_nm:
        reasons.append(_t(lang, f"最大値が除いた帯（{gaps[np.argmin(np.abs(gaps - at))]:g} nm）のすぐ隣にある：散乱光の裾で規格化している可能性",
                          f"The maximum sits next to a removed band ({gaps[np.argmin(np.abs(gaps - at))]:g} nm): it may be scattering tail"))
    if min(abs(at - x_range[0]), abs(at - x_range[1])) <= limits.norm_edge_nm:
        reasons.append(_t(lang, "最大値が表示範囲の端にある", "The maximum lies at the end of the shown range"))
    if reasons:
        return Check("normalization", name, label, WARNING, value, criterion, "; ".join(reasons),
                     _t(lang, "散乱帯の幅か表示範囲を広げて、最大値が試料の発光になるようにする", "Widen the removed band or change the range so the maximum is sample emission"), True), top
    return Check("normalization", name, label, PASS, value, criterion, required=True), top
