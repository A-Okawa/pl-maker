"""Readers for photoluminescence files (JASCO FP-8000 series text export).

Two layouts are read:

* a 3-D measurement (excitation–emission matrix): after ``XYDATA`` one row of
  wavelengths with an empty first cell, then one row per scanned wavelength;
* a single spectrum: after ``XYDATA`` two columns (wavelength, intensity).

Files without a JASCO header are read too when they are a plain numeric table
of the same shape.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

SUPPORTED_EXTENSIONS = ("csv", "txt")
MAX_BYTES = 150 * 1024 * 1024


class PLParseError(ValueError):
    """The file is not a PL map or spectrum this reader understands."""


@dataclass
class PLData:
    name: str
    kind: str                      # "map" or "spectrum"
    em: np.ndarray                 # emission wavelengths (nm), ascending; for a spectrum: its x axis
    ex: np.ndarray | None = None   # excitation wavelengths (nm), ascending (maps only)
    z: np.ndarray | None = None    # maps: intensity [len(em), len(ex)]; spectra: intensity [len(em)]
    header: dict = field(default_factory=dict)
    # How the file was read (file line numbers, rows read, why reading stopped, non-finite cells);
    # used by the quality checks, never to change the data.
    diagnostics: dict = field(default_factory=dict)

    @property
    def is_map(self) -> bool:
        return self.kind == "map"

    def summary(self) -> str:
        def axis(a):
            step = float(np.median(np.diff(a))) if len(a) > 1 else 0.0
            return f"{a[0]:g}–{a[-1]:g} nm ({step:g} nm)"
        if self.is_map:
            return f"EX {axis(self.ex)} × EM {axis(self.em)}"
        return f"{axis(self.em)}, {len(self.em)} points"


def _decode(raw: bytes) -> str:
    for encoding in ("utf-8-sig", "cp932"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1")


def _split(line: str, delimiter: str | None) -> list[str]:
    return [c.strip() for c in (line.split(delimiter) if delimiter else line.split())]


def _delimiter(line: str) -> str | None:
    for candidate in ("\t", ",", ";"):
        if candidate in line:
            return candidate
    return None


def _number(text: str) -> float:
    return float(text)


def _is_number(text: str) -> bool:
    try:
        float(text)
        return True
    except ValueError:
        return False


def _sorted_axis(values: np.ndarray, what: str) -> np.ndarray:
    if len(values) < 2 or not np.all(np.isfinite(values)):
        raise PLParseError(f"The {what} axis is not a list of numbers.")
    order = np.argsort(values)
    if np.any(np.diff(values[order]) <= 0):
        raise PLParseError(f"The {what} axis has repeated wavelengths.")
    return order


def read_pl(name: str, raw: bytes, *, transpose: bool = False) -> PLData:
    """Read one file. ``transpose=True`` swaps the roles of rows and columns of a map
    (rows are taken as emission and columns as excitation otherwise, as the FP-8500 writes them)."""
    if len(raw) > MAX_BYTES:
        raise PLParseError("The file is larger than 150 MB.")
    lines = _decode(raw).replace("\r\n", "\n").replace("\r", "\n").split("\n")
    header, start = {}, 0
    for i, line in enumerate(lines):
        if line.strip().upper().startswith("XYDATA"):
            start = i + 1
            for head in lines[:i]:
                key, _, value = head.partition(",") if "," in head else head.partition("\t")
                if key.strip():
                    header[key.strip()] = value.strip().strip(",")
            break
    numbered = [(i + 1, l) for i, l in enumerate(lines) if i >= start and l.strip()]   # (file line, text)
    if not numbered:
        raise PLParseError("No data rows were found.")
    body = [l for _, l in numbered]
    delimiter = _delimiter(body[0])
    first = _split(body[0], delimiter)
    diagnostics = {"data_start_line": numbered[0][0], "stop": None, "nonfinite": [], "nonfinite_count": 0}

    def stopped(k, reason):
        line_no, text = numbered[k]
        cells = _split(text, delimiter)
        # A line whose first cell is not a number is a footer (JASCO writes "##### Extended Information");
        # a line that starts with a wavelength but cannot be read is damage inside the data.
        kind = "damaged" if cells and _is_number(cells[0]) else "footer"
        diagnostics["stop"] = {"line": line_no, "kind": kind, "reason": reason, "text": text.strip()[:80]}

    def note_nonfinite(line_no, label, text):
        diagnostics["nonfinite_count"] += 1
        if len(diagnostics["nonfinite"]) < 50:
            diagnostics["nonfinite"].append({"line": line_no, "column": label, "value": text})

    if len(first) > 2 and first[0] == "" and all(_is_number(c) for c in first[1:] if c != ""):
        labels = [c for c in first[1:] if c != ""]
        columns = np.array([_number(c) for c in labels])
        rows = []
        for k in range(1, len(body)):
            cells = _split(body[k], delimiter)
            if len(cells) < len(columns) + 1 or not _is_number(cells[0]):
                stopped(k, "fewer cells than wavelengths" if cells and _is_number(cells[0]) else "not a data row")
                break                                   # footer written after the matrix
            try:
                values = [_number(c) for c in cells[:len(columns) + 1]]
            except ValueError:
                stopped(k, "a cell is not a number")
                break
            for label, text, value in zip(["row"] + labels, cells, values):
                if not np.isfinite(value):
                    note_nonfinite(numbered[k][0], label, text)
            rows.append(values)
        diagnostics["rows_read"] = len(rows)
        if len(rows) < 2:
            raise PLParseError("The matrix has fewer than two rows.")
        table = np.asarray(rows, float)
        row_axis, z = table[:, 0], table[:, 1:]
        diagnostics["file_rows"] = (float(np.min(row_axis)), float(np.max(row_axis)))
        diagnostics["file_columns"] = (float(np.min(columns)), float(np.max(columns)))
        if transpose:
            row_axis, columns, z = columns, row_axis, z.T
        r, c = _sorted_axis(row_axis, "emission"), _sorted_axis(columns, "excitation")
        return PLData(name, "map", em=row_axis[r], ex=columns[c], z=z[np.ix_(r, c)], header=header, diagnostics=diagnostics)

    rows = []
    for k, line in enumerate(body):
        cells = [c for c in _split(line, delimiter) if c != ""]
        if len(cells) >= 2 and _is_number(cells[0]) and _is_number(cells[1]):
            pair = (_number(cells[0]), _number(cells[1]))
            for label, text, value in zip(("x", "y"), cells, pair):
                if not np.isfinite(value):
                    note_nonfinite(numbered[k][0], label, text)
            rows.append(pair)
        elif rows:
            stopped(k, "not two numbers")
            break
    diagnostics["rows_read"] = len(rows)
    if len(rows) < 2:
        raise PLParseError("Neither a matrix nor a two-column spectrum was found.")
    table = np.asarray(rows, float)
    diagnostics["file_rows"] = (float(np.nanmin(table[:, 0])), float(np.nanmax(table[:, 0])))
    order = _sorted_axis(table[:, 0], "wavelength")
    return PLData(name, "spectrum", em=table[order, 0], z=table[order, 1], header=header, diagnostics=diagnostics)


def excitation_hint(header: dict) -> float | None:
    """An excitation wavelength named in a spectrum's header, when there is one."""
    for key, value in header.items():
        if re.search(r"(?i)\bex\b.*(wave|wl)|excitation|励起", key):
            match = re.search(r"\d+(?:\.\d+)?", value)
            if match and 150 <= float(match.group()) <= 1500:
                return float(match.group())
    return None
