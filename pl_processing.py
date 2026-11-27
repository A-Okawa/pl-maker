"""Processing for PL maps and spectra: scattering bands, blank subtraction, slices, binning."""
from __future__ import annotations

import warnings

import numpy as np

SCATTER_ORDERS = (1, 2, 3)


def scatter_mask(ex, em, half_widths: dict[int, float]) -> np.ndarray:
    """True where the emission wavelength lies inside a scattering band.

    ``half_widths`` maps a diffraction order k to a half width w (nm on the emission
    axis): points with |λem − k·λex| ≤ w are flagged. Order 1 is Rayleigh scattering,
    orders 2 and 3 its second- and third-order images from the emission grating.
    Returns [len(em), len(ex)].
    """
    ex, em = np.asarray(ex, float), np.asarray(em, float)
    mask = np.zeros((len(em), len(ex)), bool)
    for order, width in half_widths.items():
        if width is not None and width > 0:
            mask |= np.abs(em[:, None] - order * ex[None, :]) <= width
    return mask


def fill_gaps(x, y) -> np.ndarray:
    """Linear interpolation across NaN gaps along x. Gaps touching either end stay NaN."""
    x, y = np.asarray(x, float), np.asarray(y, float).copy()
    good = np.isfinite(y)
    if good.sum() < 2:
        return y
    inside = (x >= x[good][0]) & (x <= x[good][-1])
    fill = ~good & inside
    y[fill] = np.interp(x[fill], x[good], y[good])
    return y


def fill_map_gaps(em, z) -> np.ndarray:
    """fill_gaps along the emission axis for every excitation wavelength."""
    out = np.array(z, float)
    for j in range(out.shape[1]):
        if np.isnan(out[:, j]).any():
            out[:, j] = fill_gaps(em, out[:, j])
    return out


def _same_axis(a, b) -> bool:
    return len(a) == len(b) and np.allclose(a, b, rtol=0, atol=1e-6)


def blank_on_grid(ex, em, blank_ex, blank_em, blank_z) -> np.ndarray:
    """The blank map on the sample's grid (linear interpolation; NaN outside the blank's range)."""
    if _same_axis(ex, blank_ex) and _same_axis(em, blank_em):
        return np.asarray(blank_z, float)
    from scipy.interpolate import RegularGridInterpolator
    interpolator = RegularGridInterpolator((blank_em, blank_ex), np.asarray(blank_z, float), bounds_error=False, fill_value=np.nan)
    grid_em, grid_ex = np.meshgrid(em, ex, indexing="ij")
    return interpolator(np.stack([grid_em, grid_ex], axis=-1))


def blank_on_axis(x, blank_x, blank_y) -> np.ndarray:
    """A blank spectrum on the sample's wavelength axis (NaN outside the blank's range)."""
    if _same_axis(x, blank_x):
        return np.asarray(blank_y, float)
    return np.interp(x, blank_x, blank_y, left=np.nan, right=np.nan)


def _nanmean(values, axis):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN slices stay NaN
        return np.nanmean(values, axis=axis)


def slice_at(axis_values, z, target: float, half_width: float, axis: int):
    """Mean of z over the points of ``axis_values`` within ±half_width of target
    (the nearest point when none lies inside). Returns (profile, centre used, points averaged)."""
    axis_values = np.asarray(axis_values, float)
    nearest = int(np.argmin(np.abs(axis_values - target)))
    chosen = np.flatnonzero(np.abs(axis_values - axis_values[nearest]) <= max(half_width, 0.0) + 1e-9)
    if len(chosen) == 0:
        chosen = np.array([nearest])
    profile = _nanmean(np.take(z, chosen, axis=axis), axis)
    return profile, float(axis_values[nearest]), int(len(chosen))


def bin_emission(em, z, step: float):
    """Average a map over emission bins of ``step`` nm. Returns (bin centres, binned map)."""
    em, z = np.asarray(em, float), np.asarray(z, float)
    spacing = float(np.median(np.diff(em)))
    factor = int(round(step / spacing)) if step and spacing > 0 else 1
    if factor <= 1:
        return em, z
    n = (len(em) // factor) * factor
    centres = em[:n].reshape(-1, factor).mean(axis=1)
    binned = _nanmean(z[:n].reshape(-1, factor, z.shape[1]), 1)
    return centres, binned


def normalize_max(x, y, x_range=None) -> np.ndarray:
    """Divide by the maximum inside x_range (the whole curve when None)."""
    y = np.asarray(y, float)
    window = np.isfinite(y)
    if x_range is not None:
        window &= (np.asarray(x) >= x_range[0]) & (np.asarray(x) <= x_range[1])
    if not window.any():
        return y
    top = float(np.max(y[window]))
    return y / top if top > 0 else y
