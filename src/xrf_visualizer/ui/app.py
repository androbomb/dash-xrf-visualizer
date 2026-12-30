"""Dash UI (M4): 2-D map on the left, spectrum on the right.

Zoom is selection (legacy semantics): zooming the map recomputes the
spectrum for the zoomed region; zooming the spectrum recomputes the map for
the zoomed channel interval. autorange/reset = full field. Explicit
selection: numeric ROI panel, multi-point list, numeric channel interval.
All selections are clamped before reaching the processing layer, which
raises ValueError on out-of-range input.

M6 file loading: build_app(cube=None) starts empty. The user loads a cube
via upload (.npz/.h5/.npy) or an http(s) link in the UI; "Change file"
clears it. The current cube lives in a Python-side closure (``state``),
never in a dash Store (too big for JSON round-trips). Selection stores may
be stale after a new load; the processing layer clamps, and a ``gen`` store
bump forces the figure callbacks to recompute. Elemental gallery
results are committed as a revision-stamped record: a stale result
(dataset changed during compute) is discarded instead of published (F11).

Dash 4.5 return convention (source-verified in dash/_callback.py,
``_prepare_response``): a callback registered with a single Output receives
its return value AS-IS; only multi-output callbacks take a tuple of values.
Returning ``[value]`` from a single-output callback double-wraps it (the
store got ``[[...]]``, the graph got ``[fig]`` -> 500s after zoom).

M7 look: ported from the legacy dash-xrf-analyzer app (user request) —
dash-bootstrap-components DARKLY theme, #4196B4 navbar, fluid container,
5/7 columns, outline info buttons.
"""
import base64
import csv
import json
import math
import re
import struct
import threading
import zipfile
import zlib
from datetime import datetime, timezone
from io import BytesIO, StringIO
from html import escape as html_escape
from pathlib import Path

import dash_bootstrap_components as dbc
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.colors import sample_colorscale
from dash import ALL, Dash, Input, Output, State, ctx, dcc, html, no_update

from ..data import download_cube, load_cube_bytes, load_xrf_lines, validate_cube_array
from ..processing import (
    calibrate,
    map_from_channels,
    spectrum_from_mask,
    spectrum_from_points,
    spectrum_from_roi,
)
from .results import ResultRecord, try_commit
from ..processing.clustering import (
    clustering_available, compute_gk, compute_pca,
    dominant_cluster_map, spatial_map)

_COLORSCALES = ("Greys_r", "Viridis", "Plasma", "Hot", "Jet")
_ACCENT = "#4196B4"  # legacy infn_lightblue
_XRF_LINES = load_xrf_lines()

# Dash 4.x dcc components (Dropdown, Checklist, ...) are styled with the
# built-in LIGHT --Dash-* token palette; Dash 4.5 has no dark-mode detection,
# so under darkly they render e.g. white dropdown text on a white trigger.
# CSS custom properties inherit, so defining the dark values on the layout
# root re-themes every dcc component to match darkly.
_DASH_DARK_VARS = {
    "--Dash-Text-Strong": "rgba(233, 236, 239, 0.95)",
    "--Dash-Text-Weak": "rgba(233, 236, 239, 0.65)",
    "--Dash-Text-Disabled": "rgba(233, 236, 239, 0.45)",
    "--Dash-Fill-Inverse-Strong": "#343a40",
    "--Dash-Fill-Interactive-Strong": _ACCENT,
    "--Dash-Fill-Interactive-Weak": "rgba(65, 150, 180, 0.15)",
    "--Dash-Fill-Disabled": "rgba(255, 255, 255, 0.08)",
    "--Dash-Stroke-Strong": "rgba(255, 255, 255, 0.25)",
    "--Dash-Shading-Strong": "rgba(0, 0, 0, 0.55)",
    "--Dash-Shading-Weak": "rgba(0, 0, 0, 0.35)",
}


class _XrfDash(Dash):
    def run(self, *args, **kwargs):
        if kwargs.get("jupyter_mode") is True:
            kwargs["jupyter_mode"] = "inline"
        return super().run(*args, **kwargs)


# ---------------------------------------------------------------- pure logic

def _roi_from_relayout(rl, H, W):
    """Zoom -> ROI [y0, y1, x0, x1] (y=row, x=col) from plotly relayoutData.

    autorange/reset -> full field; relayout without ranges (pan) -> None.
    """
    if not rl:
        return None
    if any(k in ("xautorange", "yautorange", "xaxis.autorange", "yaxis.autorange")
           and rl[k] for k in rl):
        return [0, H, 0, W]
    if not any(k in rl for k in ("xrange", "yrange", "xaxis.range", "yaxis.range",
                                  "xaxis.range[0]", "xaxis.range[1]",
                                  "yaxis.range[0]", "yaxis.range[1]")):
        return None
    xa, xb = rl.get("xrange", rl.get("xaxis.range", (
        rl.get("xaxis.range[0]", 0), rl.get("xaxis.range[1]", W))))
    ya, yb = rl.get("yrange", rl.get("yaxis.range", (
        rl.get("yaxis.range[0]", 0), rl.get("yaxis.range[1]", H))))
    xa, xb = sorted((xa, xb))
    ya, yb = sorted((ya, yb))
    # F6: the drawn edge of pixel i is i-0.5, so floor(a+0.5)/ceil(b) is
    # the exact inverse of what the user selected on screen.
    x0 = max(0, min(int(np.floor(xa + 0.5)), W))
    x1 = max(0, min(int(np.ceil(xb)), W))
    y0 = max(0, min(int(np.floor(ya + 0.5)), H))
    y1 = max(0, min(int(np.ceil(yb)), H))
    return [y0, y1, x0, x1]


def _roi_from_selection(selection, H, W):
    if not selection or not isinstance(selection, dict) or not selection.get("range"):
        return None
    ranges = selection["range"]
    if "x" not in ranges or "y" not in ranges:
        return None
    return _roi_from_relayout({"xrange": ranges["x"], "yrange": ranges["y"]}, H, W)


def _png_chunk(kind, data):
    return (struct.pack(">I", len(data)) + kind + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))


def _map_autorange(image):
    """Full-map [min, max] over finite values only, in RAW counts, with the
    constant-range rule (v, v+1) — the same rule the figure and the PNG
    encoder apply after their single log1p (audit must-fix #2). NaN outside
    the acquisition mask never poisons the range."""
    finite = image[np.isfinite(image)]
    if finite.size:
        lo, hi = float(finite.min()), float(finite.max())
    else:
        lo = hi = 0.0
    if hi == lo:
        hi = lo + 1.0
    return lo, hi


def _map_png_bytes(image, colorscale="Greys_r", zmin=None, zmax=None, log=False,
                   overlay=None):
    """Encode one source map value per RGBA PNG pixel, with no plot furniture.

    ``overlay``: (H, W) bool of pixels to paint with the accent color (the
    lasso outline): the hand-rolled PNG encoder has no plot furniture, so it
    is drawn directly into the pixel array, made opaque like the figure."""
    image = np.asarray(image, dtype=np.float64)
    if log:
        image = np.log1p(image)
        zmin = np.log1p(max(0.0, float(zmin))) if zmin is not None else None
        zmax = np.log1p(max(0.0, float(zmax))) if zmax is not None else None
    valid = np.isfinite(image)
    if valid.any():
        low = float(zmin) if zmin is not None else float(image[valid].min())
        high = float(zmax) if zmax is not None else float(image[valid].max())
    else:
        low, high = 0.0, 1.0
    if high == low:
        # F7: same constant-range rule as the figure, which uses [v, v+1]
        high = low + 1.0
    scaled = np.clip((image - low) / (high - low), 0, 1)
    scaled = np.nan_to_num(scaled, nan=0.0, posinf=1.0, neginf=0.0)
    rgb = np.rint(np.asarray(sample_colorscale(
        colorscale, scaled.ravel().tolist(), colortype="tuple")).reshape(*image.shape, 3) * 255
    ).astype(np.uint8)
    alpha = np.where(valid, 255, 0).astype(np.uint8)
    if overlay is not None:
        ov = np.asarray(overlay, dtype=bool)
        rgb[ov] = (65, 150, 180)  # _ACCENT
        alpha[ov] = 255
    rgba = np.dstack((rgb, alpha))
    height, width = image.shape
    rows = b"".join(b"\x00" + rgba[row].tobytes() for row in range(height))
    header = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", header)
            + _png_chunk(b"IDAT", zlib.compress(rows)) + _png_chunk(b"IEND", b""))


def _ch_from_relayout(rl, C, m=None, q=0, energy=None):
    """Spectrum zoom -> channel interval [s, e] from relayoutData; None = ignore.

    energy: file energy grid (keV); when the x-axis is that grid (no manual
    calibration) the zoom range is inverted with np.searchsorted (F4).
    """
    if not rl:
        return None
    if any(k in ("xautorange", "xaxis.autorange") and rl[k] for k in rl):
        return [0, C]
    if not any(k in rl for k in ("xrange", "xaxis.range", "xaxis.range[0]", "xaxis.range[1]")):
        return None
    a, b = rl.get("xrange", rl.get("xaxis.range", (
        rl.get("xaxis.range[0]", 0), rl.get("xaxis.range[1]", C))))
    a, b = sorted((a, b))
    if m is not None:
        a, b = (a - q) / m, (b - q) / m
        a, b = sorted((a, b))
        eps = np.finfo(float).eps * max(1, abs(a), abs(b)) * 4
        a, b = a + eps, b - eps
    elif energy is not None:
        grid = np.asarray(energy, dtype=np.float64)
        eps = 4.0 * np.finfo(float).eps * max(1.0, abs(a), abs(b))
        a = float(np.searchsorted(grid, a - eps, side="left"))
        b = float(np.searchsorted(grid, b + eps, side="right"))
    # F6: floor(a+0.5)/ceil(b) is the exact inverse of the drawn pixel edges
    s = max(0, min(int(np.floor(a + 0.5)), C))
    e = max(0, min(int(np.ceil(b)), C))
    return [s, e]


def _clamp_roi(H, W, y0, y1, x0, x1):
    """Clamp/sort a numeric ROI to [0, H] x [0, W]. None means "not set" and
    falls to the box edge (y0/x0 -> 0, y1/x1 -> H/W, so all-None = full frame);
    any explicit value (including 0) is preserved and clamped (F3)."""
    y0 = 0 if y0 is None else max(0, min(H, int(y0)))
    y1 = H if y1 is None else max(0, min(H, int(y1)))
    x0 = 0 if x0 is None else max(0, min(W, int(x0)))
    x1 = W if x1 is None else max(0, min(W, int(x1)))
    return [min(y0, y1), max(y0, y1), min(x0, x1), max(x0, x1)]


def _parse_points(rows_s, cols_s):
    """'10, 19' + '30, 39' -> [(10, 30), (19, 39)]; ValueError on bad input."""
    def _ints(s):
        return [int(x) for x in re.split(r"[,; ]+", str(s).strip()) if x]
    rows, cols = _ints(rows_s), _ints(cols_s)
    if len(rows) != len(cols):
        raise ValueError(f"rows ({len(rows)}) and cols ({len(cols)}) must match")
    return list(zip(rows, cols))


def _line_channel_range(line_energy, width, calibration, channels, energy=None):
    """Return the half-open ADC channel interval for a centered keV window.

    energy: file energy grid (keV); the window is then inverted with
    np.searchsorted (exact for non-uniform grids, F4). Otherwise E = m*i + q
    with a few-ulp edge tolerance so decimal borders land on the right side
    (F5): a channel center exactly on the edge is included, one just outside
    is not.
    """
    m, q = float(calibration["m"]), float(calibration["q"])
    line_energy = float(line_energy)
    width = float(str(width).strip().replace(",", "."))
    if not all(math.isfinite(v) for v in (m, q, line_energy, width)) or m <= 0 or width <= 0:
        raise ValueError("Calibration must be valid and width must be positive")
    lo, hi = line_energy - width / 2, line_energy + width / 2
    if energy is not None:
        grid = np.asarray(energy, dtype=np.float64)
        eps = 4.0 * np.finfo(float).eps * max(1.0, abs(lo), abs(hi))
        start = max(0, int(np.searchsorted(grid, lo - eps, side="left")))
        end = min(int(channels), int(np.searchsorted(grid, hi + eps, side="right")))
    else:
        lo_ch, hi_ch = (lo - q) / m, (hi - q) / m
        eps = 4.0 * np.finfo(float).eps * max(1.0, abs(lo_ch), abs(hi_ch))
        start = max(0, int(np.ceil(lo_ch - eps)))
        end = min(int(channels), int(np.floor(hi_ch + eps)) + 1)
    if start >= end:
        raise ValueError("Selected line and width do not overlap cube channels")
    return start, end


def _energy_interval_channels(e_lo, e_hi, calibration, channels, energy=None):
    """Half-open channel range [s, e) for an energy interval (keV).

    Same inversion rules as _line_channel_range (F4/F5): a file energy grid
    (searchsorted, exact for non-uniform grids, no m/q needed) or the linear
    calibration E = m*i + q. Bounds may be entered in either order."""
    lo, hi = sorted((float(e_lo), float(e_hi)))
    if not all(math.isfinite(v) for v in (lo, hi)) or lo == hi:
        raise ValueError("Calibration must be valid and bounds must differ")
    if energy is not None:
        grid = np.asarray(energy, dtype=np.float64)
        eps = 4.0 * np.finfo(float).eps * max(1.0, abs(lo), abs(hi))
        start = max(0, int(np.searchsorted(grid, lo - eps, side="left")))
        end = min(int(channels), int(np.searchsorted(grid, hi + eps, side="right")))
    else:
        m, q = float(calibration["m"]), float(calibration["q"])
        if not all(math.isfinite(v) for v in (m, q)) or m <= 0:
            raise ValueError("Calibration must be valid and bounds must differ")
        lo_ch, hi_ch = (lo - q) / m, (hi - q) / m
        eps = 4.0 * np.finfo(float).eps * max(1.0, abs(lo_ch), abs(hi_ch))
        start = max(0, int(np.ceil(lo_ch - eps)))
        end = min(int(channels), int(np.floor(hi_ch + eps)) + 1)
    if start >= end:
        raise ValueError("Selected energy interval does not overlap cube channels")
    return start, end


def _lasso_mask(cells, H, W):
    """Lasso cells (list of [col, row] data coordinates) -> (H, W) bool mask.

    Out-of-bounds cells are dropped; pixel i is centered at data coordinate i
    (the px.imshow convention), so int cell coordinates land on the same
    pixels the heatmap renders."""
    mask = np.zeros((H, W), dtype=bool)
    for col, row in cells:
        x, y = int(round(float(col))), int(round(float(row)))
        if 0 <= x < W and 0 <= y < H:
            mask[y, x] = True
    return mask


def _boundary_cells(mask):
    """Cells of the region touching its outside (1-px outline of the mask).

    Used for the lasso outline: on the plot as a small scatter, in the
    downloaded PNG as accent pixels (the hand-rolled PNG encoder has no
    furniture, so the outline is drawn into the pixel array)."""
    pad = np.pad(mask, 1, constant_values=False)
    up, dn = pad[:-2, 1:-1], pad[2:, 1:-1]
    lf, rt = pad[1:-1, :-2], pad[1:-1, 2:]
    return mask & ~(up & dn & lf & rt)


def _fit_energy_grid(grid):
    """Least-squares (m, q) of E = m*i + q against a file energy grid (F4)."""
    idx = np.arange(len(grid), dtype=np.float64)
    m, q = np.polyfit(idx, np.asarray(grid, dtype=np.float64), 1)
    return float(m), float(q)


def _analysis_sig(gen, roi, ch, scope_spatial, scope_spectral, std):
    """Selection signature a committed PCA/GK result belongs to
    (audit must-fix #5): any change to the resolved selection inputs
    invalidates both results, independently of the dataset revision."""
    return (gen, scope_spatial,
            tuple(int(v) for v in roi) if scope_spatial == "roi" else (),
            tuple(int(v) for v in ch) if scope_spectral == "interval" else (),
            bool("yes" in (std or [])))


def _x_on(xmode, m, grid):
    """X-axis mode. The stored toggle (user choice) wins; xmode=None means
    "store not wired" (legacy callers and tests) and keeps the old behavior:
    energy whenever a manual calibration or a file grid is active."""
    if xmode is None:
        return m is not None or grid is not None
    return bool(xmode) and (m is not None or grid is not None)


def _add_elemental_line(rows, line_id):
    if line_id in {row["line_id"] for row in rows}:
        return rows
    return [*rows, {"line_id": line_id, "width": 0.1}]


def _calibration_from_points(points):
    if len(points) < 2:
        raise ValueError("Add at least two channel/energy points")
    x = np.asarray([int(point["channel"]) for point in points], dtype=np.float64)
    y = np.asarray([float(str(point["energy"]).strip().replace(",", "."))
                     for point in points], dtype=np.float64)
    if not np.isfinite(x).all() or not np.isfinite(y).all() or np.unique(x).size < 2:
        raise ValueError("Channels must include at least two distinct integers and energies must be finite")
    if len(points) == 2:
        m = (y[1] - y[0]) / (x[1] - x[0])
    else:
        m = float(np.polyfit(x, y, 1)[0])
    q = float(y.mean() - m * x.mean())
    if not math.isfinite(m) or m <= 0 or not math.isfinite(q):
        raise ValueError("Calibration slope must be positive and coefficients finite")
    return float(m), q


def _parse_calibration_point(channel, energy):
    x = float(channel)
    y = float(str(energy).strip().replace(",", "."))
    if not math.isfinite(x) or not x.is_integer() or not math.isfinite(y):
        raise ValueError("Channel must be an integer and energy must be finite")
    return {"channel": int(x), "energy": y}


def _elemental_map_figure(image, title, zmin, zmax, colorscale="Greys_r", log=False,
                          color_label="sum"):
    # type: (np.ndarray, str, float, float, "str | list", bool, str) -> go.Figure
    shown = np.log1p(image) if log else image
    fig = px.imshow(shown, color_continuous_scale=colorscale or "Greys_r", aspect="equal",
                    labels={"x": "x (col)", "y": "y (row)", "color": color_label})
    if log:
        zmin, zmax = np.log1p(max(0.0, zmin)), np.log1p(max(0.0, zmax))
    if zmin == zmax:
        zmax = zmin + 1.0
    fig.update_coloraxes(cmin=zmin, cmax=zmax)
    fig.update_layout(title=title, margin=dict(l=40, r=10, t=55, b=30))
    return fig


def _elemental_spectrum_figure(spectrum, calibration, item, log=False):
    energy = calibrate(len(spectrum), calibration["m"], calibration["q"])
    y = np.log1p(spectrum) if log else spectrum
    fig = go.Figure(go.Scatter(x=energy, y=y, mode="lines", name="Full-field sum"))
    low, high = item["integration_zone_keV"]
    fig.add_vrect(x0=low, x1=high, fillcolor="#f39c12", opacity=0.2, line_width=0,
                  annotation_text="Integration zone", annotation_position="top left")
    fig.add_vline(x=item["line_centre_keV"], line_dash="dash", line_color="#e67e22",
                  annotation_text=f"{item['line_name']} center")
    fig.update_layout(title=f"Total spectrum — {item['line_name']} ({item['integration_width_keV']:g} keV)",
                      xaxis_title="Energy (keV)",
                      yaxis_title="log1p(counts)" if log else "counts",
                      margin=dict(l=55, r=15, t=55, b=40))
    return fig


def _spectrum_svg_bytes(spectrum, calibration, item, log=False):
    """Write a labeled, vector spectrum plot without requiring a raster backend."""
    energies = calibrate(len(spectrum), calibration["m"], calibration["q"])
    values = np.log1p(spectrum) if log else np.asarray(spectrum, dtype=np.float64)
    width, height = 1200, 720
    left, right, top, bottom = 95, 30, 90, 80
    x_min, x_max = float(energies[0]), float(energies[-1])
    if x_max == x_min:
        x_max = x_min + 1
    finite = values[np.isfinite(values)]
    y_max = float(finite.max()) if finite.size else 1.0
    y_max = y_max if y_max > 0 else 1.0
    x = lambda value: left + (value - x_min) / (x_max - x_min) * (width - left - right)
    y = lambda value: height - bottom - value / y_max * (height - top - bottom)
    points = " ".join(f"{x(float(e)):.2f},{y(float(v)):.2f}"
                       for e, v in zip(energies, values)
                       if np.isfinite(e) and np.isfinite(v))
    title = html_escape(f"Total spectrum — {item['line_name']} ({item['integration_width_keV']:g} keV)")
    zone_low, zone_high = item["integration_zone_keV"]
    zone_left, zone_right = max(x_min, zone_low), min(x_max, zone_high)
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="{left}" y="42" font-family="sans-serif" font-size="25">{title}</text>']
    for i in range(6):
        fraction = i / 5
        py, tick = y(y_max * fraction), y_max * fraction
        px, xtick = left + (width - left - right) * fraction, x_min + (x_max - x_min) * fraction
        lines.extend((f'<line x1="{left}" y1="{py:.2f}" x2="{width-right}" y2="{py:.2f}" stroke="#dddddd"/>',
                      f'<text x="{left-12}" y="{py+5:.2f}" text-anchor="end" font-family="sans-serif" font-size="15">{tick:.4g}</text>',
                      f'<line x1="{px:.2f}" y1="{top}" x2="{px:.2f}" y2="{height-bottom}" stroke="#eeeeee"/>',
                      f'<text x="{px:.2f}" y="{height-bottom+27}" text-anchor="middle" font-family="sans-serif" font-size="15">{xtick:.4g}</text>'))
    lines.extend((f'<rect x="{x(zone_left):.2f}" y="{top}" width="{max(0, x(zone_right)-x(zone_left)):.2f}" height="{height-top-bottom}" fill="#f39c12" opacity="0.2"/>',
                  f'<line x1="{x(item["line_centre_keV"]):.2f}" y1="{top}" x2="{x(item["line_centre_keV"]):.2f}" y2="{height-bottom}" stroke="#e67e22" stroke-dasharray="8 6" stroke-width="2"/>',
                  f'<polyline points="{points}" fill="none" stroke="#5968e8" stroke-width="2"/>',
                  f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#222"/>',
                  f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#222"/>',
                  f'<text x="{(left+width-right)/2}" y="{height-18}" text-anchor="middle" font-family="sans-serif" font-size="18">Energy (keV)</text>',
                  f'<text x="24" y="{height/2}" text-anchor="middle" transform="rotate(-90 24 {height/2})" font-family="sans-serif" font-size="18">{"log1p(counts)" if log else "counts"}</text>',
                  '</svg>'))
    return "\n".join(lines).encode("utf-8")


# ------------------------------------------------------------ figure builders

def map_figure(cube, ch_start, ch_end, zmin=None, zmax=None,
               colorscale="Greys_r", log=False, m=None, q=None, roi=None, points=None,
               show_energy=True, grid=None, image=None,
               lasso_cells=None, lasso_visible=False, lasso_mode=False):
    """Current map: plain float64 channel sum, display options applied.

    ``image``: precomputed (H, W) sum from the UI cache; None -> reduce now.
    ``lasso_cells``/``lasso_visible``: the integrated lasso, drawn as its
    boundary cells when visible; ``lasso_mode`` switches the drag tool from
    box selection to lasso.
    """
    if image is None:
        image = map_from_channels(cube, ch_start, ch_end)
    if log:
        image = np.log1p(image)
        zmin = np.log1p(max(0.0, float(zmin))) if zmin is not None else None
        zmax = np.log1p(max(0.0, float(zmax))) if zmax is not None else None
    fig = px.imshow(image, color_continuous_scale=colorscale or "Greys_r",
                    aspect="equal", labels={"x": "x (col)", "y": "y (row)", "color": "sum"})
    fig.update_layout(dragmode="lasso" if lasso_mode else "select")
    if zmin is not None or zmax is not None:
        fig.update_coloraxes(cmin=float(zmin) if zmin is not None else None,
                             cmax=float(zmax) if zmax is not None else None)
    grid = np.asarray(grid, dtype=np.float64) if grid is not None else None
    if show_energy and m is not None:
        interval = f"{m * ch_start + (q or 0):.12g}–{m * ch_end + (q or 0):.12g} keV"
    elif show_energy and grid is not None and 0 <= ch_start < ch_end <= grid.shape[0]:
        # F4: the file energy axis (keV), even when non-uniform
        interval = f"{grid[ch_start]:.12g}–{grid[ch_end - 1]:.12g} keV"
    else:
        interval = f"{ch_start}–{ch_end} ADC channels"
    fig.update_layout(title=f"Integrated over {interval}",
                      margin=dict(l=40, r=10, t=55, b=30))
    if roi:
        y0, y1, x0, x1 = roi
        # Disable imshow's reversed autorange so the explicit row bounds win.
        fig.update_layout(xaxis_autorange=False, yaxis_autorange=False,
                          xaxis_range=[x0 - 0.5, x1 - 0.5],
                          yaxis_range=[y1 - 0.5, y0 - 0.5])
    if points:
        fig.add_scatter(x=[p[1] for p in points], y=[p[0] for p in points],
                        mode="markers", marker={"size": 10, "color": "white",
                                                  "line": {"color": "black", "width": 1}},
                        name="Selected points")
    if lasso_mode:
        # plotly's lasso over a bare heatmap selects nothing (empty points,
        # no range): an invisible scatter over all pixel centers gives the
        # lasso something to select
        rows, cols = np.indices(image.shape[:2])
        fig.add_scatter(x=cols.ravel().tolist(), y=rows.ravel().tolist(),
                        mode="markers", marker={"size": 2, "opacity": 0},
                        hoverinfo="skip", showlegend=False, name="__lasso_sel")
    if lasso_visible and lasso_cells:
        outline = _boundary_cells(_lasso_mask(lasso_cells, image.shape[0], image.shape[1]))
        oy, ox = np.nonzero(outline)
        fig.add_scatter(x=ox.tolist(), y=oy.tolist(), mode="markers",
                        marker={"size": 5, "color": _ACCENT,
                                "line": {"color": "white", "width": 0.5}},
                        name="Lasso selection", hoverinfo="skip")
    return fig


def spectrum_figure(cube, roi=None, points=None, m=None, q=None, channel_range=None,
                    log=False, show_energy=True, grid=None, spectrum=None, lasso=False,
                    rescale_y=False):
    """Current spectrum: plain float64 pixel sum (lasso, then points, win over ROI).

    With m != 0 the x-axis is the calibrated energy axis E = m*i + q (keV);
    with a file energy grid it is that grid (F4); with show_energy=False the
    axis is always raw ADC channels (the calibration-check toggle).
    ``spectrum``: precomputed (C,) sum from the UI cache; None -> reduce now.
    ``rescale_y``: with a channel window active, fit the y-axis to the data
    inside that window instead of the full-spectrum autorange.
    """
    H, W, C = cube.shape
    if lasso:
        # lasso area only; ``spectrum`` must be the precomputed lasso sum
        selection = "Lasso selection"
        spec = spectrum
    elif points:
        selection = "Points: " + "; ".join(f"(row {y}, col {x})" for y, x in points)
        spec = (spectrum_from_points(cube, [p[0] for p in points],
                                     [p[1] for p in points])
                if spectrum is None else spectrum)
    else:
        y0, y1, x0, x1 = roi if roi else [0, H, 0, W]
        selection = f"Box: y {y0}–{y1}, x {x0}–{x1}"
        spec = (spectrum_from_roi(cube, y0, y1, x0, x1)
                if spectrum is None else spectrum)
    if log:
        spec = np.log1p(spec)
    grid = np.asarray(grid, dtype=np.float64) if grid is not None else None
    if show_energy and m is not None:
        e = calibrate(C, m, q or 0.0)
        x, xlab = e, f"E (keV; m={m}, q={q or 0})"
    elif show_energy and grid is not None and grid.shape[0] == C:
        x, xlab = grid, "E (keV; file axis)"
    else:
        x, xlab = np.arange(C), "channel (ADC)"
    # go.Scatter (not px.line): px.line wants a pandas frame for plain arrays
    fig = go.Figure(go.Scatter(x=x, y=spec, mode="lines"))
    fig.update_layout(title=selection, xaxis_title=xlab,
                      yaxis_title="log1p(counts)" if log else "counts",
                      margin=dict(l=50, r=10, t=55, b=30))
    if channel_range:
        start, end = channel_range
        if show_energy and m is not None:
            limits = [m * i + (q or 0.0) for i in (start - 0.5, end - 0.5)]
        elif (show_energy and grid is not None and grid.shape[0] == C
                and 0 <= start < end <= C):
            limits = [float(grid[start]), float(grid[end - 1])]
        else:
            limits = [start - 0.5, end - 0.5]
        fig.update_xaxes(range=sorted(limits))
        if rescale_y and spec is not None and 0 <= start < end <= C:
            # fit the y-axis to the visible window (spec is already log1p'd
            # when log=True, so this works in both scales); zero data keeps
            # the default autorange
            win_max = float(np.max(spec[start:end]))
            if win_max > 0:
                fig.update_yaxes(range=[0, win_max * 1.05])
    return fig


# ----------------------------------------------------------------------- app

def _as_array(cube):
    """Accept None, an ndarray, or an XrfCube (uses its .array)."""
    if cube is None:
        return None
    if isinstance(cube, np.ndarray):
        arr = cube
    else:
        arr = getattr(cube, "array", None)
        if arr is None:
            raise TypeError(f"cube must be an XrfCube or ndarray, got {type(cube).__name__}")
    arr = validate_cube_array(arr, "cube")
    return arr


def _empty_figure(label):
    fig = go.Figure()
    fig.update_layout(
        xaxis=dict(visible=False), yaxis=dict(visible=False),
        annotations=[dict(text=label, showarrow=False, font=dict(size=18))],
        margin=dict(l=10, r=10, t=30, b=10),
    )
    return fig


# ------------------------------------------- optional clustering (xrf-fgk) ---
_MEMBERSHIP_CMAPS = ("Gray", "Viridis", "Jet", "Reds", "Blues", "Greens", "Yellows")
_MEMBERSHIP_SCALES = {  # canonical names pass through unchanged
    "Gray": [[0., "#000000"], [1., "#ffffff"]],
    "Yellows": [[0., "#fffde7"], [0.5, "#fdd835"], [1., "#827717"]],
}


def _variance_figure(ratios, n_pca):
    """Individual + cumulative explained variance. The preview shows the M
    computed components; the ratio is relative to the TOTAL variance of the
    selected matrix, so the last cumulative point is <= 100%."""
    ratios = np.asarray(ratios, dtype=float)
    n_pca = max(1, min(int(n_pca), len(ratios)))
    pcs = np.arange(1, len(ratios) + 1)
    fig = go.Figure()
    fig.add_bar(x=pcs, y=100 * ratios, name="Individual")
    fig.add_scatter(x=pcs, y=100 * np.cumsum(ratios), mode="lines+markers",
                    name="Cumulative")
    fig.add_vline(x=n_pca, line_dash="dash", line_color="#f6c344",
                  annotation_text=f"{n_pca} retained")
    fig.update_layout(xaxis_title="Principal component",
                      yaxis_title="Explained variance (%)", yaxis_range=[0, 100],
                      title=f"{100 * ratios[:n_pca].sum():.1f}% of total variance retained "
                            f"(first {len(ratios)} PCs shown)",
                      margin=dict(l=55, r=15, t=55, b=40))
    return fig


def _labels_figure(z, k):
    """Dominant-cluster map: exactly K discrete colors for labels 1..K."""
    colors = sample_colorscale("Turbo", [i / (k - 1) for i in range(k)])
    scale = [[b, c] for i, c in enumerate(colors) for b in (i / k, (i + 1) / k)]
    fig = px.imshow(z, color_continuous_scale=scale, aspect="equal",
                    labels={"x": "x (col)", "y": "y (row)", "color": "cluster"})
    fig.update_coloraxes(cmin=0.5, cmax=k + 0.5,
                     colorbar=dict(tickvals=[0.5 + i for i in range(k)],
                                   ticktext=[f"Cluster {i + 1}" for i in range(k)]))
    fig.update_layout(title="Dominant cluster (argmax membership)",
                      margin=dict(l=40, r=10, t=55, b=30))
    return fig


def _membership_figure(z, cluster, cmap="Gray"):
    return _elemental_map_figure(z, f"Cluster {cluster} membership", 0.0, 1.0,
                                 colorscale=_MEMBERSHIP_SCALES.get(cmap, cmap),
                                 color_label="membership")


def _analysis_selection(cube, acq_mask, roi, ch, scope_spatial, scope_spectral):
    """Resolve the analysis selection: (H, W) boolean mask + increasing
    original channel indices. Zoom/pan state is never applied here."""
    if cube is None:
        raise ValueError("Load a cube first")
    h, w, c = cube.shape
    base = acq_mask if acq_mask is not None else np.ones((h, w), bool)
    if scope_spatial == "roi":
        y0, y1, x0, x1 = (int(v) for v in (roi or [0, h, 0, w]))
        box = np.zeros((h, w), bool)
        box[max(0, min(y0, h)):max(0, min(y1, h)),
            max(0, min(x0, w)):max(0, min(x1, w))] = True
        mask = base & box
    else:
        mask = base
    if scope_spectral == "interval":
        s, e = (int(v) for v in (ch or [0, c]))
        if not 0 <= s < e <= c:
            raise ValueError("Empty channel interval — set a valid interval first")
        channels = np.arange(s, e)
    else:
        channels = np.arange(c)
    return mask, channels


def _membership_card(cluster, figure=None):
    return dbc.Card(dbc.CardBody([
        dbc.Label(f"Cluster {cluster} colorscale"),
        dcc.Dropdown(id={"type": "analysis-membership-cmap", "cluster": cluster},
                     options=[{"label": n, "value": n} for n in _MEMBERSHIP_CMAPS],
                     value="Gray", clearable=False),
        dcc.Graph(id={"type": "analysis-membership-plot", "cluster": cluster},
                  figure=figure)],
        className="mb-2"))


def _clustering_panel():
    """Optional spectral-analysis accordion (mounted only when the xrf-fgk
    extra is installed). No computation at open time: placeholders until
    Run PCA / Run clustering."""
    def number(label, ident, value, minimum, step=1):
        # type: (str, str, float, "int | float", float) -> dbc.Col
        return dbc.Col([dbc.Label(label, html_for=ident),
                        dbc.Input(id=ident, type="number", value=value,
                                  min=minimum, step=step)], xs=6, md=3)
    return dbc.Accordion([
        dbc.AccordionItem([
            html.P("Analyze the selected spectra with PCA, then fuzzy-GK-cluster "
                   "the retained PCA scores."),
            dbc.Row([
                dbc.Col([dbc.Label("Spatial scope"), dcc.Dropdown(
                    id="analysis-spatial-scope", options=[
                        {"label": "Full acquired map", "value": "full"},
                        {"label": "Current ROI", "value": "roi"}],
                    value="full", clearable=False)], md=6),
                dbc.Col([dbc.Label("Spectral scope"), dcc.Dropdown(
                    id="analysis-spectral-scope", options=[
                        {"label": "Full spectrum", "value": "full"},
                        {"label": "Current interval", "value": "interval"}],
                    value="full", clearable=False)], md=6),
            ], className="g-2 mb-2"),
            html.Div(id="analysis-input-summary", role="status", className="small"),
            html.H5("1. Principal component analysis", style={"color": _ACCENT}),
            dbc.Row([number("Retained PCs (N_pca)", "analysis-n-pca", 5, 1)],
                    className="g-2"),
            dbc.Checklist(id="analysis-standardize", options=[
                {"label": "Standardize each energy channel across pixels",
                 "value": "yes"}], value=["yes"],
                labelStyle={"color": "var(--bs-body-color)"}),
            dbc.Button("Run PCA", id="analysis-run-pca", n_clicks=0, disabled=True,
                       color="primary", className="my-2"),
            html.Div(id="analysis-pca-status", role="status", className="small"),
            dcc.Graph(id="analysis-variance",
                      figure={"data": [], "layout": {"title": "Run PCA to view explained variance"}}),
            dbc.Row(className="g-2 align-items-center", children=[
                dbc.Col(dbc.Button("Previous", id="analysis-pc-prev", n_clicks=0,
                                   outline=True, color="secondary"), width="auto"),
                dbc.Col(html.Span(id="analysis-pc-position"), width="auto"),
                dbc.Col(dbc.Button("Next", id="analysis-pc-next", n_clicks=0,
                                   outline=True, color="secondary"), width="auto"),
            ]),
            dcc.Graph(id="analysis-pc-map",
                      figure={"data": [], "layout": {"title": "Run PCA to view the score maps"}}),
            html.Hr(),
            html.H5("2. Fuzzy Gustafson–Kessel clustering", style={"color": _ACCENT}),
            dbc.Row([number("Clusters (K)", "analysis-k", 4, 2),
                     number("Fuzzifier (m)", "analysis-m", 2.3, 1.01, 0.1),
                     number("Maximum iterations", "analysis-max-iter", 200, 1),
                     number("Random seed", "analysis-seed", 0, 0)], className="g-2"),
            dbc.Button("Run clustering", id="analysis-run-gk", n_clicks=0, disabled=True,
                       color="primary", className="my-2"),
            html.Div(id="analysis-gk-status", role="status", className="small"),
            html.P("Cluster IDs are categorical. Membership values are not "
                   "calibrated probabilities.", className="small"),
            dcc.Graph(id="analysis-labels",
                       figure={"data": [], "layout": {"title": "Run clustering to view the dominant-cluster map"}},
                       style={"height": 420}),
            html.Div(id="analysis-membership-gallery"),
        ], title="Spectral analysis · PCA & fuzzy clustering", item_id="spectral-analysis"),
    ], id="analysis-accordion", start_collapsed=True)


def build_app(cube=None):
    """Dash app for an XRF cube. Run with app.run(...) or
    app.run(jupyter_mode=True) inside a notebook.

    ``cube`` may be an XrfCube, a (H, W, C) ndarray, or None (M6: start
    empty, load via upload or link in the UI).
    """
    arr = _as_array(cube)
    state = {"cube": arr,
             "name": Path(getattr(cube, "path", "") or "cube").name,
             "energy": getattr(cube, "energy", None),
             "mask": getattr(cube, "mask", None),
             "cal_source": ("file" if getattr(cube, "energy", None) is not None
                            else None),  # provenance of cal-store: "file" | "manual"
             "metadata": getattr(cube, "metadata", None),
             "revision": 0,   # server-side dataset revision (F11)
             "result": None,  # committed ResultRecord, or None
             "map_cache": None,   # last (H, W) sum, keyed (revision, s, e)
             "spec_cache": None,  # last (C,) sum, keyed (revision, selection)
             "pca": None,   # committed PCAState (xrf-fgk extra) or None
             "gk": None,    # committed ClusteringState or None
             "clustering_sig": None,  # selection signature the results belong to
             "controls_rev": 0,   # bumped by _analysis_controls on every fire
             "gk_running": False, # a GK job is in flight (serializes runs)
             "lasso_cells": None}  # integrated lasso cells [col, row], or None
    state_lock = threading.Lock()  # guards revision bump, result commit, cache slots

    def _active_grid(calibration):
        """File energy grid (uniform or not) unless a MANUAL calibration has
        been applied. Provenance, not a numeric likeness to the grid fit: a
        manual Apply always wins, even when its m/q coincides with the fit
        (audit must-fix #4)."""
        if calibration:
            with state_lock:
                if state["cal_source"] == "manual":
                    return None
        with state_lock:
            return state["energy"]

    def _cached_map_image(c, revision, s, e):
        """Last (H, W) channel sum for (revision, s, e): a palette, ROI,
        title or scale change must not re-run the reduction (audit item 15)."""
        key = (revision, int(s), int(e))
        with state_lock:
            hit = state["map_cache"]
        if hit is not None and hit[0] == key:
            return hit[1]
        image = map_from_channels(c, s, e, state.get("mask"))
        with state_lock:
            state["map_cache"] = (key, image)
        return image

    def _cached_spectrum(c, revision, roi, pts, lasso_cells=None):
        """Last (C,) sum for (revision, selection): same rule as _cached_map_image."""
        if lasso_cells:
            key = (revision, "lasso", tuple(tuple(p) for p in lasso_cells))
            get = lambda: spectrum_from_mask(c, _lasso_mask(lasso_cells,
                                                            c.shape[0], c.shape[1]),
                                              state.get("mask"))
        elif pts:
            key = (revision, "pts", tuple(tuple(p) for p in pts))
            get = lambda: spectrum_from_points(c, [p[0] for p in pts],
                                               [p[1] for p in pts], state.get("mask"))
        else:
            y0, y1, x0, x1 = roi if roi else [0, c.shape[0], 0, c.shape[1]]
            key = (revision, "roi", y0, y1, x0, x1)
            get = lambda: spectrum_from_roi(c, y0, y1, x0, x1, state.get("mask"))
        with state_lock:
            hit = state["spec_cache"]
        if hit is not None and hit[0] == key:
            return hit[1]
        spec = get()
        with state_lock:
            state["spec_cache"] = (key, spec)
        return spec
    H, W, C = arr.shape if arr is not None else (0, 0, 0)
    app = _XrfDash(__name__, external_stylesheets=[dbc.themes.DARKLY],
                   assets_folder=str(Path(__file__).parent / "assets"))
    # Optional spectral-analysis accordion: mounted only when the xrf-fgk
    # extra is installed, so the base app stays byte-for-byte identical.
    clustering_children = ([_clustering_panel(),
                            dcc.Store(id="analysis-pc-index", data=0)]
                           if clustering_available() else [])
    app.layout = dbc.Container(fluid=True, style=_DASH_DARK_VARS, children=[
        dbc.Row([
            dbc.Col([
                html.H3("XRF visualizer", style={"display": "inline-block", "margin-right": 12}),
                html.Span(id="cube-name",
                          children=f"— {H} x {W} x {C}" if arr is not None else "— no cube loaded",
                          style={"verticalAlign": "middle"}),
            ]),
            dbc.Col([
                dbc.Button("Change file", id="change-file", n_clicks=0,
                           outline=True, color="secondary"),
            ], width="auto"),
        ]),
        dbc.Navbar(
            [dbc.NavbarBrand("single-point spectrum & map from a 3-D XRF cube")],
            color=_ACCENT,
        ),
        html.Br(),
        # --- M6 file loading (was the top inputs block) ---
        dbc.Row([
            dbc.Col(md=5, children=[
                dcc.Upload(
                    id="upload",
                    children=html.Div("Upload .ome.tif[f] / .fits / .npz / .h5 / .npy (drag & drop or click)",
                                      style={"display": "inline-block", "width": "100%",
                                             "lineHeight": "50px", "border": "1px dashed #999",
                                             "textAlign": "center"}),
                    multiple=False,
                ),
            ]),
            dbc.Col(md=4, children=[
                dbc.Input(id="url", type="text",
                          placeholder="https://… (share/download link: ownCloud, nextCloud, Zenodo, …)",
                          style={"width": "100%"}),
            ]),
            dbc.Col(md=3, children=[
                dbc.Button("Load from link", id="load-url", n_clicks=0,
                           outline=True, color="info"),
            ]),
        ]),
        html.Div(id="load-msg", style={"color": "orange"}),
        # --- body: 5/7 split like the legacy app ---
        dbc.Row([
            ### map column
            dbc.Col(md=5, children=[
                dbc.Col(html.H4("XRF Map", style={"color": _ACCENT}),
                        width={"size": 6, "offset": 3}),
                html.Div(dcc.Graph(id="map", responsive=True,
                                   config={"doubleClick": "reset"},
                                   style={"height": "100%", "width": "100%"}),
                         id="map-frame", style={"width": "100%",
                                                 "aspectRatio": W / H if H else 1}),
                dbc.Row(className="g-2 align-items-center mb-2", children=[
                    dbc.Col([dbc.Label("zmin", html_for="zmin"), dbc.Input(id="zmin", type="number")], width=2),
                    dbc.Col([dbc.Label("zmax", html_for="zmax"), dbc.Input(id="zmax", type="number")], width=2),
                    dbc.Col([dbc.Label("colormap", html_for="colorscale"), dcc.Dropdown(id="colorscale",
                                 options=[{"label": n, "value": n} for n in _COLORSCALES],
                                 value="Greys_r")], width=3),
                    dbc.Col(dcc.Checklist(id="log", options=[{"label": "log", "value": "log"}],
                                          value=[], labelStyle={"color": "var(--bs-body-color)"}),
                            width=1, className="pt-4"),
                    dbc.Col(dbc.Button("Apply scale", id="apply-scale", n_clicks=0,
                                       size="sm", outline=True, color="info"), width=2),
                    dbc.Col(dbc.Button("Reset scale", id="reset-scale", n_clicks=0,
                                       size="sm", outline=True, color="secondary"), width=2),
                ]),
                dbc.Row(className="g-2 align-items-end mb-2", children=[
                    dbc.Col(dcc.Checklist(id="rescale-y",
                                          options=[{"label": "Rescale Y on zoom",
                                                    "value": "rescale-y"}],
                                          value=["rescale-y"],
                                          labelStyle={"color": "var(--bs-body-color)"}),
                             width=6),
                    dbc.Tooltip("Checked: when an energy region is selected (zoom or interval), the spectrum y-axis rescales to the data inside that region. Unchecked: the y-scale stays that of the full spectrum.",
                                target="rescale-y", placement="top"),
                ]),
                html.B("Interval → map"),
                dbc.Row(className="g-2 align-items-end mb-2", children=[
                    dbc.Col([dbc.Label("ch begin", html_for="ch-s"), dbc.Input(id="ch-s", type="number", value=0)], width=4),
                    dbc.Col([dbc.Label("ch end", html_for="ch-e"), dbc.Input(id="ch-e", type="number", value=C)], width=4),
                    dbc.Col(dbc.Button("Apply interval", id="apply-ch", n_clicks=0, outline=True, color="info"), width=4),
                ]),
                html.B("Energy interval → map (keV)"),
                dbc.Row(className="g-2 align-items-end mb-2", children=[
                    dbc.Col([dbc.Label("E begin", html_for="e-s"), dbc.Input(id="e-s", type="number", step="any")], width=4),
                    dbc.Col([dbc.Label("E end", html_for="e-e"), dbc.Input(id="e-e", type="number", step="any")], width=4),
                    dbc.Col(dbc.Button("Apply energy interval", id="apply-energy", n_clicks=0,
                                       outline=True, color="info", disabled=True), width=4),
                ]),
                html.Div(id="energy-msg", className="text-info small"),
                html.B("Lasso selection"),
                dbc.Row(className="g-2 align-items-center mb-2", children=[
                    dbc.Col(dbc.Button("Lasso", id="lasso-toggle", n_clicks=0, size="sm",
                                       outline=True, color="info"), width=3),
                    dbc.Col(dbc.Button("Integrate lasso", id="lasso-apply", n_clicks=0, size="sm",
                                       outline=True, color="info"), width=4),
                    dbc.Col(dbc.Button("Show/hide lasso", id="lasso-toggle-visible", n_clicks=0,
                                       size="sm", outline=True, color="secondary"), width=4),
                    dbc.Col(dbc.Button("Reset lasso", id="lasso-reset", n_clicks=0, size="sm",
                                       outline=True, color="danger"), width=3),
                ]),
                html.Div(id="lasso-msg", className="text-info small"),
                dbc.Button("Download current map", id="download-map", n_clicks=0,
                           outline=True, color="info", className="w-100"),
            ]),
            ### spectrum column
            dbc.Col(md=7, children=[
                dbc.Col(html.H4("XRF Spectrum", style={"color": _ACCENT}),
                        width={"size": 6, "offset": 3}),
                dcc.Graph(id="spectrum", style={"height": "60vh"}),
                dbc.Button("Download spectrum (CSV + JSON)", id="download-spectrum",
                           n_clicks=0, outline=True, color="info", className="w-100"),
                html.B("ROI (rows y, cols x) → spectrum"),
                dbc.Row(className="g-2 mb-2", children=[
                    dbc.Col([dbc.Label("x0", html_for="roi-x0"), dbc.Input(id="roi-x0", type="number", value=0)], width=6),
                    dbc.Col([dbc.Label("x1", html_for="roi-x1"), dbc.Input(id="roi-x1", type="number", value=W)], width=6),
                    dbc.Col([dbc.Label("y0", html_for="roi-y0"), dbc.Input(id="roi-y0", type="number", value=0)], width=6),
                    dbc.Col([dbc.Label("y1", html_for="roi-y1"), dbc.Input(id="roi-y1", type="number", value=H)], width=6),
                    dbc.Col(dbc.Button("Apply ROI", id="apply-roi", n_clicks=0, outline=True, color="info"), width=12),
                ]),
                html.B("Points → spectrum"),
                dbc.Row(className="g-2 align-items-end mb-2", children=[
                    dbc.Col([dbc.Label("rows", html_for="pt-rows"), dbc.Input(id="pt-rows", type="text", placeholder="10, 19")], width=4),
                    dbc.Col([dbc.Label("cols", html_for="pt-cols"), dbc.Input(id="pt-cols", type="text", placeholder="30, 39")], width=4),
                    dbc.Col(dbc.Button("Apply points", id="apply-points", n_clicks=0, outline=True, color="info"), width=4),
                    dbc.Col(dbc.Button("Clear selection", id="clear", n_clicks=0, outline=True, color="danger"), width=12),
                ]),
                html.B("Calibration (keV = m × channel + q)"),
                dbc.Row(className="g-2 align-items-end", children=[
                    dbc.Col([dbc.Label("m", html_for="m"), dcc.Input(
                        id="m", type="text", value="", className="form-control")], width=6),
                    dbc.Col([dbc.Label("q", html_for="q"), dcc.Input(
                        id="q", type="text", value="", className="form-control")], width=6),
                    dbc.Col(dbc.Button("Apply calibration", id="apply-calibration", n_clicks=0, outline=True, color="info"), width=12),
                    dbc.Col(html.Div(id="cal-msg", className="text-info small"), width=12),
                    dbc.Col(dcc.Checklist(id="show-energy", options=[
                        {"label": "X-axis: Energy (keV) — swap ADC/Energy to check calibration",
                         "value": "energy"}], value=[],
                        labelStyle={"color": "var(--bs-body-color)"}), width=12),
                ]),
                html.B("Fit calibration from channel/energy points"),
                dbc.Row(className="g-2 align-items-end mt-1", children=[
                    dbc.Col([dbc.Label("x (integer channel)"), dbc.Input(
                        id="cal-point-x", type="number", step=1)], width=3),
                    dbc.Col([dbc.Label("y (energy, keV)"), dcc.Input(
                        id="cal-point-y", type="text", className="form-control",
                        placeholder="e.g. 6.404123456")], width=4),
                    dbc.Col(dbc.Button("Add point", id="cal-point-add", n_clicks=0,
                                       outline=True, color="info"), width=2),
                    dbc.Col(dbc.Button("Fit & apply", id="cal-point-fit", n_clicks=0,
                                       disabled=True, outline=True, color="info"), width=3),
                    dbc.Col(html.Div(id="cal-point-rows"), width=12),
                    dbc.Col(html.Div(id="cal-point-msg", className="text-info small"), width=12),
                ]),
                dbc.Row(className="g-2 align-items-end mt-1", children=[
                    dbc.Col([dbc.Label("Select Line"), dcc.Dropdown(
                        id="line-select", options=[
                            {"label": f"{line['element']} ({line['value']:g} keV)", "value": line["value"]}
                            for line in _XRF_LINES], placeholder="Search XRF line…",
                        searchable=True, clearable=False)], width=5),
                    dbc.Col([dbc.Label("Select width (keV)"), dbc.Input(
                        id="line-width", type="number", min=0, step="any", value=0.1)], width=4),
                    dbc.Col(dbc.Button("Apply", id="apply-line", n_clicks=0, disabled=True,
                                       outline=True, color="info"), width=3),
                    dbc.Col(html.Div(id="line-selected", className="text-info small"), width=12),
                    dbc.Col(html.Div(id="line-msg", className="text-info small"), width=12),
                ]),
            ]),
        ]),
        html.Hr(),
        # F7: the elemental-maps exporter lives in its own accordion (like
        # the analysis one), collapsed by default. The two plots get an
        # explicit height: their auto-sized re-render on calibration
        # overflowed the notebook-iframe layout and covered the accordion.
        dbc.Accordion([
            dbc.AccordionItem([
                dbc.Row(className="g-2 align-items-end mb-2", children=[
                    dbc.Col([dbc.Label("Add XRF line"), dcc.Dropdown(
                        id="elemental-add-line", options=[
                            {"label": f"{line['element']} ({line['value']:g} keV)", "value": i}
                            for i, line in enumerate(_XRF_LINES)],
                        placeholder="Search XRF line…", searchable=True, clearable=True)], width=5),
                    dbc.Col(dbc.Button("Add line", id="elemental-add", n_clicks=0,
                                       outline=True, color="info", disabled=True), width=2),
                    dbc.Col(dcc.Checklist(id="elemental-shared-scale", options=[
                        {"label": "Same scale for all", "value": "shared"}],
                        value=["shared"], labelStyle={"color": "var(--bs-body-color)"}), width=3),
                    dbc.Col(dbc.Button("Compute", id="elemental-compute", n_clicks=0,
                                       outline=True, color="info", disabled=True), width=2),
                ]),
                html.Div(id="elemental-rows"),
                html.Div(id="elemental-msg", className="text-info small"),
                dbc.Row(className="g-2 align-items-center", children=[
                    dbc.Col(dbc.Button("Previous", id="elemental-prev", n_clicks=0,
                                       outline=True, color="secondary"), width="auto"),
                    dbc.Col(html.Span(id="elemental-position"), width="auto"),
                    dbc.Col(dbc.Button("Next", id="elemental-next", n_clicks=0,
                                       outline=True, color="secondary"), width="auto"),
                    dbc.Col(dbc.Button("Download all PNGs (ZIP)", id="elemental-download",
                                       n_clicks=0, outline=True, color="info"), width="auto"),
                ]),
                dbc.Row(className="g-2", children=[
                    dbc.Col(dcc.Graph(id="elemental-map", responsive=True,
                                      style={"height": 450}), md=6),
                    dbc.Col(dcc.Graph(id="elemental-spectrum", responsive=True,
                                      style={"height": 450}), md=6),
                ]),
            ], title="Elemental maps (full field)", item_id="elemental-maps"),
        ], id="elemental-accordion", start_collapsed=True),
        html.Div(id="msg", style={"color": "orange"}),
        *clustering_children,
        dcc.Store(id="roi-store", data=[0, H, 0, W]),
        dcc.Store(id="ch-store", data=[0, C]),
        dcc.Store(id="points-store", data=[]),
        dcc.Store(id="scale-store", data={"zmin": None, "zmax": None}),
        dcc.Store(id="cal-store", data=None),
        dcc.Store(id="xmode-store", data=False),
        dcc.Store(id="cal-points-store", data=[]),
        dcc.Store(id="elemental-rows-store", data=[]),
        dcc.Store(id="elemental-meta", data=[]),
        dcc.Store(id="elemental-index", data=0),
        dcc.Store(id="cal-input-store", data=None),
        dcc.Store(id="gen", data=0),
        dcc.Download(id="map-download"),
        dcc.Download(id="spectrum-download"),
        dcc.Download(id="elemental-download-data"),
        dcc.Store(id="map-reset-store", data=0),
        dcc.Store(id="map-bind-store", data=0),
        dcc.Store(id="lasso-cells-store", data=None),
        dcc.Store(id="lasso-mode", data=False),
        dcc.Store(id="lasso-active", data=False),
        dcc.Store(id="lasso-visible", data=False),
        dcc.Store(id="lasso-sig", data=0),
    ])

    @app.callback(Output("map", "figure"),
                  Input("ch-store", "data"), Input("roi-store", "data"),
                  Input("points-store", "data"), Input("colorscale", "value"), Input("log", "value"),
                  Input("scale-store", "data"), Input("cal-store", "data"),
                  Input("xmode-store", "data"), Input("gen", "data"),
                  Input("lasso-active", "data"), Input("lasso-visible", "data"),
                  Input("lasso-mode", "data"), Input("lasso-sig", "data"))
    def _map_figure(ch, roi, points, cscale, log, scale, calibration, xmode, _gen,
                    lasso_active, lasso_visible, lasso_mode, _lasso_sig):
        c, rev = state["cube"], state["revision"]
        if c is None:
            return _empty_figure("No cube loaded — upload a file or paste a link above")
        s, e = ch or [0, c.shape[2]]
        # F3: None means "not set" only; an empty interval (e <= s) stays
        # empty and renders zero maps instead of the full channel range.
        if s is None:
            s = 0
        if e is None:
            e = c.shape[2]
        # dash 4.5: single Output -> return the raw value (no [..] wrap)
        scale = scale or {}
        m, q = (calibration or {}).get("m"), (calibration or {}).get("q")
        grid = _active_grid(calibration)
        with state_lock:
            lasso_cells = state["lasso_cells"] if lasso_active else None
        image = _cached_map_image(c, rev, s, e)
        # Explicit scale bounds win; the auto range comes from the full map
        # finite values (RAW counts, shared rule) — the single log1p stays in
        # the figure/PNG encoder (audit must-fix #2).
        zmin, zmax = scale.get("zmin"), scale.get("zmax")
        if zmin is None or zmax is None:
            lo, hi = _map_autorange(image)
            zmin = lo if zmin is None else zmin
            zmax = hi if zmax is None else zmax
        return map_figure(c, s, e, zmin, zmax,
                          cscale, bool(log), m, q, roi, points,
                          show_energy=_x_on(xmode, m, grid), grid=grid,
                          image=image,
                          lasso_cells=lasso_cells,
                          lasso_visible=bool(lasso_visible),
                          lasso_mode=bool(lasso_mode))

    app.clientside_callback(
        """function(figure) {
            const root = document.getElementById("map");
            if (root && !root.__mapResetBound) {
                root.__mapResetBound = true;
                root.addEventListener("dblclick", function(event) {
                    const plot = root.querySelector(".js-plotly-plot");
                    if (plot && plot.contains(event.target)) {
                        window.dash_clientside.set_props("map-reset-store", {data: Date.now()});
                    }
                }, true);
            }
            return Date.now();
        }""",
        Output("map-bind-store", "data"), Input("map", "figure"),
    )

    app.clientside_callback(
        """function(n) {
            if (!n) return window.dash_clientside.no_update;
            return {
                m: document.getElementById("m").value,
                q: document.getElementById("q").value
            };
        }""",
        Output("cal-input-store", "data"), Input("apply-calibration", "n_clicks"),
        prevent_initial_call=True,
    )

    @app.callback(Output("map-frame", "style"), Input("roi-store", "data"))
    def _map_frame_style(roi):
        c = state["cube"]
        if c is None:
            return {"width": "100%", "aspectRatio": 1}
        H, W = c.shape[:2]
        y0, y1, x0, x1 = _clamp_roi(H, W, *(roi or [0, H, 0, W]))
        if y1 <= y0 or x1 <= x0:
            y0, y1, x0, x1 = 0, H, 0, W
        return {"width": "100%", "aspectRatio": (x1 - x0) / (y1 - y0)}

    @app.callback(Output("map-download", "data"), Input("download-map", "n_clicks"),
                  State("ch-store", "data"), State("roi-store", "data"),
                  State("colorscale", "value"), State("log", "value"),
                  State("scale-store", "data"), State("lasso-visible", "data"),
                  prevent_initial_call=True)
    def _download_map(_n, channels, roi, colorscale, log, scale, lasso_visible):
        c, rev = state["cube"], state["revision"]
        if c is None:
            return no_update
        start, end = channels or [0, c.shape[2]]
        image = _cached_map_image(c, rev, start, end)
        # F7: the limits come from the full map, before the ROI crop —
        # exactly what the on-screen figure normalizes with. Finite values
        # only, RAW counts, shared rule: the single log1p stays in the
        # encoder (audit must-fix #2).
        scale = scale or {}
        zmin = scale.get("zmin")
        zmax = scale.get("zmax")
        if zmin is None or zmax is None:
            lo, hi = _map_autorange(image)
            zmin = lo if zmin is None else zmin
            zmax = hi if zmax is None else zmax
        full_h, full_w = image.shape
        if roi:
            y0, y1, x0, x1 = _clamp_roi(*image.shape, *roi)
            image = image[y0:y1, x0:x1]
        else:
            y0, y1, x0, x1 = 0, full_h, 0, full_w
        if image.size == 0:
            return no_update
        # lasso outline in the export when the lasso is active AND visible
        with state_lock:
            lasso_cells = state["lasso_cells"]
        overlay = None
        if lasso_cells and lasso_visible:
            region = _boundary_cells(_lasso_mask(lasso_cells, full_h, full_w))[y0:y1, x0:x1]
            overlay = region if region.any() else None
        png = _map_png_bytes(image, colorscale or "Greys_r", zmin, zmax, bool(log),
                             overlay=overlay)
        return dcc.send_bytes(png, "xrf_map.png")

    @app.callback(Output("spectrum-download", "data"),
                  Input("download-spectrum", "n_clicks"),
                  State("roi-store", "data"), State("points-store", "data"),
                  State("ch-store", "data"), State("log", "value"),
                  State("cal-store", "data"), State("xmode-store", "data"),
                  State("lasso-active", "data"), State("lasso-visible", "data"),
                  prevent_initial_call=True)
    def _download_spectrum(_n, roi, pts, channels, log, calibration, xmode,
                           lasso_active, lasso_visible):
        c = state["cube"]
        if c is None:
            return no_update
        H, W, _ = c.shape
        if pts:
            pts = [p for p in pts if 0 <= p[0] < H and 0 <= p[1] < W] or None
        m, q = (calibration or {}).get("m"), (calibration or {}).get("q")
        grid = _active_grid(calibration)
        with state_lock:
            lasso_cells = (state["lasso_cells"]
                           if (lasso_active and lasso_visible) else None)
        rev = state["revision"]
        # same selection cascade as _spec_figure: lasso > points > ROI > full
        if lasso_cells:
            spec = _cached_spectrum(c, rev, roi, None, lasso_cells)
            selection = {"type": "lasso", "cell_count": len(lasso_cells)}
        elif pts:
            spec = _cached_spectrum(c, rev, roi, pts)
            selection = {"type": "points", "count": len(pts),
                         "points_row_col": [[int(p[0]), int(p[1])] for p in pts]}
        elif roi and list(roi) != [0, H, 0, W]:
            spec = _cached_spectrum(c, rev, roi, None)
            selection = {"type": "roi", "y0": int(roi[0]), "y1": int(roi[1]),
                         "x0": int(roi[2]), "x1": int(roi[3])}
        else:
            spec = _cached_spectrum(c, rev, None, None)
            selection = {"type": "full_field", "shape": [int(H), int(W)]}
        spec = np.asarray(spec)
        # channels always; energy column whenever the cube is calibrated
        energy, energy_axis = None, None
        if m is not None:
            energy = calibrate(len(spec), m, q or 0.0)
            energy_axis = f"linear, m={m}, q={q or 0.0} (keV per channel)"
        elif grid is not None and grid.shape[0] == len(spec):
            energy = np.asarray(grid, dtype=np.float64)
            energy_axis = "file energy grid"
        out = StringIO()
        writer = csv.writer(out)
        writer.writerow(["channel", "energy_keV", "counts"]
                        if energy is not None else ["channel", "counts"])
        for i in range(len(spec)):
            if energy is not None:
                writer.writerow([i, f"{energy[i]:.10g}", int(spec[i])])
            else:
                writer.writerow([i, int(spec[i])])
        meta = {
            "source_file": state.get("name"),
            "cube_shape": [int(v) for v in c.shape],
            "selection": selection,
            "display_channel_range": ([int(channels[0]), int(channels[1])]
                                      if channels else None),
            "counts": "raw counts summed over the selected cells",
            "log1p_in_plot": bool(log),
            "energy_axis": energy_axis,
            "calibration": {"m": m, "q": q or 0.0} if m is not None else None,
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        archive = BytesIO()
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
            bundle.writestr("spectrum.csv", out.getvalue().encode("utf-8"))
            bundle.writestr("metadata.json", json.dumps(meta, indent=2).encode("utf-8"))
        return dcc.send_bytes(archive.getvalue(), "xrf_spectrum.zip")

    @app.callback(Output("spectrum", "figure"),
                  Input("roi-store", "data"), Input("points-store", "data"),
                  Input("ch-store", "data"), Input("log", "value"),
                  Input("cal-store", "data"), Input("xmode-store", "data"),
                  Input("gen", "data"), Input("lasso-active", "data"),
                  Input("lasso-visible", "data"),
                  Input("lasso-sig", "data"),
                  Input("rescale-y", "value"))
    def _spec_figure(roi, pts, channels, log, calibration, xmode, _gen,
                     lasso_active, lasso_visible, _lasso_sig, rescale_y):
        c, rev = state["cube"], state["revision"]
        if c is None:
            return _empty_figure("No cube loaded")
        H, W, _ = c.shape
        if pts:  # drop points stale from a previous cube; all stale -> ROI
            keep = [p for p in pts if 0 <= p[0] < H and 0 <= p[1] < W]
            pts = keep or None
        # F3: an empty ROI stays empty (zero spectrum); no full-frame fallback.
        m, q = (calibration or {}).get("m"), (calibration or {}).get("q")
        grid = _active_grid(calibration)
        with state_lock:
            # the active lasso owns the spectrum while visible; hidden, the
            # panel goes back to the previous selection (points / ROI)
            lasso_cells = (state["lasso_cells"]
                           if (lasso_active and lasso_visible) else None)
        if lasso_cells:
            # the active lasso owns the spectrum (beats points and ROI)
            return spectrum_figure(c, roi=roi, m=m, q=q,
                                   channel_range=channels, log=bool(log),
                                   show_energy=_x_on(xmode, m, grid), grid=grid,
                                   lasso=True, rescale_y=bool(rescale_y),
                                   spectrum=_cached_spectrum(c, rev, roi, None, lasso_cells))
        return spectrum_figure(c, roi=roi, points=pts,
                               m=m, q=q,
                               channel_range=channels, log=bool(log),
                               show_energy=_x_on(xmode, m, grid), grid=grid,
                               rescale_y=bool(rescale_y),
                               spectrum=_cached_spectrum(c, rev, roi, pts))

    @app.callback(Output("roi-store", "data"),
                  Input("map", "relayoutData"), Input("map", "selectedData"),
                  Input("map-reset-store", "data"), Input("apply-roi", "n_clicks"),
                  State("roi-store", "data"),
                  State("lasso-mode", "data"),
                  State("roi-y0", "value"), State("roi-y1", "value"),
                  State("roi-x0", "value"), State("roi-x1", "value"),
                  prevent_initial_call=True)
    def _set_roi(rl, selected, _map_reset, n, cur, lasso_mode, y0, y1, x0, x1):
        c = state["cube"]
        if c is None:
            return cur
        H, W, _ = c.shape
        if "map-reset-store.data" in ctx.triggered_prop_ids:
            return [0, H, 0, W]
        if "apply-roi.n_clicks" in ctx.triggered_prop_ids:
            return _clamp_roi(H, W, y0, y1, x0, x1)
        if ctx.triggered_id == "map":
            if "map.relayoutData" in ctx.triggered_prop_ids:
                r = _roi_from_relayout(rl, H, W)
                if r is not None:
                    return r
            if "map.selectedData" in ctx.triggered_prop_ids:
                if lasso_mode:
                    # the lasso payload carries a bounding "range" too; while
                    # the lasso tool is active it belongs to the lasso
                    # capture, not the ROI. no_update (not cur!) so Dash does
                    # not mark roi-store changed and re-render the map
                    # figure — that re-render wipes the drawn lasso polygon
                    return no_update
                r = _roi_from_selection(selected, H, W)
                if r is not None:
                    return r
        return cur

    @app.callback(Output("ch-store", "data"),
                  Input("spectrum", "relayoutData"), Input("apply-ch", "n_clicks"),
                  State("ch-store", "data"),
                  State("ch-s", "value"), State("ch-e", "value"),
                  State("cal-store", "data"), State("xmode-store", "data"),
                  prevent_initial_call=True)
    def _set_ch(rl, n, cur, s, e, calibration, xmode):
        c = state["cube"]
        if c is None:
            return cur
        C = c.shape[2]
        if "apply-ch.n_clicks" in ctx.triggered_prop_ids:
            # F3: an explicit 0 is preserved; only None falls to the edge.
            s = 0 if s is None else max(0, min(int(s), C))
            e = C if e is None else max(0, min(int(e), C))
            return [min(s, e), max(s, e)]
        if ctx.triggered_id == "spectrum":
            cal = calibration or {}
            m, q = cal.get("m"), cal.get("q", 0)
            grid = state["energy"] if m is None else None
            if _x_on(xmode, m, grid) and m is not None:
                r = _ch_from_relayout(rl, C, m, q)
            elif _x_on(xmode, m, grid) and grid is not None:
                r = _ch_from_relayout(rl, C, energy=grid)
            else:
                r = _ch_from_relayout(rl, C)
            if r is not None:
                return r
        return cur

    # --- Energy interval (keV) -> map channels ------------------------------
    @app.callback([Output("ch-store", "data", allow_duplicate=True),
                   Output("ch-s", "value", allow_duplicate=True),
                   Output("ch-e", "value", allow_duplicate=True),
                   Output("energy-msg", "children")],
                  Input("apply-energy", "n_clicks"),
                  State("e-s", "value"), State("e-e", "value"),
                  State("cal-store", "data"),
                  prevent_initial_call=True)
    def _apply_energy_interval(_n, e_lo, e_hi, calibration):
        c = state["cube"]
        if c is None:
            return no_update, no_update, no_update, "Load a cube first"
        if e_lo is None or e_hi is None:
            return no_update, no_update, no_update, "Enter both energy bounds (keV)"
        # manual m/q wins over the file axis; a non-uniform file axis is
        # inverted by lookup (no m/q needed)
        grid = _active_grid(calibration)
        use_grid = grid is not None
        try:
            if use_grid:
                s, e = _energy_interval_channels(e_lo, e_hi, None, c.shape[2], energy=grid)
            elif calibration:
                s, e = _energy_interval_channels(e_lo, e_hi, calibration, c.shape[2])
            else:
                return no_update, no_update, no_update, "Apply calibration first"
        except (KeyError, TypeError, ValueError) as err:
            return no_update, no_update, no_update, str(err)
        return ([s, e], s, e,
                f"Integrating {min(float(e_lo), float(e_hi)):g}–{max(float(e_lo), float(e_hi)):g} "
                f"keV → channels {s}–{e}")

    @app.callback(Output("apply-energy", "disabled"),
                  Input("cal-store", "data"), Input("gen", "data"))
    def _energy_interval_enabled(calibration, _gen):
        # enabled with a manual calibration OR an imported file energy axis
        with state_lock:
            has_axis = state["energy"] is not None
        return not (calibration or has_axis)

    # --- Lasso selection ------------------------------------------------------
    @app.callback([Output("lasso-mode", "data"), Output("lasso-msg", "children")],
                  Input("lasso-toggle", "n_clicks"), State("lasso-mode", "data"),
                  prevent_initial_call=True)
    def _lasso_mode(_n, mode):
        if state["cube"] is None:
            return no_update, "Load a cube first"
        on = not mode
        return (on,
                ("Lasso mode on — draw a region on the map, then Integrate lasso"
                 if on else "Box selection restored"))

    @app.callback(Output("lasso-cells-store", "data"),
                  Input("map", "selectedData"), State("lasso-mode", "data"),
                  prevent_initial_call=True)
    def _capture_lasso_cells(selected, mode):
        # dash 4.5 has no plotly_dragdata: the lasso's own selected cells
        # (data coordinates [col, row]) ARE the drawn region. Plotly emits
        # selectedData as a {"points": [...], "range": ...} dict (plotly
        # fires plotly_deselect on a later click, which we ignore so the
        # drawn lasso persists); a flat point list is accepted too.
        if not mode or not selected:
            return no_update
        points = selected.get("points") if isinstance(selected, dict) else selected
        if points is None or not isinstance(points, list):
            return no_update
        # An explicitly empty selection (points == []) — or one whose cells
        # all fall outside the canvas — is a real signal: clear the
        # candidate region. no_update stays reserved for the absence of a
        # selection event (audit must-fix #7 / round-2 #3).
        if not points:
            return []
        c = state["cube"]
        if c is None:
            return no_update
        H, W, _ = c.shape
        cells = []
        for point in points:
            if not isinstance(point, dict) or "x" not in point or "y" not in point:
                continue
            x, y = int(round(float(point["x"]))), int(round(float(point["y"])))
            if 0 <= x < W and 0 <= y < H:
                cells.append([x, y])
        return cells

    @app.callback([Output("lasso-active", "data"), Output("lasso-visible", "data"),
                   Output("lasso-sig", "data"),
                   Output("lasso-msg", "children", allow_duplicate=True)],
                  Input("lasso-apply", "n_clicks"), State("lasso-cells-store", "data"),
                  State("lasso-sig", "data"), prevent_initial_call=True)
    def _lasso_integrate(_n, cells, sig):
        c = state["cube"]
        if c is None:
            return no_update, no_update, no_update, "Load a cube first"
        if not cells:
            return no_update, no_update, no_update, "Draw a lasso region on the map first"
        H, W, _ = c.shape
        cells = [[x, y] for x, y in cells if 0 <= x < W and 0 <= y < H]
        if not cells:
            return no_update, no_update, no_update, "Lasso region out of map bounds"
        with state_lock:
            state["lasso_cells"] = cells
        return True, True, int(sig or 0) + 1, f"Lasso integrated — {len(cells)} pixels"

    @app.callback([Output("lasso-visible", "data", allow_duplicate=True),
                   Output("lasso-msg", "children", allow_duplicate=True)],
                  Input("lasso-toggle-visible", "n_clicks"),
                  State("lasso-visible", "data"), prevent_initial_call=True)
    def _lasso_toggle_visible(_n, visible):
        on = not visible
        return (on,
                "Lasso outline shown" if on
                else "Lasso outline hidden — the lasso selection stays active")

    @app.callback([Output("lasso-active", "data", allow_duplicate=True),
                   Output("lasso-visible", "data", allow_duplicate=True),
                   Output("lasso-mode", "data", allow_duplicate=True),
                   Output("lasso-cells-store", "data", allow_duplicate=True),
                   Output("lasso-msg", "children", allow_duplicate=True)],
                  Input("lasso-reset", "n_clicks"), prevent_initial_call=True)
    def _lasso_reset(_n):
        with state_lock:
            state["lasso_cells"] = None
        return False, False, False, None, "Lasso selection reset"

    @app.callback([Output("lasso-toggle", "disabled"),
                   Output("lasso-apply", "disabled"),
                   Output("lasso-toggle-visible", "disabled"),
                   Output("lasso-reset", "disabled")],
                  Input("gen", "data"), Input("lasso-cells-store", "data"),
                  Input("lasso-active", "data"), Input("lasso-mode", "data"))
    def _lasso_buttons(_gen, cells, lasso_active, lasso_mode):
        has_cube = state["cube"] is not None
        return (not has_cube,
                not (has_cube and cells),
                not lasso_active,
                not (lasso_active or lasso_mode or cells))

    def _elemental_rows_view(rows):
        return [dbc.Row(className="g-2 align-items-end mb-2", children=[
            dbc.Col(html.Span(
                f"{_XRF_LINES[row['line_id']]['element']} "
                f"({ _XRF_LINES[row['line_id']]['value']:g} keV)"), width=5),
            dbc.Col([dbc.Label("Width (keV)"), dbc.Input(
                id={"type": "elemental-width", "index": row["line_id"]},
                type="text", value=row["width"])], width=4),
            dbc.Col(dbc.Button("Remove", id={"type": "elemental-remove", "index": row["line_id"]},
                               n_clicks=0, outline=True, color="danger"), width=2),
        ]) for row in rows]

    @app.callback([Output("elemental-rows-store", "data"),
                   Output("elemental-rows", "children"),
                   Output("elemental-add-line", "value"),
                   Output("elemental-msg", "children")],
                  Input("elemental-add", "n_clicks"),
                  Input({"type": "elemental-remove", "index": ALL}, "n_clicks"),
                  State("elemental-add-line", "value"),
                  State("elemental-rows-store", "data"),
                  State({"type": "elemental-width", "index": ALL}, "value"),
                  prevent_initial_call=True)
    def _edit_elemental_rows(_add, _remove_clicks, line_id, rows, widths):
        rows = list(rows or [])
        current_widths = {r["line_id"]: v for r, v in zip(rows, widths or [])}
        rows = [{**r, "width": current_widths.get(r["line_id"], r["width"])} for r in rows]
        trigger = ctx.triggered_id
        message = ""
        if trigger == "elemental-add":
            if line_id is None:
                return rows, _elemental_rows_view(rows), no_update, "Select an XRF line first"
            if line_id in {r["line_id"] for r in rows}:
                message = "That line is already in the list"
            rows = _add_elemental_line(rows, line_id)
            return rows, _elemental_rows_view(rows), None, message
        if isinstance(trigger, dict) and trigger.get("type") == "elemental-remove":
            rows = [r for r in rows if r["line_id"] != trigger["index"]]
        return rows, _elemental_rows_view(rows), no_update, ""

    @app.callback([Output("elemental-add", "disabled"),
                   Output("elemental-compute", "disabled"),
                   Output("elemental-prev", "disabled"),
                   Output("elemental-next", "disabled"),
                   Output("elemental-download", "disabled")],
                  Input("cal-store", "data"), Input("elemental-add-line", "value"),
                  Input("elemental-rows-store", "data"), Input("elemental-meta", "data"))
    def _elemental_buttons(calibration, line_id, rows, meta):
        ready = bool(calibration)
        count = len(meta or [])
        return (not (ready and line_id is not None), not (ready and rows),
                count < 2, count < 2, count == 0)

    @app.callback([Output("elemental-meta", "data", allow_duplicate=True),
                   Output("elemental-index", "data", allow_duplicate=True),
                   Output("elemental-msg", "children", allow_duplicate=True)],
                  Input("cal-store", "data"), prevent_initial_call=True)
    def _invalidate_elemental_maps(_calibration):
        # A calibration change invalidates the current result (computed
        # with the old m/q); bumping the revision also rejects any
        # in-flight compute (F11).
        with state_lock:
            state["revision"] += 1
            state["result"] = None
        return [], 0, ""

    @app.callback([Output("elemental-meta", "data", allow_duplicate=True),
                   Output("elemental-msg", "children", allow_duplicate=True),
                   Output("elemental-index", "data", allow_duplicate=True)],
                  Input("elemental-compute", "n_clicks"),
                  State("elemental-rows-store", "data"),
                  State({"type": "elemental-width", "index": ALL}, "value"),
                  State("cal-store", "data"),
                  prevent_initial_call=True)
    def _compute_elemental_maps(_n, rows, widths, calibration):
        c = state["cube"]
        if c is None:
            return no_update, "Load a cube first", no_update
        if not calibration:
            return no_update, "Apply calibration first", no_update
        if len(rows or []) != len(widths or []):
            return no_update, "Each selected line needs a width", no_update
        # Dataset identity at Compute start; the result is committed only
        # if it is still current (F11).
        with state_lock:
            c, revision, source_file = state["cube"], state["revision"], state["name"]
        maps, metadata = [], []
        # Audit item 15: reuse the last reduction for (revision, selection).
        full_spectrum = _cached_spectrum(c, revision, None, None)
        try:
            for row, width in zip(rows or [], widths or []):
                line = _XRF_LINES[row["line_id"]]
                start, end = _line_channel_range(line["value"], width,
                                                 calibration, c.shape[2])
                image = _cached_map_image(c, revision, start, end)
                finite = image[np.isfinite(image)]
                if not finite.size:
                    raise ValueError(f"{line['element']}: map contains no finite values")
                maps.append(image)
                integration_width = float(str(width).strip().replace(",", "."))
                actual_low = calibration["m"] * start + calibration["q"]
                actual_high = calibration["m"] * (end - 1) + calibration["q"]
                zone = [line["value"] - integration_width / 2,
                        line["value"] + integration_width / 2]
                zone_spectrum = full_spectrum[start:end]
                zone_energies = calibrate(c.shape[2], calibration["m"], calibration["q"])[start:end]
                weights = np.where(np.isfinite(zone_spectrum), zone_spectrum, 0.0)
                count_sum = float(weights.sum())
                metadata.append({"label": line["element"], "line_name": line["element"],
                                 "source_file": source_file,
                                 "energy": line["value"], "line_centre_keV": line["value"],
                                 "integration_width_keV": integration_width,
                                 "integration_zone_keV": zone,
                                 "channel_start": start, "channel_end_exclusive": end,
                                 "channel_centres_keV": [float(actual_low), float(actual_high)],
                                 "spectrum_centroid_keV": (
                                     float(np.dot(weights, zone_energies) / count_sum)
                                     if count_sum > 0 else None),
                                 "minimum": float(finite.min()), "maximum": float(finite.max())})
        except (KeyError, IndexError, TypeError, ValueError) as error:
            return no_update, str(error), no_update
        record = ResultRecord(revision=revision, source_file=source_file,
                              cube_shape=tuple(c.shape), calibration=dict(calibration),
                              metadata=metadata, maps=maps, spectrum=full_spectrum)
        if not try_commit(state, state_lock, record):
            # The dataset changed while we computed: never publish a stale
            # result (F11).
            return no_update, "Dataset changed during compute — run Compute again", no_update
        return metadata, f"Computed {len(maps)} full-field elemental maps", 0

    @app.callback(Output("elemental-index", "data", allow_duplicate=True),
                  Input("elemental-prev", "n_clicks"), Input("elemental-next", "n_clicks"),
                  State("elemental-index", "data"), State("elemental-meta", "data"),
                  prevent_initial_call=True)
    def _elemental_navigate(_prev, _next, index, meta):
        count = len(meta or [])
        if not count:
            return 0
        step = -1 if ctx.triggered_id == "elemental-prev" else 1
        return (int(index or 0) + step) % count

    @app.callback(Output("elemental-position", "children"),
                  Input("elemental-meta", "data"), Input("elemental-index", "data"))
    def _elemental_position(meta, index):
        return f"{min(int(index or 0), len(meta) - 1) + 1} / {len(meta)}" if meta else ""

    @app.callback(Output("elemental-map", "figure"),
                  Input("elemental-meta", "data"), Input("elemental-index", "data"),
                  Input("elemental-shared-scale", "value"),
                  Input("colorscale", "value"), Input("log", "value"))
    def _elemental_figure(meta, index, shared, colorscale, log):
        record = state.get("result")
        if not meta or record is None:
            return _empty_figure("Apply calibration, add lines, then Compute")
        # Stale-view guard (audit must-fix #6): the meta store must describe
        # exactly this committed record, or the gallery would pair a new
        # result with an older per-line metadata (or an index past len).
        if meta != record.metadata:
            return _empty_figure("Elemental result changed — run Compute again")
        index = min(int(index or 0), len(meta) - 1)
        current = meta[index]
        if "shared" in (shared or []):
            low = min(item["minimum"] for item in meta)
            high = max(item["maximum"] for item in meta)
        else:
            low, high = current["minimum"], current["maximum"]
        title = (f"{current['label']} ({current['energy']:g} keV), width "
                 f"{current['integration_width_keV']:g} keV — range {current['minimum']:g}–"
                 f"{current['maximum']:g} counts; scale {low:g}–{high:g} counts"
                 f"{' (log1p)' if log and 'log' in log else ''}")
        return _elemental_map_figure(record.maps[index], title, low, high,
                                     colorscale, bool(log and "log" in log))

    @app.callback(Output("elemental-spectrum", "figure"),
                  Input("elemental-meta", "data"), Input("elemental-index", "data"),
                  Input("log", "value"))
    def _elemental_spectrum(meta, index, log):
        record = state.get("result")
        if not meta or record is None:
            return _empty_figure("Spectrum appears after Compute")
        if meta != record.metadata:
            return _empty_figure("Elemental result changed — run Compute again")
        index = min(int(index or 0), len(meta) - 1)
        return _elemental_spectrum_figure(record.spectrum, record.calibration,
                                          meta[index], bool(log and "log" in log))

    @app.callback([Output("elemental-download-data", "data"),
                   Output("elemental-msg", "children", allow_duplicate=True)],
                  Input("elemental-download", "n_clicks"),
                  State("elemental-meta", "data"),
                  State("elemental-shared-scale", "value"),
                  State("colorscale", "value"), State("log", "value"),
                  prevent_initial_call=True)
    def _download_elemental_maps(_n, meta, shared, colorscale, log):
        record = state.get("result")
        if not meta or record is None:
            return no_update, "Compute maps first"
        if meta != record.metadata:
            return no_update, "Elemental result changed — run Compute again"
        maps = record.maps
        calibration = record.calibration
        shared_range = (min(item["minimum"] for item in meta),
                        max(item["maximum"] for item in meta))
        archive = BytesIO()
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
            manifest = []
            for item_index, (item, image) in enumerate(zip(meta, maps)):
                low, high = (shared_range if "shared" in (shared or []) else
                             (item["minimum"], item["maximum"]))
                safe_label = re.sub(r"[^A-Za-z0-9_-]+", "_", item["label"]).strip("_")
                filename = (f"{safe_label}_{item['energy']:g}keV_"
                            f"{item['integration_width_keV']:g}keV_{item_index + 1}.png")
                spectrum_filename = filename.removesuffix(".png") + "_spectra.svg"
                bundle.writestr(filename, _map_png_bytes(
                    image, colorscale or "Greys_r", low, high,
                    bool(log and "log" in log)))
                bundle.writestr(spectrum_filename, _spectrum_svg_bytes(
                    record.spectrum, calibration, item,
                    bool(log and "log" in log)))
                manifest.append({
                    "file": filename, "spectrum_file": spectrum_filename,
                    "source_file": item["source_file"],
                    "min_count": low, "max_count": high,
                    "map_min_count": item["minimum"], "map_max_count": item["maximum"],
                    "line_name": item["line_name"],
                    "line_centre_keV": item["line_centre_keV"],
                    "integration_width_keV": item["integration_width_keV"],
                    "integration_zone_keV": item["integration_zone_keV"],
                    "channel_range_adc": [item["channel_start"], item["channel_end_exclusive"]],
                    "channel_centres_keV": item["channel_centres_keV"],
                    "spectrum_centroid_keV": item["spectrum_centroid_keV"],
                    "calibration_keV_per_channel": calibration["m"],
                    "calibration_intercept_keV": calibration["q"],
                    "cube_shape": list(record.cube_shape),
                    "spatial_scope": "full field",
                    "scale_mode": "shared" if "shared" in (shared or []) else "per-line autoscale",
                    "colorscale": colorscale or "Greys_r", "log1p": bool(log and "log" in log),
                })
            bundle.writestr("metadata.json", json.dumps(manifest, indent=2).encode("utf-8"))
        return dcc.send_bytes(archive.getvalue(), "elemental_maps.zip"), \
            f"Downloaded {len(meta)} maps and spectra"

    @app.callback([Output("ch-store", "data", allow_duplicate=True),
                   Output("line-msg", "children")],
                  Input("apply-line", "n_clicks"),
                  State("line-select", "value"), State("line-width", "value"),
                  State("cal-store", "data"),
                  prevent_initial_call=True)
    def _apply_line(_n, line_energy, width, calibration):
        if line_energy is None:
            return no_update, "Select an XRF line"
        if not calibration:
            return no_update, "Apply calibration first"
        if state["cube"] is None:
            return no_update, "Load a cube first"
        try:
            channels = state["cube"].shape[2]
            grid = _active_grid(calibration)  # manual Apply wins over the file axis
            start, end = _line_channel_range(line_energy, width, calibration, channels,
                                             energy=grid)
            width = float(width)
            return [start, end], f"Integrating {line_energy:g} ± {width / 2:g} keV"
        except (KeyError, TypeError, ValueError, ZeroDivisionError) as e:
            return no_update, str(e)

    @app.callback([Output("points-store", "data"), Output("msg", "children"),
                   Output("roi-store", "data", allow_duplicate=True),
                   Output("ch-store", "data", allow_duplicate=True),
                   Output("lasso-cells-store", "data", allow_duplicate=True),
                   Output("lasso-active", "data", allow_duplicate=True),
                   Output("lasso-visible", "data", allow_duplicate=True)],
                  Input("apply-points", "n_clicks"), Input("clear", "n_clicks"),
                  State("pt-rows", "value"), State("pt-cols", "value"),
                  prevent_initial_call=True)
    def _set_points(n_pt, n_cl, rows_s, cols_s):
        c = state["cube"]
        if ctx.triggered_id == "clear":
            H, W, C = c.shape if c is not None else (0, 0, 0)
            # Clear selection also resets the lasso candidate region: a new
            # selection starts from a clean slate (audit must-fix #7).
            with state_lock:
                state["lasso_cells"] = None
            return [], "", [0, H, 0, W], [0, C], None, False, False
        if c is None:
            return no_update, "Load a cube first (upload or link)", no_update, no_update, \
                no_update, no_update, no_update
        H, W, _ = c.shape
        try:
            pts = [[r, c_] for r, c_ in _parse_points(rows_s, cols_s)]
            bad = [p for p in pts if not (0 <= p[0] < H and 0 <= p[1] < W)]
            if bad:
                raise ValueError(f"point {bad[0]} out of bounds ({H}x{W})")
            return pts, "", no_update, no_update, no_update, no_update, no_update
        except ValueError as e:
            return no_update, str(e), no_update, no_update, no_update, no_update, no_update

    def _calibration_point_rows(points):
        return [dbc.Row(className="g-1 align-items-center mb-1", children=[
            dbc.Col(html.Span(f"x: {point['channel']}  |  y: {point['energy']:.17g} keV"), width=9),
            dbc.Col(dbc.Button("Remove", id={"type": "cal-point-remove", "index": i},
                               n_clicks=0, size="sm", outline=True, color="danger"), width=3),
        ]) for i, point in enumerate(points)]

    @app.callback([Output("cal-points-store", "data"), Output("cal-point-rows", "children"),
                   Output("cal-point-x", "value"), Output("cal-point-y", "value"),
                   Output("cal-point-msg", "children")],
                  Input("cal-point-add", "n_clicks"),
                  Input({"type": "cal-point-remove", "index": ALL}, "n_clicks"),
                  State("cal-points-store", "data"), State("cal-point-x", "value"),
                  State("cal-point-y", "value"), prevent_initial_call=True)
    def _edit_calibration_points(_add, _remove, points, channel, energy):
        points = list(points or [])
        trigger = ctx.triggered_id
        if trigger == "cal-point-add":
            try:
                point = _parse_calibration_point(channel, energy)
            except (TypeError, ValueError):
                return points, _calibration_point_rows(points), no_update, no_update, \
                    "Enter an integer channel and a finite energy"
            points.append(point)
            return points, _calibration_point_rows(points), None, "", ""
        if isinstance(trigger, dict) and trigger.get("type") == "cal-point-remove":
            points.pop(trigger["index"])
        return points, _calibration_point_rows(points), no_update, no_update, ""

    @app.callback(Output("cal-point-fit", "disabled"), Input("cal-points-store", "data"))
    def _calibration_fit_enabled(points):
        return len(points or []) < 2

    @app.callback([Output("cal-store", "data", allow_duplicate=True),
                   Output("cal-msg", "children", allow_duplicate=True),
                   Output("cal-point-msg", "children", allow_duplicate=True),
                   Output("apply-line", "disabled", allow_duplicate=True),
                   Output("m", "value"), Output("q", "value")],
                  Input("cal-point-fit", "n_clicks"), State("cal-points-store", "data"),
                  prevent_initial_call=True)
    def _fit_calibration(_n, points):
        try:
            m, q = _calibration_from_points(points or [])
        except (TypeError, ValueError, np.linalg.LinAlgError) as error:
            return no_update, no_update, str(error), no_update, no_update, no_update
        with state_lock:
            state["cal_source"] = "manual"
        message = f"Applied fit from {len(points)} points: m = {m:.17g}, q = {q:.17g} keV"
        return {"m": m, "q": q}, message, message, False, format(m, ".17g"), format(q, ".17g")

    @app.callback([Output("cal-store", "data"), Output("cal-msg", "children"),
                   Output("apply-line", "disabled")],
                  Input("cal-input-store", "data"),
                  prevent_initial_call=True)
    def _calibration_msg(values):
        m, q = (values or {}).get("m"), (values or {}).get("q")
        if m is None or not str(m).strip():
            return no_update, "Enter m (keV/channel) to apply calibration", no_update
        try:
            m = float(str(m).strip().replace(",", "."))
            q = float(str(q).strip().replace(",", ".")) if q and str(q).strip() else 0.0
            if not math.isfinite(m) or m <= 0 or not math.isfinite(q):
                raise ValueError
        except (TypeError, ValueError):
            return no_update, "Enter finite m > 0 and q values", no_update
        with state_lock:
            state["cal_source"] = "manual"
        return {"m": m, "q": q}, f"Applied: E = {m} × channel + {q} keV", False

    @app.callback(Output("show-energy", "value"),
                  Input("cal-store", "data"), Input("gen", "data"))
    def _xmode_toggle(calibration, _gen):
        """ADC/Energy swap (calibration check): checked while a calibration is
        active — manual or the file energy axis shown in the fields. dcc.Checklist
        has no `disabled` prop in dash 4.5, so the check state itself carries the
        'usable' state; _x_on stays a no-op without calibration."""
        if (calibration or {}).get("m") is not None or state["energy"] is not None:
            return ["energy"]
        return []

    @app.callback(Output("xmode-store", "data"), Input("show-energy", "value"))
    def _xmode_store(value):
        return bool(value)

    @app.callback(Output("line-selected", "children"), Input("line-select", "value"))
    def _show_selected_line(value):
        if value is None:
            return "No line selected"
        line = next((line for line in _XRF_LINES if line["value"] == value), None)
        return f"Selected: {line['element']} — {line['value']:g} keV" if line else ""

    @app.callback([Output("scale-store", "data"), Output("zmin", "value"),
                   Output("zmax", "value")],
                  Input("apply-scale", "n_clicks"), Input("reset-scale", "n_clicks"),
                  State("zmin", "value"), State("zmax", "value"),
                  prevent_initial_call=True)
    def _set_scale(_apply, _reset, zmin, zmax):
        if ctx.triggered_id == "reset-scale":
            return {"zmin": None, "zmax": None}, None, None
        return {"zmin": zmin, "zmax": zmax}, zmin, zmax

    # --- M6: file loading (upload / link / change) ---------------------------
    def _commit_load(arr, name, gen, cube=None):
        """One commit block for load and clear (audit 1, 19). The new dataset
        owns all selections, so no stale ROI, channels, points, scale or
        calibration state survives a load (audit 2). A file energy axis is
        shown in the m/q fields like a manual calibration (F4)."""
        h, w, c = arr.shape if arr is not None else (0, 0, 0)
        if arr is None:
            msg, cname = "Cube cleared — upload a file or paste a link.", "— no cube loaded"
        else:
            msg, cname = (f"Loaded {name} — {h} x {w} x {c}",
                          f"— {name} ({h} x {w} x {c})")
        file_m = file_q = None
        file_calibration = None
        if cube is not None and getattr(cube, "energy", None) is not None:
            file_m, file_q = _fit_energy_grid(cube.energy)
            channel = np.arange(len(cube.energy), dtype=np.float64)
            if np.allclose(cube.energy, file_m * channel + file_q, rtol=1e-10, atol=1e-10):
                file_calibration = {"m": file_m, "q": file_q}
        cal_msg = (f"Imported file energy axis active: m = {file_m:.17g}, q = {file_q:.17g} keV"
                   if file_calibration else
                   "Imported non-uniform energy axis active" if cube is not None and cube.energy is not None else "")
        return (msg, cname, (gen or 0) + 1,
                None, None,
                file_calibration, [], 0,
                [0, h, 0, w], [0, c], [],
                {"zmin": None, "zmax": None},
                0, h, 0, w, 0, c,
                [], [], None, None, "", cal_msg,
                format(file_m, ".17g") if file_m is not None else None,
                format(file_q, ".17g") if file_q is not None else None,
                None, False, False, False, "")

    @app.callback([Output("load-msg", "children"), Output("cube-name", "children"),
                   Output("gen", "data"),
                   Output("zmin", "value", allow_duplicate=True),
                   Output("zmax", "value", allow_duplicate=True),
                   Output("cal-store", "data", allow_duplicate=True),
                   Output("elemental-meta", "data", allow_duplicate=True),
                   Output("elemental-index", "data", allow_duplicate=True),
                   Output("roi-store", "data", allow_duplicate=True),
                   Output("ch-store", "data", allow_duplicate=True),
                   Output("points-store", "data", allow_duplicate=True),
                   Output("scale-store", "data", allow_duplicate=True),
                   Output("roi-y0", "value"), Output("roi-y1", "value"),
                   Output("roi-x0", "value"), Output("roi-x1", "value"),
                   Output("ch-s", "value"), Output("ch-e", "value"),
                   Output("cal-points-store", "data", allow_duplicate=True),
                   Output("cal-point-rows", "children", allow_duplicate=True),
                   Output("cal-point-x", "value", allow_duplicate=True),
                   Output("cal-point-y", "value", allow_duplicate=True),
                   Output("cal-point-msg", "children", allow_duplicate=True),
                   Output("cal-msg", "children", allow_duplicate=True),
                   Output("m", "value", allow_duplicate=True),
                   Output("q", "value", allow_duplicate=True),
                   Output("lasso-cells-store", "data", allow_duplicate=True),
                   Output("lasso-active", "data", allow_duplicate=True),
                   Output("lasso-visible", "data", allow_duplicate=True),
                   Output("lasso-mode", "data", allow_duplicate=True),
                   Output("lasso-msg", "children", allow_duplicate=True)],
                  Input("upload", "contents"), State("upload", "filename"),
                  Input("load-url", "n_clicks"), State("url", "value"),
                  Input("change-file", "n_clicks"),
                  State("gen", "data"),
                  prevent_initial_call=True)
    def _on_load(contents, filename, n_url, url, n_change, gen):
        """Single entry point for file loading (M6).

        Dispatch on ctx.triggered_id, not on the n_clicks counters: they are
        cumulative, so the first Change file discarded every later upload and
        a stale URL click re-downloaded over a new upload (audit 1). On
        success the dataset is committed in one block (audit 2, 19); on error
        the current dataset is untouched. The gen bump forces the figure
        callbacks to recompute.
        """
        if ctx.triggered_id == "change-file":
            with state_lock:
                state["cube"], state["name"] = None, ""
                state["energy"], state["mask"], state["metadata"] = None, None, None
                state["revision"] += 1
                state["result"] = None
                state["pca"], state["gk"] = None, None
                state["clustering_sig"] = None
                state["lasso_cells"] = None
                state["cal_source"] = None
            return _commit_load(None, "", gen)
        if ctx.triggered_id == "load-url":
            if not (url and url.strip()):
                return ("Enter a URL first",) + (no_update,) * 30
            try:
                cube = download_cube(url.strip())
            except Exception as e:
                return (f"Download failed: {e}",) + (no_update,) * 30
            arr, name = cube.array, cube.path.name
        elif contents:
            try:
                _, b64 = contents.split(",", 1)
                cube = load_cube_bytes(base64.b64decode(b64), filename or "")
            except Exception as e:
                return (f"Upload failed: {e}",) + (no_update,) * 30
            arr, name = cube.array, Path(filename or "cube").name
        else:
            return (no_update,) * 31
        with state_lock:
            state["cube"], state["name"] = arr, name
            state["energy"] = cube.energy
            state["mask"], state["metadata"] = cube.mask, cube.metadata
            state["revision"] += 1
            state["result"] = None
            state["pca"], state["gk"] = None, None
            state["clustering_sig"] = None
            state["lasso_cells"] = None
            state["cal_source"] = "file" if cube.energy is not None else None
        return _commit_load(arr, name, gen, cube)

    # --- Spectral analysis: PCA + fuzzy GK (xrf-fgk extra) -------------------
    # Synchronous callbacks on the single app-instance state; results are
    # committed only if the dataset/selection is still current (F11 pattern).
    if clustering_available():
        @app.callback([Output("analysis-input-summary", "children"),
                       Output("analysis-n-pca", "max"),
                       Output("analysis-run-pca", "disabled"),
                       Output("analysis-run-gk", "disabled", allow_duplicate=True),
                       Output("analysis-pca-status", "children", allow_duplicate=True),
                       Output("analysis-gk-status", "children", allow_duplicate=True),
                       Output("analysis-variance", "figure", allow_duplicate=True),
                       Output("analysis-pc-map", "figure", allow_duplicate=True),
                       Output("analysis-pc-index", "data", allow_duplicate=True),
                       Output("analysis-labels", "figure", allow_duplicate=True),
                       Output("analysis-membership-gallery", "children", allow_duplicate=True)],
                      Input("gen", "data"), Input("roi-store", "data"), Input("ch-store", "data"),
                      Input("analysis-spatial-scope", "value"),
                      Input("analysis-spectral-scope", "value"),
                      Input("analysis-n-pca", "value"),
                      Input("analysis-standardize", "value"),
                      Input("analysis-k", "value"), Input("analysis-m", "value"),
                      Input("analysis-max-iter", "value"), Input("analysis-seed", "value"),
                      prevent_initial_call="initial_duplicate")
        def _analysis_controls(gen, roi, ch, scope_spatial, scope_spectral,
                               n_pca, std, k, m, it, seed):
            """Single invalidation point: a changed selection clears both
            results; parameter-only changes mark GK stale (spec table)."""
            with state_lock:
                c, acq = state["cube"], state["mask"]
                state["controls_rev"] = int(state["controls_rev"]) + 1
            try:
                mask, channels = _analysis_selection(c, acq, roi, ch,
                                                     scope_spatial, scope_spectral)
            except ValueError as err:
                with state_lock:
                    state["pca"], state["gk"], state["clustering_sig"] = None, None, None
                return (str(err), 512, True, True, "", "",
                        _empty_figure("Run PCA to view explained variance"),
                        _empty_figure("Run PCA to view the score maps"), 0,
                        _empty_figure("Run clustering to view the dominant-cluster map"), [])
            n_sel, d = int(mask.sum()), len(channels)
            # Resolved selection (not raw controls): a zoom with scope "full"
            # must not invalidate, while the same zoom with scope "roi" does.
            sig = _analysis_sig(gen, roi, ch, scope_spatial, scope_spectral, std)
            with state_lock:
                if state["clustering_sig"] != sig:
                    state["pca"], state["gk"], state["clustering_sig"] = None, None, sig
                    cleared = True
                else:
                    cleared = False
                pca, gk = state["pca"], state["gk"]
            n_pca_i = int(n_pca or 0)
            rank_bound = max(0, min(n_sel - 1, d))
            gk_stale = gk is not None and gk.params != (
                n_pca_i, int(k or 0), float(m or 2.3), int(it or 200), int(seed or 0))
            if pca is None:
                if n_sel < 2:
                    pca_status = "Need at least 2 selected pixels"
                else:
                    pca_status = ""
                variance_fig = _empty_figure("Run PCA to view explained variance")
                pc_fig, pc_index = _empty_figure("Run PCA to view the score maps"), 0
            elif n_pca_i > pca.n_computed:
                pca_status = (f"N_pca {n_pca_i} exceeds preview M = {pca.n_computed} — "
                              f"run PCA again to compute more components")
                variance_fig = _empty_figure(pca_status)
                pc_fig, pc_index = _empty_figure("Run PCA first"), 0
            else:
                pca_status = (f"PCA: {pca.n_computed} computed, {n_pca_i} retained "
                              f"({pca.backend}, standardize={pca.standardize})"
                              + (f", {pca.n_excluded} all-zero excluded"
                                 if pca.n_excluded else ""))
                variance_fig = _variance_figure(pca.explained_variance_ratio, n_pca_i)
                pc_fig, pc_index = no_update, no_update  # PC callback redraws
            if gk is None:
                gk_status = ""
            elif gk_stale:
                gk_status = "Stale: parameters changed — run clustering again"
            else:
                gk_status = (f"GK: K={gk.k}, m={gk.m:g}, {gk.n_iter} iterations, "
                             f"final objective {gk.objective:.4g}"
                             + ("" if gk.converged else " — NOT converged (diagnostic)"))
            return (f"{n_sel:,} pixels × {d} channels (selected)",
                    rank_bound or 512,
                    c is None,
                    pca is None or n_pca_i > pca.n_computed,
                    pca_status, gk_status, variance_fig,
                    _empty_figure("Run PCA to view the score maps") if cleared else pc_fig,
                    0 if cleared else pc_index,
                    _empty_figure("Run clustering to view the dominant-cluster map")
                    if cleared else no_update,
                    [] if cleared else no_update)

        @app.callback([Output("analysis-pca-status", "children", allow_duplicate=True),
                       Output("analysis-variance", "figure", allow_duplicate=True),
                       Output("analysis-pc-index", "data", allow_duplicate=True),
                       Output("analysis-run-gk", "disabled", allow_duplicate=True),
                       Output("analysis-gk-status", "children", allow_duplicate=True),
                       Output("analysis-labels", "figure", allow_duplicate=True),
                       Output("analysis-membership-gallery", "children", allow_duplicate=True)],
                      Input("analysis-run-pca", "n_clicks"),
                      State("analysis-n-pca", "value"),
                      State("analysis-standardize", "value"),
                      State("gen", "data"), State("roi-store", "data"),
                      State("ch-store", "data"),
                      State("analysis-spatial-scope", "value"),
                      State("analysis-spectral-scope", "value"),
                      prevent_initial_call=True)
        def _run_pca(_n, n_pca, std, _gen, roi, ch, scope_spatial, scope_spectral):
            with state_lock:
                c, revision, acq, name = (state["cube"], state["revision"],
                                          state["mask"], state["name"])
                rev_c = state["controls_rev"]  # parameter revision at job start
            if c is None:
                return "Load a cube first", no_update, no_update, True, \
                    no_update, no_update, no_update
            try:
                mask, channels = _analysis_selection(c, acq, roi, ch,
                                                     scope_spatial, scope_spectral)
                result = compute_pca(c, mask=mask, channels=channels,
                                     n_pca=int(n_pca or 1),
                                     dataset_revision=f"rev{revision}:{name}",
                                     standardize=bool("yes" in (std or [])))
            except ValueError as err:
                with state_lock:
                    pca0 = state["pca"]
                return (f"PCA: {err}", no_update, no_update,
                        pca0 is None or int(n_pca or 1) > pca0.n_computed,
                        no_update, no_update, no_update)
            # F11: the dataset changed while we computed — never publish it.
            # Audit must-fix #5: the same holds for a SELECTION change (the
            # revision only bumps on load/clear): an in-flight PCA computed on
            # a previous selection must not be committed.
            sig = _analysis_sig(_gen, roi, ch, scope_spatial, scope_spectral, std)
            with state_lock:
                # prev_sig None = first commit for this dataset (S has not
                # fired yet, e.g. notebook/deploy start) — accept it.
                prev_sig = state["clustering_sig"]
                if state["revision"] != revision \
                        or (prev_sig is not None and prev_sig != sig) \
                        or state["controls_rev"] != rev_c:
                    return ("Selection changed during compute — run PCA again",
                            no_update, no_update, True,
                            no_update, no_update, no_update)
                state["pca"] = result
                state["gk"] = None
                state["clustering_sig"] = sig
            retained = max(1, min(int(n_pca or 1), result.n_computed))
            return (f"PCA: {result.n_computed} components computed, {retained} retained — "
                    f"{int(result.mask.sum()):,} pixels × {len(channels)} channels "
                    f"({result.backend}, standardize={result.standardize})"
                    + (f", {result.n_excluded} all-zero excluded"
                       if result.n_excluded else ""),
                    _variance_figure(result.explained_variance_ratio, retained), 0,
                    False, "",
                    _empty_figure("Run clustering to view the dominant-cluster map"),
                    [])

        @app.callback(Output("analysis-pc-index", "data", allow_duplicate=True),
                      Input("analysis-pc-prev", "n_clicks"),
                      Input("analysis-pc-next", "n_clicks"),
                      State("analysis-pc-index", "data"), State("analysis-n-pca", "value"),
                      prevent_initial_call=True)
        def _pc_navigate(_prev, _next, index, n_pca):
            count = int(n_pca or 0)
            if not count:
                return 0
            step = -1 if ctx.triggered_id == "analysis-pc-prev" else 1
            return (int(index or 0) + step) % count

        @app.callback([Output("analysis-pc-map", "figure", allow_duplicate=True),
                       Output("analysis-pc-position", "children")],
                      Input("analysis-pc-index", "data"),
                      Input("analysis-n-pca", "value"), Input("gen", "data"),
                      prevent_initial_call="initial_duplicate")
        def _pc_figure(index, n_pca, _gen):
            pca = state.get("pca")
            n_pca_i = int(n_pca or 0)
            if pca is None:
                return _empty_figure("Run PCA to view the score maps"), ""
            if not n_pca_i or n_pca_i > pca.n_computed:
                return _empty_figure("Run PCA first"), ""
            i = max(0, min(int(index or 0), n_pca_i - 1))
            z = spatial_map(pca.scores[:, i], pca.mask)
            finite = z[np.isfinite(z)]
            limit = float(np.max(np.abs(finite))) if finite.size else 1.0
            fig = _elemental_map_figure(z, f"PC {i + 1} scores (symmetric scale)",
                                        -limit, limit, colorscale="RdBu",
                                        color_label="score")
            return fig, f"PC {i + 1} / {n_pca_i}"

        @app.callback([Output("analysis-gk-status", "children", allow_duplicate=True),
                       Output("analysis-labels", "figure", allow_duplicate=True),
                       Output("analysis-membership-gallery", "children", allow_duplicate=True)],
                      Input("analysis-run-gk", "n_clicks"),
                      State("analysis-n-pca", "value"), State("analysis-k", "value"),
                      State("analysis-m", "value"), State("analysis-max-iter", "value"),
                      State("analysis-seed", "value"),
                      State("gen", "data"), State("roi-store", "data"),
                      State("ch-store", "data"),
                      State("analysis-spatial-scope", "value"),
                      State("analysis-spectral-scope", "value"),
                      State("analysis-standardize", "value"),
                      prevent_initial_call=True)
        def _run_gk(_n, n_pca, k, m, it, seed, _gen, roi, ch, scope_spatial,
                    scope_spectral, std):
            with state_lock:
                pca, revision = state["pca"], state["revision"]
            if pca is None:
                return "Run PCA first", no_update, no_update
            with state_lock:
                if state["gk_running"]:
                    return ("Clustering already running — wait for the "
                            "current job to finish"), no_update, no_update
                state["gk_running"] = True
                rev_c = state["controls_rev"]
            try:
                try:
                    result = compute_gk(pca, pca_revision=pca.dataset_revision,
                                        n_pca=int(n_pca or 1), k=int(k or 2),
                                        m=float(m or 2.3), max_iter=int(it or 200),
                                        seed=int(seed or 0))
                except ValueError as err:
                    return f"Clustering: {err}", no_update, no_update
                # Audit must-fix #5 + round-2 #2: the PCA it clusters, the
                # selection and the control parameters must all be the ones
                # the job started from. A parameter change mid-compute makes
                # S re-fire (advancing controls_rev), so the late result is
                # discarded without touching a newer job's state.
                sig = _analysis_sig(_gen, roi, ch, scope_spatial, scope_spectral, std)
                with state_lock:
                    prev_sig = state["clustering_sig"]
                    if state["pca"] is not pca or state["revision"] != revision \
                            or (prev_sig is not None and prev_sig != sig) \
                            or state["controls_rev"] != rev_c:
                        return ("Selection or parameters changed during "
                                "compute — run again"), no_update, no_update
                    state["gk"] = result
                z = dominant_cluster_map(result.memberships, pca.mask)
                status = (f"GK: K={result.k}, m={result.m:g}, {result.n_iter} iterations, "
                          f"final objective {result.objective:.4g}")
                if not result.converged:
                    status += (f" — NOT converged within {result.max_iter} "
                               "iterations (diagnostic)")
                # Figures ride inside the new cards: a pattern output cannot
                # target components that do not exist in the layout yet
                # (first run → 500).
                return (status, _labels_figure(z, result.k),
                        [_membership_card(i + 1, _membership_figure(
                            spatial_map(result.memberships[:, i], pca.mask), i + 1, "Gray"))
                         for i in range(result.k)])
            finally:
                with state_lock:
                    state["gk_running"] = False

        @app.callback(Output({"type": "analysis-membership-plot", "cluster": ALL}, "figure"),
                      Input({"type": "analysis-membership-cmap", "cluster": ALL}, "value"),
                      prevent_initial_call=True)
        def _membership_cmap(cmaps):
            """Colormap change: redraw the triggered card only, never refit."""
            if not cmaps:
                return no_update
            gk, pca = state.get("gk"), state.get("pca")
            out = [no_update] * len(cmaps)
            if gk is not None and pca is not None and isinstance(ctx.triggered_id, dict):
                i = ctx.triggered_id["cluster"] - 1
                if 0 <= i < len(out):
                    out[i] = _membership_figure(
                        spatial_map(gk.memberships[:, i], pca.mask), i + 1, cmaps[i])
            return out

    return app
