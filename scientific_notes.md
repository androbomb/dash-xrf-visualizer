# Scientific notes — XRF visualizer

Verified conventions and numerical contracts. Facts marked **M0** come from
the read-only audit of 2026-11-10 (legacy code + example files); facts marked
**approved** were fixed by the user on 2026-11-10. Nothing here is invented.

## Data cube schema (M0, from legacy code + `data_example/`)

### Converter formats (M30, 2026-11-26)

- `.ome.tif[f]` and `.fits`/`.fit` use the public readers in
  `chnet-xrf-raw-data-converter==0.1.4`; these are its converter schema, not
  arbitrary OME-TIFF/FITS files. Legacy NPZ/HDF5/NPY readers remain supported.
- Cube counts remain `(H,W,C)` and are not calibrated or rebinned by this app.
  Converter energy, calibration metadata, spatial axes, full metadata and
  acquisition mask are retained. `False` mask pixels are excluded from
  reductions and shown transparent in maps; valid zero-count pixels remain 0.
- Explicit energy vectors take precedence over calibration/WCS, with a warning
  on disagreement. A linear vector can populate m/q; nonuniform vectors remain
  explicit and are not represented as a linear calibration. Manual calibration
  remains a plot-axis override and does not change counts. Elemental line
  integration uses linear m/q; for a nonuniform vector the user must supply a
  manual linear calibration before using that feature.
- Verified with the real 512-channel Ragazzo-triste FITS/OME-TIFF pair:
  `(145,215,512)`, count values and masks match exactly; selected ROI spectra
  match. Real corpus is git-ignored under `data_example/xrfraw-format-check/`.

- Cube: 3-D array, **shape (H, W, C)** — rows, columns, spectral channels last.
  Legacy key: `img` (HDF5 dataset / .npz key); the key name was env-overridable
  in legacy (`NAME_OF_IMAGE_IN_FILE`, default `img`).
- **Example files** (user-supplied, in git-ignored `data_example/`, inspected
  via mmap metadata + small slices only):
  - `Mantegna_mappa3b_centro-sx_35kV-90uA.npz`: `img` float32, (76, 177, 500)
  - `Ragazzo-triste_area4_centrodx_38-80_calibrated.npz`: `img` float32, (145, 212, 500)
- **No energy axis is stored in the files** (no `energy` key, no attributes).
  Peak channels (~130–160 of 500) map to different keV under different ranges,
  so the per-file energy range cannot be recovered from the file alone.
- Storage dtype in the examples is **float32**; integer count files
  (int16/int32/uint16/uint32) are also accepted and converted to float64 at
  load (exact for every int32/uint32 value).

## Energy axis and calibration (approved 2026-11-10)

- **Uncalibrated cube → channel (ADC) axis only.** The app must never invent a
  keV calibration from an array.
- **Manual calibration:** `E(i) = m·i + q` with `m` in keV/channel and `q` in
  keV, entered by the user in the UI. For C channels this spans `q` to
  `m·(C−1)+q`; the UI accepts finite `m > 0` so the plotted energy axis is
  increasing. Calibration rescales plotted X coordinates and does not alter
  cube values.
- **Calibrated zoom:** a spectrum selection `[E_lo,E_hi]` maps back to ADC via
  `(E-q)/m` before recomputing the map.
- **XRF line window:** for catalog line energy `E_line` and requested width `w`
  (keV), the selected channels are those with center energies in
  `[E_line-w/2, E_line+w/2]`; the map still uses an unweighted discrete sum of
  those channels. The line catalog supplies reference energies, not detector
  calibration.
- **Map PNG export:** the export uses the current channel-sum matrix (and
  visible spatial ROI, if selected), maps each value through the active
  colorscale/limits/log transform, and writes exactly one RGBA PNG pixel per
  matrix element. No interpolation, axes, colorbar, or point markers are added.
- Historical notes (context only, not reused):
  - Legacy hardcoded `0.5–38.5 keV` over all channels (`RendererXRF._E_int`,
    `BASIC_ENERGY_RANGE_FOR_CALIBRATION`); user-confirmed as a remnant of
    manual calibration for the (removed) AIRES network.
  - Legacy CHNet XML convention (deferred custom-raw path): `E = m·i·32 + q`
    (m per 32 ADC). When reusing old XML values, divide m by 32.

## Reduction rules (approved 2026-11-10)

- **Spectral interval → map:** `map[h, w] = Σ_{c=s}^{e-1} cube[h, w, c]` —
  **plain sum of counts, no energy-bin-width weighting, no normalization.**
- **Spatial ROI → spectrum:** `spec[c] = Σ_{(h,w)∈ROI} cube[h, w, c]` —
  **plain sum over pixels, no averaging, no normalization.**
- Multi-point selection (M4): sum over the listed pixel coordinates (same rule).
- **Empty selection → all zeros.** Out-of-range bounds are clamped at the UI
  boundary; the public API raises `ValueError` (M3).
- **Accumulation dtype: always float64**, regardless of storage dtype. float32
  accumulation gives different results (pinned by
  `tests/test_baseline_reductions.py::test_float64_promotion_rule`).
- NaN policy: propagate (no silent zeroing); stated explicitly in M3.

## Axis orientation (M0)

- Display: **x-axis = column (dim 1)**, y-axis = row (dim 0), y increasing
  downward (plotly imshow default `origin='upper'`).
- Legacy bug (do NOT port): `update_spectra` fed the display x-range into dim 0
  and the display y-range into dim 1 — transposed for non-square regions.
  The new app fixes the semantics above and pins it with non-square ROI tests.

## Golden baseline (M1, 2026-11-10)

- Deterministic synthetic cube (H, W, C) = (48, 64, 512), float32, closed form
  (no RNG): spatially varying background + Gaussian peaks at channels
  100/250/400; region [10:20, 30:40] doubled.
- Files: `tests/fixtures/synthetic_cube.{npz,h5,npy}` + `golden.json`
  (regenerate: `.venv/bin/python tests/make_fixture.py`).
- Total (float64): **23415048.096206427**.
- M3 (JAX) and M4 (UI) must match `golden.json` exactly.

## JAX backend policy (M1, 2026-11-10)

- Default environment: **CPU-only JAX** (plain `jax` package, no CUDA plugin).
  Verified on this host (RTX 5070 Ti visible): `import jax; jax.devices()` →
  `CpuDevice(0)`, no CUDA process, no VRAM change (`nvidia-smi` before/after).
- GPU is an **opt-in variant** (`jax[cuda12]`), documented in
  `deploy/uv/README.md`, marked **NOT TESTED**. Known XLA behavior to guard:
  the GPU allocator pre-reserves a fraction of VRAM on first use (see that doc).

## M3 reductions implementation (2026-11-10)

- `src/xrf_visualizer/processing/` runs on JAX with **x64 forced**
  (`jax_enable_x64`): cubes stay float32 in memory, only the reduction
  accumulates in float64.
- Device policy: native JAX selection (`JAX_PLATFORM_NAME`). The venv ships
  CPU-only jax, so nothing touches the GPU; a `jax[cuda12]` build is the
  documented **NOT TESTED** GPU variant (`deploy/uv/README.md`).
- **Parity:** all 7 golden keys match bit-exactly on CPU (sequential
  float64 reference). Float32 accumulation differs by ~2e-7 relative, so
  exact parity catches a dtype regression. Shortcut: XLA's reduction order
  is not strictly sequential; other shapes or the GPU backend may drift by
  a few ulp (GPU parity test marked NOT TESTED).
- API contract: `map_from_channels(cube, s, e)`, `spectrum_from_roi(cube,
  y0, y1, x0, x1)` (y=row, x=col), `spectrum_from_points(cube, rows, cols)`,
  `calibrate(C, m, q)`, `energy_to_channel(axis, E)`,
  `channel_range_for_energy(axis, E_lo, E_hi)`; out-of-range inputs raise
  ValueError (the UI clamps before calling).

`operational_plan.md` owns scope and acceptance criteria; `AGENTS.md` owns
rules; `timeline.md` records only work actually completed.
