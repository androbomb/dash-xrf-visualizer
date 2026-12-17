# XRF-only visualizer — project to-do

> Future requirements are user decisions, not verified legacy implementation.
> M0–M28 completed 2026-11-10/13 (evidence in `timeline.md`); PyPI `xrf-visualizer 0.1.0` published 2026-11-15 (tag `v0.1.0`).

## Audit bug fixes (Codex audit `audit/`, approved 2026-11-15) — in progress

Six steps, sync + commit after each step. **No pushes or new publishes during
the fix phase** (user constraint). F-labels refer to `audit/audit_codex.md`.

- [x] **Step 1** (2026-11-15) — F1 load dispatch on `ctx.triggered_id` (old code branched on cumulative `n_clicks` counters: after one Change-file/URL click every later upload was discarded or overwritten); F2 single commit block for load and clear (24 outputs: message, cube name, gen, ROI/ch/points stores, numeric fields, scale, empty calibration — no stale selection survives); F13 public `validate_cube_array` on all reader paths (zero-length axes / non-3-D cubes → ValueError, not IndexError/accepted); F14 filename from `Content-Disposition` via `get_filename()` (RFC 5987), not the URL path; F8 `allow_duplicate=True` only on the secondary Output writers. Evidence: 73 passed, 1 skipped (GPU).
- [ ] **Steps 2–4** (one sync per step) — F3 ROI clamp off-by-one at the edges; F4 `build_app(XrfCube)` uses the channel axis while a stored energy axis exists; F5 `_line_channel_range` inclusive upper bound (off-by-one channel); F6 spectrum selection round-trip off-by-one after calibration; F7 PNG export crop semantics vs README promise (a test currently pins the opposite behavior — decide which is correct).
- [ ] **Step 5** — F9, F10, F17–F19 (deploy/publish). F10 code-side URL destination restriction awaits a separate user decision.
- [ ] **Step 6** — F15 reduction cache; F16 GPU device reporting (possible false positive: JAX CUDA devices report `platform="cuda"`, not `"gpu"` — verify before changing).

## Now — M1 baseline + approved docs (completed 2026-11-10)

- [x] uv project at root: `pyproject.toml`, `uv.lock`, `.python-version` (3.12); CPU-only JAX default (no GPU pre-allocation — verified with `nvidia-smi`).
- [x] Deterministic synthetic fixture (48×64×512 float32) as .npz/.h5/.npy + `golden.json`; generator `tests/make_fixture.py`.
- [x] Baseline tests: golden reductions (float64 rule), interval/ROI edge cases, encoding consistency — 5 passed in <1 s.
- [x] Docs sync: `scientific_notes.md` (verified conventions), `operational_plan.md` (M0 findings), this file, `timeline.md`, `AGENTS.md`, real `README.md` (bootstrap removed).
- [x] Jupyter kernel registered from the project venv (`xrf-viz`); instructions in `deploy/uv/README.md`.
- [x] Gate: user review of M1 → approve M2 (approved 2026-11-10).

## Done — M2: readers + source package (completed 2026-11-10)

- [x] `src/xrf_visualizer/data/`: readers for `.h5` (key `img`), `.npz` (`img` + optional `energy`), `.npy` (channel axis only); schema validation (ndim=3, dtype, shape) with informative errors; readers never import Dash.
- [x] Migrate `XRFlines.json` (347 CHNet lines, legacy `application/static/`) into the package as static data.
- [x] `tests/test_readers.py`: fixture round-trips + schema validation + bounded metadata check of `data_example/` files.
- [x] Gate: reader tests green (17/17), no AIRES coupling (grep clean).

## After M3 (approval-gated)

- [x] M3 — `processing/`: `backend.py` (x64 forced, native JAX device policy: CPU in this venv, GPU via `JAX_PLATFORM_NAME`, `backend_info`/`require_backend`) + `reductions.py` (`map_from_channels`, `spectrum_from_roi`, `spectrum_from_points`, `calibrate`, `energy_to_channel`, `channel_range_for_energy`; out-of-range raises ValueError); JAX parity vs `golden.json` **bit-exact** on all 7 keys; GPU agreement test marked NOT TESTED (skips here).
- [x] M4 — `ui/`: map left + spectrum right; zoom = selection via `relayoutData` (image zoom → spectrum, spectrum zoom → map, autorange = reset); explicit selection: numeric ROI panel, multi-point (rows/cols), numeric channel interval; zmin/zmax, colorscale, log; manual m/q calibration (keV axis when m set, else ADC); `example.ipynb` with `path_to_file`. Evidence: 31 passed + 1 GPU skip; live-server E2E (real Mantegna cube): figures bit-exact vs `processing/`, zoom→ROI `[19,30,10,50]`, zoom→interval `[100,120]`, point validation + error msg. Dash 4.5 single-Output callbacks return the raw value; multi-Output callbacks return tuples.
- [x] M5 — AIRES/TF absence gate: `grep -ri "aires|tensorflow|keras" src/ pyproject.toml` → 0 hits; `deploy/docker/` (Dockerfile + README), `deploy/wslc/` (Containerfile + README), `deploy/apptainer/` (xrf-viz.def + README) all marked NOT TESTED (CPU-only JAX image, `XRF_CUBE` env + `/data` bind, port 8765); final README pass.
- [x] M6 — Empty start + file loading: `build_app(cube=None)`; upload (`.npz`/`.h5`/`.npy`) or http(s) link in the UI (500 MB cap, magic-byte sniffing); `sniff_format`/`load_cube_bytes`/`download_cube` in `data/`; `XRF_CUBE` now optional in all containers (empty app when unset); markdown synced (README, how_to_deploy_*, container READMEs, plan, timeline). Evidence: 49 passed + 1 GPU skip; empty-app E2E over HTTP (upload → map bit-exact vs `map_from_channels`, bad link → clear error + state untouched, change-file → cleared).
- [x] M7 — UI fix + legacy look: (a) dash 4.5.0 return convention fixed — with a single `Output` the renderer sends `outputs` as a single object and the callback value is assigned as-is, so callbacks return the **raw value** (the previous `[value]` wrap double-wrapped the stores: `[[...]]` → 500 in `_spec_figure`/`_map_figure` on real WSLC traffic, figures came back as `[fig]` = "file not loaded"); (b) legacy look ported per user request — `dash-bootstrap-components` (DARKLY theme, `#4196B4` navbar, fluid container, 5/7 columns) added as a dependency. Evidence: 49 passed + 1 GPU skip; HTTP E2E using the real renderer body format (single-object `outputs`): initial figures 200 + DICT + bit-exact, zoom → flat stores (`[9,20,10,40]`, `[100,120]`), post-zoom figures bit-exact, double-click reset, empty state no 500.
- [x] M8 — UI selection and calibration clarity: aligned map controls, 2×2 ROI fields, wider rows/cols and m/q, explicit “Apply calibration” button; figure titles show active map interval (ADC or calibrated keV) and spectrum ROI/points. Calibration remains plot-axis-only. Evidence: 49 passed + 1 GPU skip; title/calibration assertions added.
- [x] M9 — Callback behavior + Dash 4 notebook compatibility: route ROI/channel changes by the actual triggering component (not stale `relayoutData`), preserve live figure refresh for zoom/selections and display controls, use `jupyter_mode="inline"`. Evidence: HTTP callback tests cover zoom→ROI→spectrum, explicit ROI override, spectrum zoom→map, explicit interval override, zmin/zmax including zero, and Apply calibration.
- [x] M10 — Follow-up UI action behavior: Apply ROI sets map axes and spectrum ROI; Apply interval sets spectrum axes and map interval; Apply scale explicitly refreshes color limits; legacy `jupyter_mode=True` is normalized to Dash 4's `"inline"`. Evidence: HTTP callback tests plus mode-normalization test.
- [x] M11 — Plotly interactions and shared display behavior: accept actual `axis.range[n]` relayout payloads; overlay selected points on the map; apply log1p to map and spectrum counts; zmin/zmax are committed by Apply scale while colormap/log remain live. Evidence: HTTP callback test with real relayout keys and bit-exact map/spectrum data assertions.
- [x] M12 — Scale/clear/calibration follow-up: apply zmin/zmax to Plotly's shared `coloraxis`; Clear selection resets points, ROI and channel interval; calibration displays a confirmation and active m/q. Evidence: HTTP callback tests verify coloraxis limits, all reset stores/axes, and calibration status/title/range.
- [x] M13 — Fix ROI zoom bounds and scale reset; confirm calibration behavior on real Ragazzo-triste data.
- [x] M14 — Commit calibration and scale settings only on their buttons; add searchable `XRFlines.json` selection and width-centered channel integration.
- [x] M15 — Convert calibrated spectrum selections from keV back to ADC channels; gate line Apply on calibration and show the selected line.
- [x] M17 — Keep map pixels square while enabling arbitrary rectangle selection; size the responsive map frame to the current ROI.
- [x] M18 — Download the current map/visible ROI as a no-axes, no-colorbar, exact-pixel PNG using the active display colorscale and limits.

## Done — M19–M28: interactions and elemental gallery

- [x] M19–M23 — Restore map double-click reset paths; ensure Apply calibration captures both current m/q values.
- [x] M24 — Use plain text calibration inputs (comma or point decimals); transform map scale limits consistently in log mode, including PNG export.
- [x] M25 — User confirmed calibration, log scale, and map reset work in the notebook. Latest full suite: 61 passed, 1 skipped (GPU).
- [x] M26 — Full-field multi-line map/spectrum gallery, calibration gate, per-line widths, shared/default or per-line autoscale, range titles, and PNG/SVG/JSON ZIP export. Tests: 63 passed, 1 skipped (GPU).

## Later — remaining release/maintenance work

- [x] PyPI release: `xrf-visualizer 0.1.0` published 2026-11-15 (tag `v0.1.0`,
  TestPyPI rehearsal done, Trusted Publishing configured, CI green run on
  GitHub). Guide: `deploy/how_to_deploy_pip.md`.
- [ ] After the audit fix phase: publish the next reviewed version tag (post-0.1.0).

- [ ] Drag-mode select on the map (deferred by user 2026-11-11): plotly drag-mode selection in addition to zoom = selection; zoom + numeric ROI panel cover the need for now.
- [ ] Ask user to manually test Docker and Apptainer; WSLC was reported working by the user. Document results without claiming unverified container tests.
- [ ] GPU validation on the user's WSL2 (RTX 5070 Ti / sm_120, cu12): `jax[cuda12]` variant + VRAM behavior with the documented XLA flags.
- [ ] Review removal of legacy `dash-xrf-analyzer/` **only after explicit final user approval**.

## Resolved (2026-11-10, user decisions)

- Data schema: legacy `img` key, (H, W, C); examples float32, C=500, no stored energy axis → channel axis by default, manual `E(i) = m·i + q` calibration in UI.
- Integration/aggregation: plain sums, no normalization (map over channels, spectrum over pixels).
- ROI interaction: zoom = selection (legacy semantics) + drag select + numeric panel + multi-point.
- `.npz` may carry an optional `energy` vector; `.npy` channel axis only.
- AIRES / model / inference / segmentation UI: removed (not re-asked). Custom raw reader: DEFER.

- [x] M27 — Reference-point calibration: exact two-point line or OLS for N>2; 64 passed, 1 skipped (GPU).

- [x] M28 — Theme-readable controls, line-selection heading, reversed grayscale default; 65 passed, 1 skipped (GPU).

- [x] M30 — OME-TIFF/FITS converter-schema support: retain legacy readers, adapt xrfraw 0.1.4 metadata/calibration/mask, and load through notebook path, upload and URL reader paths. Real FITS/OME pair and UI uploads verified; suite 102 passed, 1 skipped. v0.1.3 sdist/wheel build and uv lock check pass. Nonuniform energy axes are displayed exactly; elemental-line integration still requires linear/manual m/q.

- [x] M31 — Optional spectral analysis (v0.1.4 feature, branch `feat/clustering`): `clustering` extra pinned to `xrf-fgk==0.1.0`, numpy adapter in `processing/clustering.py` (2 GiB budget, lazy engine), collapsible accordion + 6 callbacks (PCA, variance/PC figures, fuzzy GK, per-cluster colorscale), native `favicon.ico`. Base install unchanged; suite 109 passed, 1 skipped; live browser smoke PCA→GK green (K=4, m=2.3, converged). Next: `uv lock`, commit, then user-driven release TestPyPI→PyPI→GitHub Release.

- [x] M32 — Energy-interval input (keV, under the channel inputs) with an "Apply energy interval" button gated on calibration/file energy axis; lasso selection on the map (4 buttons: lasso mode, integrate, show/hide outline, reset) with the spectrum restricted to the lasso area ("Lasso selection" title) while active, and the lasso outline painted into the downloadable PNG when active and visible. No new dependencies (numpy-only point-in-polygon mask; dash 4.5 captures lasso cells via `selectedData`); server-side mask cache keyed by (revision, cells). Suite 119 passed, 1 skipped. Version aligned to 0.1.4.
