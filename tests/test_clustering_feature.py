"""E2E tests for the optional spectral-analysis feature (xrf-fgk extra).

Runs the real engine against the synthetic fixture: PCA -> fuzzy GK through
the live app callbacks (HTTP path where the outputs are plain, raw calls for
pattern-matched outputs), plus the invalidation table and adapter guards.
Dash 4.5 keys callback_map by OUTPUTS (duplicates get an @hash suffix).
"""
import types
from pathlib import Path

import numpy as np
import pytest
from dash import no_update

from xrf_visualizer.processing import clustering as cl
from xrf_visualizer.ui import app as app_mod
from xrf_visualizer.ui.app import build_app, clustering_available

from test_ui_app import _http_callback

FIX = Path(__file__).parent / "fixtures"
NPZ = FIX / "synthetic_cube.npz"
H, W, C = 48, 64, 512

CONTROLS = {"gen.data": 1, "roi-store.data": [0, H, 0, W], "ch-store.data": [0, C],
            "analysis-spatial-scope.value": "full", "analysis-spectral-scope.value": "full",
            "analysis-n-pca.value": 5, "analysis-standardize.value": ["yes"],
            "analysis-k.value": 4, "analysis-m.value": 2.3,
            "analysis-max-iter.value": 200, "analysis-seed.value": 0}

# Engine-dependent tests skip cleanly when the xrf-fgk extra is absent.
needs_engine = pytest.mark.skipif(not clustering_available(),
                                  reason="xrf-fgk extra not installed")


@pytest.fixture(scope="module")
def cube():
    return np.load(NPZ, allow_pickle=False)["img"]


@pytest.fixture(scope="module")
def app(cube):
    assert clustering_available(), "these tests need the xrf-fgk extra installed"
    return build_app(cube)


def _key(app, *must, **must_not):
    for k in app.callback_map:
        if all(m in k for m in must) and all(n not in k for n in must_not):
            return k
    raise KeyError(must)


def _fn(app, key):
    fn = app.callback_map[key]["callback"]
    return getattr(fn, "__wrapped__", fn)


def _nav_key(app):
    return next(k for k in app.callback_map if k.startswith("analysis-pc-index.data@"))


def _s(app, **overrides):
    return _http_callback(app, _key(app, "analysis-input-summary"),
                          {**CONTROLS, **overrides}, {}, "analysis-spatial-scope.value")


def _run_pca(app, clicks, **state):
    return _http_callback(
        app, _key(app, "analysis-pca-status", **{"analysis-input-summary": 1}),
        {"analysis-run-pca.n_clicks": clicks}, state, "analysis-run-pca.n_clicks")


@needs_engine
def test_e2e_pca_and_gk_flow(app):
    # S: resolved selection, PCA ready, GK idle.
    (summary, nmax, pca_disabled, gk_disabled, pca_status, gk_status, var_fig,
     pc_fig, pc_index, labels_fig, gallery) = _s(app)
    assert summary == f"{H * W:,} pixels × {C} channels (selected)"
    assert nmax == min(H * W - 1, C)
    assert pca_disabled is False and gk_disabled is True
    assert "Run PCA" in var_fig["layout"]["annotations"][0]["text"]

    # R: PCA on the full selection; M = min(max(5, 20), rank) = 20.
    (status, var_fig, pc_index, gk_disabled, gk_status, labels, gallery) = _run_pca(
        app, 1, **{"analysis-n-pca.value": 5, "analysis-standardize.value": ["yes"],
                   "gen.data": 1, "roi-store.data": [0, H, 0, W], "ch-store.data": [0, C],
                   "analysis-spatial-scope.value": "full",
                   "analysis-spectral-scope.value": "full"})
    assert status.startswith("PCA: 20 components computed, 5 retained")
    assert gk_status == "" and gallery == []  # a fresh PCA clears the GK view
    assert "first 20 PCs shown" in var_fig["layout"]["title"]["text"]
    assert pc_index == 0
    assert gk_disabled is False  # R enables the GK button itself (S does not re-fire)
    (summary, _nmax, _pd, gk_disabled, pca_status, _gs, _vf, _pf, _pi, _lf, _g) = _s(app)
    assert gk_disabled is False and "PCA: 20 computed, 5 retained" in pca_status

    # PC gallery: current component figure + wrap-around navigation.
    (fig, pos) = _http_callback(app, _key(app, "analysis-pc-position"),
                                {"analysis-pc-index.data": 0, "analysis-n-pca.value": 5,
                                 "gen.data": 1}, {}, "analysis-pc-index.data")
    assert fig["layout"]["title"]["text"] == "PC 1 scores (symmetric scale)"
    assert pos == "PC 1 / 5"
    assert _http_callback(app, _nav_key(app),
                          {"analysis-pc-prev.n_clicks": 1, "analysis-pc-next.n_clicks": 0},
                          {"analysis-pc-index.data": 0, "analysis-n-pca.value": 5},
                          "analysis-pc-prev.n_clicks") == 4

    # G: fuzzy GK over the retained scores; exactly K cards + K discrete colors.
    gk = _fn(app, _key(app, "analysis-gk-status",
                       **{"analysis-input-summary": 1, "analysis-pca-status": 1}))
    (status, labels, cards) = gk(1, 5, 4, 2.3, 200, 0,
                                 1, [0, H, 0, W], [0, C], "full", "full", ["yes"])
    assert status.startswith("GK: K=4, m=2.3")
    cb = labels["layout"]["coloraxis"]["colorbar"]
    assert list(cb["tickvals"]) == [0.5, 1.5, 2.5, 3.5]
    assert list(cb["ticktext"]) == ["Cluster 1", "Cluster 2", "Cluster 3", "Cluster 4"]
    assert labels["layout"]["coloraxis"]["cmax"] == 4.5
    assert len(cards) == 4
    # Initial figures ride inside the cards (a pattern output cannot target
    # components that do not exist in the layout yet).
    assert cards[0].children.children[2].figure["layout"]["title"]["text"] \
        == "Cluster 1 membership"

    # S: a parameter-only change (K) leaves PCA valid and marks GK stale.
    (_sum, _n, _pd, _gd, _ps, gk_status, _vf, _pf, _pi, _lf, _g) = _s(app, **{"analysis-k.value": 6})
    assert "Stale" in gk_status

    # S: a scope change invalidates everything (selection signature changed).
    (summary, _n, _pd, gk_disabled, pca_status, _gs, var_fig, pc_fig, pc_index,
     labels_fig, gallery) = _s(app, **{"analysis-spatial-scope.value": "roi",
                                       "roi-store.data": [10, 20, 10, 20]})
    assert summary == "100 pixels × 512 channels (selected)"
    assert gk_disabled is True and pca_status == ""
    assert "Run PCA" in var_fig["layout"]["annotations"][0]["text"]

    # R + G again on the ROI selection: fresh results, K=3.
    (status, var_fig, pc_index, gk_disabled, gk_status, labels, gallery) = _run_pca(
        app, 2, **{"analysis-n-pca.value": 3, "analysis-standardize.value": ["yes"],
                   "gen.data": 1, "roi-store.data": [10, 20, 10, 20], "ch-store.data": [0, C],
                   "analysis-spatial-scope.value": "roi",
                   "analysis-spectral-scope.value": "full"})
    assert status.startswith("PCA: 20 components computed, 3 retained")
    assert gk_disabled is False
    (status, labels, cards) = gk(2, 3, 3, 2.3, 200, 0,
                                 1, [10, 20, 10, 20], [0, C], "roi", "full", ["yes"])
    assert status.startswith("GK: K=3") and len(cards) == 3
    assert labels["layout"]["coloraxis"]["cmax"] == 3.5

    # N_pca above the preview (M=20): recompute hint, GK stays disabled.
    (_sum, _n, _pd, gk_disabled, pca_status, _gs, var_fig, _pf, _pi, _lf, _g) = \
        _s(app, **{"analysis-n-pca.value": 21, "analysis-spatial-scope.value": "roi",
                   "roi-store.data": [10, 20, 10, 20]})
    assert "exceeds preview M = 20" in pca_status and gk_disabled is True

    # C: colormap change redraws only the triggered cluster card.
    cmap_cb = _fn(app, _key(app, "analysis-membership-plot", **{"analysis-gk-status": 1}))
    import json

    import dash._callback_context as _ccx  # type: ignore[import-not-found]
    token = _ccx.context_value.set(_ccx.AttributeDict(triggered_inputs=[
        {"prop_id": json.dumps({"type": "analysis-membership-cmap", "cluster": 2}) + ".value",
         "value": "Yellows"}]))
    try:
        out = cmap_cb(["Gray", "Yellows", "Viridis"])
    finally:
        _ccx.context_value.reset(token)
    assert out[1]["layout"]["title"]["text"] == "Cluster 2 membership"
    assert out[0] is no_update and out[2] is no_update

    # G: max_iter=2 must finish (converged or not) and report n_iter <= 2.
    (status, _l, _c) = gk(3, 3, 3, 2.3, 2, 0,
                          1, [10, 20, 10, 20], [0, C], "roi", "full", ["yes"])
    assert status.startswith("GK: K=3, m=2.3")
    n_iter = int(status.split(", ")[2].split(" ")[0])
    assert 1 <= n_iter <= 2 and ("NOT converged" in status) == (n_iter == 2)


@needs_engine
def test_inflight_compute_rejected_after_selection_change(app):
    # Audit must-fix #5: a PCA captured on an earlier selection must not be
    # committed once the selection has moved on (the commit gate used to
    # check only the cube revision, which a selection change does not bump).
    _run_pca(app, 1, **{"analysis-n-pca.value": 5,
                        "analysis-standardize.value": ["yes"],
                        "gen.data": 1, "roi-store.data": [0, H, 0, W],
                        "ch-store.data": [0, C],
                        "analysis-spatial-scope.value": "full",
                        "analysis-spectral-scope.value": "full"})
    # The selection moves on: _analysis_controls clears the committed PCA.
    _s(app, **{"analysis-spatial-scope.value": "roi",
               "roi-store.data": [10, 20, 10, 20]})
    # Simulate the stale in-flight commit (triggered before the move).
    out = _run_pca(app, 2, **{"analysis-n-pca.value": 5,
                              "analysis-standardize.value": ["yes"],
                              "gen.data": 1, "roi-store.data": [0, H, 0, W],
                              "ch-store.data": [0, C],
                              "analysis-spatial-scope.value": "full",
                              "analysis-spectral-scope.value": "full"})
    assert out[0] == "Selection changed during compute — run PCA again"
    # Over HTTP, Dash drops no_update outputs (the helper maps them to None);
    # only the status text and the GK button state were actually published.
    assert out[1] is None and out[2] is None
    assert out[3] is True  # no committed PCA -> the GK button stays disabled
    assert out[4] is None and out[5] is None and out[6] is None


@needs_engine
def test_gk_callback_registered_inputs(app):
    # Audit must-fix #1 (round 2): serve the GK callback the way Dash does
    # (HTTP): the registered State list must feed every one of _run_gk's
    # parameters — a raw call passes `std` by hand and would hide a missing
    # registration (TypeError 500 in the browser).
    _s(app)  # back to the full selection (clears whatever precedes)
    (status, *_rest) = _run_pca(
        app, 1, **{"analysis-n-pca.value": 5, "analysis-standardize.value": ["yes"],
                   "gen.data": 1, "roi-store.data": [0, H, 0, W], "ch-store.data": [0, C],
                   "analysis-spatial-scope.value": "full",
                   "analysis-spectral-scope.value": "full"})
    assert status.startswith("PCA: 20 components computed, 5 retained")
    out = _http_callback(app, _key(app, "analysis-gk-status",
                                   **{"analysis-input-summary": 1,
                                      "analysis-pca-status": 1}),
                         {"analysis-run-gk.n_clicks": 1}, dict(CONTROLS),
                         "analysis-run-gk.n_clicks")
    status, _labels, cards = out
    assert status.startswith("GK: K=4, m=2.3")
    assert len(cards) == 4


@needs_engine
def test_gk_late_params_rejected(app, monkeypatch):
    # Audit must-fix #2 (round 2): changing K while a GK job runs makes S
    # re-fire (advancing controls_rev); the late K=2 result must be rejected
    # instead of published, and a rerun with the current controls commits.
    _s(app, **{"analysis-spatial-scope.value": "roi",
               "roi-store.data": [10, 20, 10, 20]})
    (status, *_rest) = _run_pca(
        app, 1, **{"analysis-n-pca.value": 3, "analysis-standardize.value": ["yes"],
                   "gen.data": 1, "roi-store.data": [10, 20, 10, 20],
                   "ch-store.data": [0, C],
                   "analysis-spatial-scope.value": "roi",
                   "analysis-spectral-scope.value": "full"})
    assert status.startswith("PCA: 20 components computed, 3 retained")
    gk = _fn(app, _key(app, "analysis-gk-status",
                       **{"analysis-input-summary": 1, "analysis-pca-status": 1}))
    real_compute = app_mod.compute_gk

    def racing_compute(*args, **kwargs):
        # user changes only K (the selection stays as it is in the browser)
        _s(app, **{"analysis-k.value": 5,
                   "analysis-spatial-scope.value": "roi",
                   "roi-store.data": [10, 20, 10, 20]})
        return real_compute(*args, **kwargs)

    monkeypatch.setattr(app_mod, "compute_gk", racing_compute)
    (status, _labels, _cards) = gk(1, 3, 3, 2.3, 200, 0, 1, [10, 20, 10, 20],
                                   [0, C], "roi", "full", ["yes"])
    assert status == "Selection or parameters changed during compute — run again"
    # The stale result was never committed: rerunning with the current
    # controls (K=5) commits cleanly.
    monkeypatch.setattr(app_mod, "compute_gk", real_compute)
    (status, _labels, _cards) = gk(2, 3, 5, 2.3, 200, 0, 1, [10, 20, 10, 20],
                                   [0, C], "roi", "full", ["yes"])
    assert status.startswith("GK: K=5")


def test_missing_extra_mounts_nothing(cube, monkeypatch):
    monkeypatch.setattr(app_mod, "clustering_available", lambda: False)
    bare = build_app(cube)
    assert not any("analysis" in k for k in bare.callback_map)
    assert "analysis-accordion" not in str(bare.layout)


# ---------------------------------------------------------------- adapter guards
def _cube(row, col, chan, value):
    arr = np.arange(4 * 5 * 6, dtype=np.float64).reshape(4, 5, 6)
    arr[row, col, chan] = value
    return arr


MASK = np.ones((4, 5), bool)


def test_adapter_rejects_bad_selection():
    arr = _cube(0, 0, 0, np.nan)
    with pytest.raises(ValueError, match="finite"):
        cl.compute_pca(arr, mask=MASK, channels=np.array([0]), n_pca=1, dataset_revision="r1")
    with pytest.raises(ValueError, match="nonnegative"):
        cl.compute_pca(_cube(0, 0, 0, -1.0), mask=MASK, channels=np.array([0]),
                       n_pca=1, dataset_revision="r1")
    zero = np.arange(4 * 5 * 6, dtype=np.float64).reshape(4, 5, 6)
    zero[0] = 0
    with pytest.raises(ValueError, match="all-zero"):
        cl.compute_pca(np.zeros((4, 5, 6)), mask=MASK, channels=np.array([0]),
                       n_pca=1, dataset_revision="r1")
    with pytest.raises(ValueError, match="at least two"):
        cl.compute_pca(zero, mask=np.zeros((4, 5), bool), channels=np.array([0]),
                       n_pca=1, dataset_revision="r1")
    # rank_bound = min(n-1, D): one channel means n_pca must stay <= 1.
    with pytest.raises(ValueError, match="n_pca <= 1"):
        cl.compute_pca(zero, mask=MASK, channels=np.array([0]), n_pca=2, dataset_revision="r1")


def test_bad_selection_error_reports_counts():
    arr = np.full((2, 2, 2), 3.0)
    arr[0, 0, 0] = -1.0
    with pytest.raises(ValueError, match="negative: 1"):
        cl.compute_pca(arr, mask=np.ones((2, 2), bool), channels=np.array([0, 1]),
                       n_pca=1, dataset_revision="r1")


@needs_engine
def test_adapter_excludes_all_zero_rows():
    # Sparse data: all-zero rows are excluded from the fit and reported.
    zero = np.arange(4 * 5 * 6, dtype=np.float64).reshape(4, 5, 6)
    zero[0] = 0
    state = cl.compute_pca(zero, mask=MASK.copy(), channels=np.array([0, 1, 2]), n_pca=1,
                           dataset_revision="r1")
    assert state.n_excluded == 5 and int(state.mask.sum()) == 15


def _pca_state(n=20, m=3, nan=False):
    scores = np.arange(n * m, dtype=np.float64).reshape(n, m)
    if nan:
        scores[0, 0] = np.nan
    model = types.SimpleNamespace(scores=scores,
                                  explained_variance_ratio=np.ones(m) / m)
    return cl.PCAState(model=model, mask=MASK, channels=np.arange(m),
                       dataset_revision="r1", standardize=True, backend="numpy")


def test_gk_requires_matching_pca_revision():
    pca = _pca_state()
    with pytest.raises(ValueError, match="An immutable PCA result revision"):
        cl.compute_gk(pca, pca_revision="", n_pca=2, k=2)
    with pytest.raises(ValueError, match="different PCA result"):
        cl.compute_gk(pca, pca_revision="r2", n_pca=2, k=2)
    with pytest.raises(ValueError, match="exceeds the computed preview"):
        cl.compute_gk(pca, pca_revision="r1", n_pca=99, k=2)


def test_budget_rejects_oversized_selection():
    data = np.arange(4 * 5 * 6, dtype=np.float64).reshape(4, 5, 6)
    with pytest.raises(ValueError, match="over the"):
        cl.compute_pca(data, mask=MASK, channels=np.arange(6), n_pca=2,
                       dataset_revision="r1", memory_budget=1024)
    with pytest.raises(ValueError, match="over the"):
        cl.compute_gk(_pca_state(), pca_revision="r1", n_pca=3, k=4, memory_budget=1024)


@needs_engine
def test_gk_runs_on_fake_scores():
    # Cheap real-engine check: fit + state properties on a hand-made PCAState.
    state = cl.compute_gk(_pca_state(), pca_revision="r1", n_pca=3, k=3, seed=1)
    assert state.params == (3, 3, 2.3, 200, 1)
    assert state.memberships.shape == (20, 3)
    assert 1 <= state.n_iter and state.objective >= 0
    assert isinstance(state.converged, bool)


def test_spatial_maps_mask_nan_scores():
    mask = np.array([[True, True, False], [True, False, True]])
    z = cl.spatial_map(np.array([1.0, 3.0, np.nan, 6.0]), mask)
    assert z.shape == mask.shape
    assert z[0, 0] == 1.0 and z[0, 1] == 3.0
    assert np.isnan(z[1, 0]) and z[1, 2] == 6.0 and np.isnan(z[0, 2])
    # 2-D (N, K) values scatter to an H, W, K array.
    z2 = cl.spatial_map(np.array([[1.0, 2.0], [3.0, 4.0], [np.nan, 5.0], [6.0, 7.0]]), mask)
    assert z2.shape == (2, 3, 2) and np.isnan(z2[1, 0, 0]) and z2[1, 2, 1] == 7.0
    memberships = np.array([[0.2, 0.8], [0.9, 0.1], [0.5, 0.4], [0.1, 0.9]])
    labels = cl.dominant_cluster_map(memberships, mask)
    assert labels[0, 0] == 2 and labels[0, 1] == 1 and labels[1, 2] == 2
    assert (labels[mask] >= 1).all() and np.isnan(labels[~mask]).all()
    with pytest.raises(ValueError, match="finite"):
        cl.dominant_cluster_map(np.array([[0.1, np.nan], [0.2, 0.3]]), mask)