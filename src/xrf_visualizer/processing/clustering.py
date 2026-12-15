"""Optional PCA / fuzzy-GK analysis bridge to the xrf-fgk extra.

Pure numpy functions, no Dash import and no import-time xrf_fgk load: the
base install must start (and stay usable) without the optional engine.
Results are frozen dataclasses kept server-side by the UI layer, which also
owns sessions, revisions and stale-result rejection (see ui/results.py).
"""
from dataclasses import dataclass
from importlib.util import find_spec
import numpy as np

# Admission limit applied BEFORE the selected NxD float64 copy. The peak of a
# dense PCA pass is roughly X (N*D) + scores (N*M) + the SVD workspace (N*M):
# 8*n*(d + 2*m) bytes; GK then adds memberships (N*K) and per-cluster
# covariances (K*n_pca**2).
CLUSTERING_MEMORY_BUDGET = 2 * 1024**3


def clustering_available():
    """Discovery only; loading the UI must not import the optional engine."""
    return find_spec("xrf_fgk") is not None


def _engine():
    try:
        import xrf_fgk
    except ModuleNotFoundError as exc:
        if exc.name == "xrf_fgk":
            raise RuntimeError(
                "Install the optional engine: pip install 'xrf-visualizer[clustering]'") from exc
        raise  # A broken installation is not an absent optional feature.
    return xrf_fgk


def _integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


@dataclass(frozen=True)
class PCAState:
    """One bounded PCA preview (M computed components) over a selection.

    The viewer's integer dataset revision is kept by the UI layer (F11
    commit check); this state carries only the provenance stamp.
    """

    model: object          # xrf_fgk.PCAResult (numpy backend)
    mask: np.ndarray       # (H, W) boolean analysis mask used (ROI + validity)
    channels: np.ndarray   # selected original channel indices (increasing)
    dataset_revision: str  # immutable provenance stamp for display
    standardize: bool
    backend: str
    n_excluded: int = 0    # all-zero spectra excluded from the fit (sparse data)

    @property
    def scores(self):
        return self.model.scores

    @property
    def n_computed(self):
        return self.scores.shape[1]

    @property
    def explained_variance_ratio(self):
        # Real API (xrf-fgk 0.1.0): attribute without trailing underscore,
        # relative to the total variance of the selected matrix.
        return np.asarray(self.model.explained_variance_ratio, dtype=np.float64)


@dataclass(frozen=True)
class ClusteringState:
    """GK fit over the first n_pca scores of one specific PCAState."""

    model: object          # xrf_fgk.GKResult (memberships, converged, n_iter, ...)
    pca_revision: str      # dataset_revision stamp of the PCAState used
    n_pca: int
    k: int
    m: float
    max_iter: int
    seed: int

    @property
    def params(self):
        return (self.n_pca, self.k, self.m, self.max_iter, self.seed)

    @property
    def memberships(self):
        return self.model.memberships

    @property
    def converged(self):
        return bool(self.model.converged)

    @property
    def n_iter(self):
        return int(self.model.n_iter)

    @property
    def objective(self):
        return float(np.asarray(self.model.objective_history)[-1])


def compute_pca(cube, *, mask, channels, n_pca, dataset_revision,
                standardize=True, backend="numpy", preview_components=20,
                memory_budget=CLUSTERING_MEMORY_BUDGET):
    """Compute a bounded PC preview; GK runs later on the retained scores.

    ``mask`` (H, W) includes the committed ROI + acquisition/validity mask;
    ``channels`` are original ordered channel indices. No zoom or display
    transform may be applied. The memory budget is enforced before the
    selected NxD copy; this is dense PCA.
    """
    cube = np.asarray(cube)
    mask = np.asarray(mask)
    channels = np.asarray(channels)
    if cube.ndim != 3 or cube.dtype.kind not in "iuf":
        raise ValueError("Expected a real numeric H,W,D cube")
    if mask.dtype != bool or mask.shape != cube.shape[:2]:
        raise ValueError("Expected an H,W boolean analysis mask")
    if channels.ndim != 1 or channels.dtype.kind not in "iu" or not len(channels):
        raise ValueError("Expected a non-empty integer channel vector")
    if (channels >= cube.shape[2]).any() or (channels < 0).any() or np.any(channels[1:] <= channels[:-1]):
        raise ValueError("Channel indices must be unique, increasing and in bounds")
    if not isinstance(dataset_revision, str) or not dataset_revision:
        raise ValueError("An immutable dataset revision is required")
    n_pca = _integer(n_pca, "n_pca")
    preview_components = _integer(preview_components, "preview_components")
    n = int(mask.sum())
    rank_bound = min(n - 1, len(channels))
    if n < 2 or n_pca > rank_bound:
        raise ValueError(f"Require at least two selected pixels and n_pca <= {rank_bound}")
    m = min(max(n_pca, preview_components), rank_bound)
    peak = 8 * n * (len(channels) + 2 * m)
    if peak > memory_budget:
        raise ValueError(
            f"selection needs ~{peak / 1024**3:.1f} GiB, over the "
            f"{memory_budget / 1024**3:.0f} GiB budget — shrink the ROI or interval")
    # One selected N,D matrix, rather than first copying every original channel.
    rows = np.flatnonzero(mask.ravel(order="C"))
    X = cube.reshape(-1, cube.shape[-1])[np.ix_(rows, channels)]
    n_bad = int(np.count_nonzero(~np.isfinite(X)))
    n_neg = int(np.count_nonzero(X < 0))
    if n_bad or n_neg:
        raise ValueError(
            "Selected spectra must be finite and nonnegative "
            f"(non-finite: {n_bad}, negative: {n_neg}) — fix the data "
            "(background subtraction or empty pixels can produce these).")
    # Sparse XRF: a pixel with zero counts in the selected interval carries no
    # information for it — exclude it (and report) instead of aborting the run.
    keep = X.any(axis=1)
    n_excluded = int((~keep).sum())
    if n_excluded:
        mask = mask.copy()
        mask.ravel(order="C")[rows[~keep]] = False
        X = X[keep]
    n = int(mask.sum())
    rank_bound = min(n - 1, len(channels))
    if n < 2 or n_pca > rank_bound:
        raise ValueError(
            f"only {n} nonzero spectra remain after excluding {n_excluded} all-zero "
            f"ones — require at least two and n_pca <= {rank_bound} "
            "(shrink the ROI/interval)")
    m = min(m, rank_bound)
    model = _engine().fit_pca(X, n_components=m, standardize=standardize, backend=backend)
    return PCAState(model, mask.copy(), channels.copy(),
                    dataset_revision, bool(standardize), backend, n_excluded)


def compute_gk(pca, *, pca_revision, n_pca, k, m=2.3, max_iter=200,
               seed=0, tol=1e-6, reg_covar=1e-6,
               memory_budget=CLUSTERING_MEMORY_BUDGET):
    """Fit GK on the first ``n_pca`` cached scores. No cube reads, no re-PCA."""
    n_pca = _integer(n_pca, "n_pca")
    k = _integer(k, "k", 2)
    if not isinstance(pca_revision, str) or not pca_revision:
        raise ValueError("An immutable PCA result revision is required")
    if pca_revision != pca.dataset_revision:
        raise ValueError("The GK parameters belong to a different PCA result — run PCA again")
    if n_pca > pca.n_computed:
        raise ValueError("N_pca exceeds the computed preview — run PCA again")
    n = int(pca.model.scores.shape[0])
    if k > n:
        raise ValueError("K exceeds the number of selected spectra")
    if isinstance(m, (bool, np.bool_)) or not np.isfinite(float(m)) or float(m) <= 1:
        raise ValueError("m must be a finite number > 1")
    max_iter = _integer(max_iter, "max_iter")
    seed = _integer(seed, "seed", 0)
    peak = 8 * n * (n_pca + k) + 8 * k * n_pca * n_pca
    if peak > memory_budget:
        raise ValueError(
            f"clustering needs ~{peak / 1024**3:.1f} GiB, over the "
            f"{memory_budget / 1024**3:.0f} GiB budget — shrink the ROI or interval")
    model = _engine().fit_gk(pca.model.scores[:, :n_pca], n_clusters=k, m=float(m),
                             max_iter=max_iter, seed=seed, tol=tol,
                             reg_covar=reg_covar, backend=pca.backend)
    return ClusteringState(model, pca_revision, n_pca, k,
                           float(m), max_iter, seed)


def spatial_map(values, mask):
    """Scatter N or N,C values into full H,W[,C], keeping excluded pixels NaN."""
    values, mask = np.asarray(values), np.asarray(mask)
    if mask.ndim != 2 or mask.dtype != bool:
        raise ValueError("Expected a 2D boolean mask")
    if values.ndim not in (1, 2) or values.shape[0] != int(mask.sum()):
        raise ValueError("Values must have one row per selected pixel")
    out = np.full(mask.shape + values.shape[1:], np.nan)
    out[mask] = values
    return out


def dominant_cluster_map(memberships, mask):
    """One-based cluster IDs (argmax + 1) for display; NaN outside the mask."""
    u = np.asarray(memberships)
    if u.ndim != 2 or u.shape[1] < 2 or not np.isfinite(u).all():
        raise ValueError("Expected finite N,K memberships with K >= 2")
    return spatial_map(np.argmax(u, axis=1) + 1, mask)