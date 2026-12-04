"""Cell-of-origin deconvolution of cell-free DNA methylation.

Each cell type has a characteristic methylation pattern, so cfDNA methylation is a mixture
of the patterns of the cells that released it. Non-negative least squares against a
reference atlas estimates each cell type's contribution, giving a blood-based readout of
immune, stromal and tumour activity in the tumour microenvironment.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import nnls

DEFAULT_GROUPS = {
    "immune": ["t_cell", "cd8_t", "cd4_t", "treg", "b_cell", "nk", "monocyte", "macrophage", "neutrophil",
               "eosinophil", "dendritic"],
    "stromal": ["fibroblast", "endothelial", "pericyte", "adipocyte"],
    "tumor": ["tumor", "tumour", "cancer"],
}


def read_matrix(path: str) -> pd.DataFrame:
    """Rows = CpG regions (first column is the region id), columns = samples or cell types."""
    return pd.read_csv(path, sep=None, engine="python", index_col=0)


def deconvolve(beta: pd.Series, atlas: pd.DataFrame, n_boot: int = 200, seed: int = 0,
               min_regions: int = 20) -> pd.DataFrame:
    """Cell-type fractions of one cfDNA methylation profile.

    beta  : Series of methylation levels (0-1) indexed by region id
    atlas : DataFrame, regions x cell types, reference methylation levels
    Fractions are NNLS weights rescaled to sum to 1; a bootstrap over regions gives 95%
    intervals. Only regions present (non-missing) in both are used.
    """
    common = atlas.index.intersection(beta.dropna().index)
    A = atlas.loc[common].dropna()
    b = beta.loc[A.index].to_numpy(float)
    if len(A) < min_regions:
        raise ValueError(f"Only {len(A)} regions shared with the atlas (need {min_regions})")
    M = A.to_numpy(float)

    def fit(rows):
        w, _ = nnls(M[rows], b[rows])
        s = w.sum()
        return w / s if s > 0 else w

    est = fit(np.arange(len(b)))
    rng = np.random.default_rng(seed)
    boots = np.array([fit(rng.integers(0, len(b), len(b))) for _ in range(n_boot)]) if n_boot else None
    out = pd.DataFrame({"cell_type": A.columns, "fraction": est})
    if boots is not None:
        out["ci_low"] = np.percentile(boots, 2.5, axis=0)
        out["ci_high"] = np.percentile(boots, 97.5, axis=0)
    out.attrs["n_regions"] = len(A)
    return out


def group_fractions(fr: pd.DataFrame, groups: dict[str, list[str]] | None = None) -> dict:
    """Sum cell-type fractions into broad TME groups (immune / stromal / tumour / other)."""
    groups = groups or DEFAULT_GROUPS
    lookup = {ct.lower(): g for g, cts in groups.items() for ct in cts}
    totals: dict[str, float] = {g: 0.0 for g in groups}
    totals["other"] = 0.0
    for ct, f in zip(fr["cell_type"], fr["fraction"]):
        totals[lookup.get(str(ct).lower(), "other")] += float(f)
    return {f"meth_{g}_fraction": v for g, v in totals.items()}
