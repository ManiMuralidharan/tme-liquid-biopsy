"""Copy number from shallow whole-genome cfDNA sequencing, and tumour fraction from it.

Input is a table of read counts in fixed genomic bins (e.g. 1 Mb) with each bin's GC
content, for the sample and for a panel of healthy-donor normals processed the same way.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

BIN_COLS = ["chrom", "start", "end", "count", "gc"]


def read_bins(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep=None, engine="python", dtype={"chrom": str})
    miss = set(BIN_COLS) - set(df.columns)
    if miss:
        raise ValueError(f"Bin table needs columns {BIN_COLS}; missing {sorted(miss)}")
    return df[BIN_COLS]


def gc_correct(counts: np.ndarray, gc: np.ndarray, n_strata: int = 50, min_count: float = 1.0) -> np.ndarray:
    """Divide out the GC bias: expected count at each GC level is the median count of bins
    with similar GC (quantile strata), interpolated. Returns counts rescaled to the median."""
    counts = np.asarray(counts, float); gc = np.asarray(gc, float)
    ok = np.isfinite(gc) & (counts >= min_count)
    if ok.sum() < n_strata * 3:
        n_strata = max(3, ok.sum() // 3)
    edges = np.unique(np.quantile(gc[ok], np.linspace(0, 1, n_strata + 1)))
    centres, meds = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = ok & (gc >= lo) & (gc <= hi)
        if sel.sum() >= 3:
            centres.append(np.median(gc[sel])); meds.append(np.median(counts[sel]))
    centres, meds = np.asarray(centres), np.log(np.maximum(meds, 1e-9))
    deg = min(3, len(centres) - 1)
    coef = np.polyfit(centres, meds, deg)                # smooth log-count vs GC curve through the strata
    lo, hi = np.percentile(gc[ok], [0.5, 99.5])
    expected = np.exp(np.polyval(coef, np.clip(gc, lo, hi)))
    out = np.full_like(counts, np.nan)
    good = ok & (expected > 0)
    out[good] = counts[good] / expected[good]
    return out * np.nanmedian(counts[ok])


def log2_ratio(sample: pd.DataFrame, normals: list[pd.DataFrame]) -> pd.DataFrame:
    """GC-corrected log2(sample / median of normals) per bin, centred on the genome median.

    Bins that are unstable across normals (top 5% coefficient of variation) or empty are
    dropped: they are mostly repeats, centromeres and mappability artefacts.
    """
    key = ["chrom", "start", "end"]
    s = sample[BIN_COLS].copy(); s["corr"] = gc_correct(s["count"], s["gc"])
    norm_mat = []
    for n in normals:
        m = n[BIN_COLS].merge(s[key], on=key, how="right")
        norm_mat.append(gc_correct(m["count"].fillna(0), m["gc"].fillna(s["gc"])))
    nm = np.vstack(norm_mat) if norm_mat else np.ones((1, len(s)))
    nm = nm / np.nanmedian(nm, axis=1, keepdims=True)
    ref = np.nanmedian(nm, axis=0)
    cv = np.nanstd(nm, axis=0) / np.where(ref > 0, ref, np.nan)
    keep = np.isfinite(s["corr"]) & (ref > 0) & np.isfinite(cv)
    if len(normals) >= 3:
        keep &= cv <= np.nanquantile(cv[keep], 0.95)
    s["log2"] = np.log2(s["corr"] / np.nanmedian(s["corr"][keep]) / ref)
    s = s[keep].copy()
    s["log2"] -= np.median(s["log2"])
    return s[key + ["log2"]].reset_index(drop=True)


def _best_split(x: np.ndarray, min_bins: int):
    n = len(x)
    if n < 2 * min_bins:
        return None, 0.0
    cs = np.cumsum(x); tot = cs[-1]; sd = np.std(x) + 1e-9
    best_k, best_t = None, 0.0
    for k in range(min_bins, n - min_bins + 1):
        m1 = cs[k - 1] / k; m2 = (tot - cs[k - 1]) / (n - k)
        t = abs(m1 - m2) / (sd * np.sqrt(1 / k + 1 / (n - k)))
        if t > best_t:
            best_k, best_t = k, t
    return best_k, best_t


def segment(lr: pd.DataFrame, min_bins: int = 5, t_threshold: float = 5.0) -> pd.DataFrame:
    """Recursive binary segmentation of log2 ratios within each chromosome.

    A split is accepted when the two sides differ by a t-statistic above `t_threshold`
    (noise is estimated from adjacent-bin differences, which ignore real steps).
    """
    rows = []
    noise = np.median(np.abs(np.diff(lr["log2"]))) / (0.6745 * np.sqrt(2)) + 1e-9
    for chrom, d in lr.groupby("chrom", sort=False):
        x = d["log2"].to_numpy(); starts = d["start"].to_numpy(); ends = d["end"].to_numpy()
        stack = [(0, len(x))]; pieces = []
        while stack:
            a, b = stack.pop()
            seg = x[a:b]
            k, _ = _best_split(seg, min_bins)
            if k is not None:
                m1, m2 = seg[:k].mean(), seg[k:].mean()
                t = abs(m1 - m2) / (noise * np.sqrt(1 / k + 1 / (len(seg) - k)))
                if t > t_threshold:
                    stack += [(a, a + k), (a + k, b)]
                    continue
            pieces.append((a, b))
        for a, b in sorted(pieces):
            rows.append({"chrom": chrom, "start": int(starts[a]), "end": int(ends[b - 1]), "n_bins": b - a,
                         "log2": float(stats.trim_mean(x[a:b], 0.1))})   # efficient, yet robust to outlier bins
    out = pd.DataFrame(rows)
    out.attrs["noise_sd"] = float(noise)
    return out


def estimate_tumor_fraction(segments: pd.DataFrame, noise_sd: float | None = None,
                            min_abs_log2: float | None = None, max_cn: int = 6) -> dict:
    """Tumour fraction from segment log2 ratios, assuming a diploid genome.

    With tumour fraction p and tumour copy number c in a segment, the expected log2 ratio is
    log2(1 + p (c - 2) / 2). The fit searches p on a grid; each altered segment takes the
    copy number that best explains it, and the fit is scored by bin-weighted squared error
    with a prior favouring single-copy changes. Tumour fraction and copy number are not
    separately identifiable from depth alone (a 2-copy gain at p/2 looks like a 1-copy gain
    at p), so this assumption matters: tumours dominated by high-level amplifications will be
    under-called. Segments within the noise band count as copy-neutral.
    Returns tumour fraction, the fraction of the genome altered and a detection flag.
    """
    if segments.empty:
        return {"tumor_fraction": 0.0, "genome_altered_fraction": 0.0, "cnv_detected": False}
    noise = noise_sd if noise_sd is not None else segments.attrs.get("noise_sd", 0.05)
    thr = min_abs_log2 if min_abs_log2 is not None else max(0.03, 4 * noise / np.sqrt(segments["n_bins"].median()))
    altered = segments[(segments["log2"].abs() >= thr) & (segments["n_bins"] >= 5)]
    galt = altered["n_bins"].sum() / segments["n_bins"].sum()
    if altered.empty:
        return {"tumor_fraction": 0.0, "genome_altered_fraction": 0.0, "cnv_detected": False}
    y = altered["log2"].to_numpy(); w = altered["n_bins"].to_numpy(float)
    cns = np.array([c for c in range(0, max_cn + 1) if c != 2])
    best_p, best_err = 0.0, np.inf
    for p in np.arange(0.01, 1.0001, 0.005):
        exp = np.log2(np.clip(1 + p * (cns - 2) / 2, 1e-3, None))
        # prior: single-copy gains/losses are far more common than larger changes, so each extra
        # copy costs as much as a ~0.14 log2 misfit. Without it, p and copy number trade off.
        err_per = (y[:, None] - exp[None, :]) ** 2 + 0.02 * (np.abs(cns - 2) - 1)[None, :]
        err = float((w * err_per.min(axis=1)).sum())
        if err < best_err:
            best_p, best_err = float(p), err
    return {"tumor_fraction": round(best_p, 3), "genome_altered_fraction": float(galt),
            "cnv_detected": bool(galt >= 0.02)}
