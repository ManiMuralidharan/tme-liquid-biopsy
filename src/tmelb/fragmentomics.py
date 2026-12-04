"""Cell-free DNA fragment-length features.

Tumour-derived cfDNA is on average shorter than cfDNA released by blood cells (mode
around 145 bp versus about 167 bp), so the proportion of short fragments rises with
ctDNA burden. Regional differences in the short/long ratio (DELFI-style) reflect both
copy-number changes and the chromatin of the cells releasing the DNA.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SHORT = (100, 150)
LONG = (151, 220)


def read_fragments(path: str) -> pd.DataFrame:
    """Read fragments as BED-like text (chrom, start, end[, ...]); gzip is fine.

    Lines starting with '#' are skipped. Fragment length = end - start.
    """
    df = pd.read_csv(path, sep="\t", header=None, comment="#", usecols=[0, 1, 2],
                     names=["chrom", "start", "end"], dtype={"chrom": str})
    df["length"] = df["end"] - df["start"]
    return df[df["length"] > 0]


def length_profile(lengths: np.ndarray, min_len: int = 50, max_len: int = 500) -> pd.DataFrame:
    """Fraction of fragments at each length (1-bp bins)."""
    lengths = np.asarray(lengths)
    lengths = lengths[(lengths >= min_len) & (lengths <= max_len)]
    bins = np.arange(min_len, max_len + 2)
    counts, _ = np.histogram(lengths, bins=bins)
    return pd.DataFrame({"length": bins[:-1], "count": counts,
                         "fraction": counts / max(counts.sum(), 1)})


def length_summary(lengths: np.ndarray) -> dict:
    """Genome-wide fragment-size features."""
    L = np.asarray(lengths)
    L = L[(L >= 50) & (L <= 500)]
    if L.size == 0:
        raise ValueError("No fragments between 50 and 500 bp")
    short = ((L >= SHORT[0]) & (L <= SHORT[1])).sum()
    long_ = ((L >= LONG[0]) & (L <= LONG[1])).sum()
    vals, cnt = np.unique(L, return_counts=True)
    sub = L[L < 150]
    # ~10-bp periodicity below 150 bp (nucleosome-protected DNA wrapping); amplitude of the 10-bp Fourier term
    if sub.size > 100:
        h = np.bincount(sub - 50, minlength=100).astype(float)
        h = (h - h.mean()) / (h.std() + 1e-12)
        period10 = float(np.abs(np.fft.rfft(h)[len(h) // 10]) / len(h))
    else:
        period10 = np.nan
    return {"n_fragments": int(L.size), "median_length": float(np.median(L)),
            "mode_length": int(vals[np.argmax(cnt)]), "frac_short_100_150": short / L.size,
            "short_long_ratio": short / long_ if long_ else np.nan, "periodicity_10bp": period10}


def binned_short_long(frags: pd.DataFrame, bin_size: int = 5_000_000) -> pd.DataFrame:
    """Short/long fragment ratio per genomic bin (input to DELFI-style profiles)."""
    f = frags.copy()
    f["bin_start"] = (f["start"] // bin_size) * bin_size
    f["is_short"] = f["length"].between(*SHORT)
    f["is_long"] = f["length"].between(*LONG)
    g = f.groupby(["chrom", "bin_start"], sort=False)[["is_short", "is_long"]].sum().reset_index()
    g["short_long_ratio"] = g["is_short"] / g["is_long"].replace(0, np.nan)
    return g.rename(columns={"is_short": "n_short", "is_long": "n_long"})


def zscore_vs_reference(sample_bins: pd.DataFrame, reference_bins: list[pd.DataFrame]) -> pd.DataFrame:
    """Z-score each bin's short/long ratio against healthy-donor references (same binning).

    The genome-wide mean absolute z-score is a simple, assay-specific cancer signal.
    """
    key = ["chrom", "bin_start"]
    ref = pd.concat([r[key + ["short_long_ratio"]].assign(_r=i) for i, r in enumerate(reference_bins)])
    stats = ref.groupby(key)["short_long_ratio"].agg(["mean", "std"]).reset_index()
    out = sample_bins.merge(stats, on=key, how="inner")
    out["z"] = (out["short_long_ratio"] - out["mean"]) / out["std"].replace(0, np.nan)
    return out
