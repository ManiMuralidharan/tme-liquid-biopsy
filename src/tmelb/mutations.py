"""Tumour-informed ctDNA detection from targeted sequencing of known tumour variants."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

VAF_COLS = ["variant_id", "alt_reads", "depth"]


def read_vaf(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep=None, engine="python")
    miss = set(VAF_COLS) - set(df.columns)
    if miss:
        raise ValueError(f"Variant table needs columns {VAF_COLS}; missing {sorted(miss)}")
    return df


def detect_ctdna(vaf: pd.DataFrame, background_error: float = 1e-4, alpha: float = 0.01) -> dict:
    """Pool alternate reads across a patient's tumour variants and test against background error.

    Tracking many clonal variants at once is what gives tumour-informed assays their
    sensitivity. ctDNA fraction is estimated as 2 x pooled VAF (clonal heterozygous
    variants in diploid regions), with an exact binomial 95% interval.
    """
    v = vaf[vaf["depth"] > 0]
    if v.empty:
        raise ValueError("No variants with read depth > 0")
    alt = int(v["alt_reads"].sum()); depth = int(v["depth"].sum())
    p_val = float(stats.binomtest(alt, depth, background_error, alternative="greater").pvalue)
    ci = stats.binomtest(alt, depth).proportion_ci(confidence_level=0.95, method="exact")
    est = max(0.0, 2 * (alt / depth - background_error))
    return {"n_variants": int(len(v)), "variants_with_alt": int((v["alt_reads"] > 0).sum()),
            "pooled_alt_reads": alt, "pooled_depth": depth, "pooled_vaf": alt / depth,
            "ctdna_fraction": min(est, 1.0), "ctdna_fraction_ci_low": max(0.0, 2 * (ci.low - background_error)),
            "ctdna_fraction_ci_high": min(1.0, 2 * ci.high), "detection_p": p_val, "ctdna_detected": p_val < alpha}
