"""Simulated cfDNA data with known tumour fraction, for tests and demos."""
from __future__ import annotations

import numpy as np
import pandas as pd

CHROMS = [str(c) for c in range(1, 23)]


def simulate_fragments(tumor_fraction: float, n: int = 200_000, seed: int = 0) -> pd.DataFrame:
    """Fragments from blood cells (mode ~167 bp) mixed with shorter tumour fragments (mode ~145 bp)."""
    rng = np.random.default_rng(seed)
    n_t = rng.binomial(n, tumor_fraction)
    healthy = np.concatenate([rng.normal(167, 12, n - n_t - n // 20), rng.normal(330, 25, n // 20)])
    tumour = rng.normal(145, 15, n_t)
    L = np.clip(np.round(np.concatenate([healthy, tumour])), 50, 500).astype(int)
    chrom = rng.choice(CHROMS, len(L))
    start = rng.integers(1_000_000, 100_000_000, len(L))
    return pd.DataFrame({"chrom": chrom, "start": start, "end": start + L, "length": L})


def simulate_bins(tumor_fraction: float = 0.0, events: list[tuple] | None = None, bins_per_chrom: int = 100,
                  depth: float = 400.0, gc_bias: float = 1.5, seed: int = 0) -> pd.DataFrame:
    """Read counts in 1-Mb-like bins with GC bias and tumour copy-number events.

    events: (chrom, first_bin, last_bin, tumour_copy_number); default is a set of single-copy
    gains and losses. The tumour contributes `tumor_fraction` of the DNA.
    """
    rng = np.random.default_rng(seed)
    if events is None:
        events = [("1", 50, 99, 3), ("3", 0, 60, 1), ("7", 0, 99, 3), ("8", 40, 99, 3),
                  ("13", 0, 99, 1), ("17", 0, 50, 1), ("20", 0, 99, 3)]
    rows = []
    for c in CHROMS:
        for b in range(bins_per_chrom):
            rows.append((c, b * 1_000_000, (b + 1) * 1_000_000, b))
    df = pd.DataFrame(rows, columns=["chrom", "start", "end", "bin"])
    gc_rng = np.random.default_rng(12345)   # GC content is a property of the genome: same for every sample
    df["gc"] = np.clip(gc_rng.normal(0.41, 0.04, len(df)), 0.3, 0.6)
    cn = np.full(len(df), 2.0)
    for chrom, b0, b1, c in events:
        cn[(df["chrom"] == chrom) & df["bin"].between(b0, b1)] = c
    ratio = 1 + tumor_fraction * (cn - 2) / 2
    gc_factor = np.exp(gc_bias * (df["gc"] - 0.41) * 10) / np.exp(gc_bias * 0.0)
    lam = depth * ratio * gc_factor
    df["count"] = rng.poisson(lam)
    df["true_cn"] = cn
    return df.drop(columns="bin")


def simulate_vaf(ctdna_fraction: float, n_variants: int = 30, depth: int = 3000, error: float = 1e-4,
                 seed: int = 0) -> pd.DataFrame:
    """Tumour-informed panel: clonal heterozygous variants, VAF = ctDNA fraction / 2."""
    rng = np.random.default_rng(seed)
    d = rng.poisson(depth, n_variants)
    p = ctdna_fraction / 2 + error
    return pd.DataFrame({"variant_id": [f"var{i}" for i in range(n_variants)], "alt_reads": rng.binomial(d, p),
                         "depth": d})


def simulate_methylation(fractions: dict[str, float], n_regions: int = 400, noise: float = 0.03, seed: int = 0):
    """Reference atlas (regions x cell types) and one cfDNA profile mixed in the given proportions."""
    rng = np.random.default_rng(seed)
    cts = list(fractions)
    atlas = pd.DataFrame(rng.beta(0.6, 0.6, (n_regions, len(cts))), columns=cts,
                         index=[f"cpg_region_{i}" for i in range(n_regions)])
    w = np.array([fractions[c] for c in cts]); w = w / w.sum()
    beta = pd.Series(np.clip(atlas.to_numpy() @ w + rng.normal(0, noise, n_regions), 0, 1), index=atlas.index)
    return atlas, beta


PANEL = ["IFNG", "CXCL9", "CXCL10", "CXCL11", "GZMA", "GZMB", "PRF1", "CXCL13", "CCL19", "CCL21",
         "IL6", "IL1B", "TNF", "CXCL8", "CCL2", "IL10", "TGFB1", "CD274", "VEGFA", "IL2", "IL4", "IL17A"]


def simulate_proteomics(n_samples: int = 60, n_plates: int = 3, plate_shift: float = 1.5, ipc_per_plate: int = 3,
                        latent: dict[str, np.ndarray] | None = None, undetectable=("IL2", "IL4", "IL17A"),
                        seed: int = 0, long_format: bool = False):
    """NULISA-like log2 NPQ data with plate shifts, inter-plate controls and an LOD table.

    latent: optional per-sample drivers, e.g. {"ifng": array, "tls": array, "inflammation": array},
    which raise the matching proteins. Proteins in `undetectable` sit below the LOD.
    Returns (npq_table, lod_series, sample_ids).
    """
    rng = np.random.default_rng(seed)
    latent = latent or {}
    def drv(k):
        return np.asarray(latent.get(k, np.zeros(n_samples)), float)
    base = {p: rng.uniform(8, 14) for p in PANEL}
    effects = {"ifng": ["IFNG", "CXCL9", "CXCL10", "CXCL11", "GZMA", "GZMB", "PRF1"],
               "tls": ["CXCL13", "CCL19", "CCL21"], "inflammation": ["IL6", "IL1B", "TNF", "CXCL8", "CCL2"]}
    sids = [f"S{i:03d}" for i in range(n_samples)]
    plates = np.array([f"plate{1 + i % n_plates}" for i in range(n_samples)])
    shifts = {f"plate{k + 1}": rng.normal(0, plate_shift) for k in range(n_plates)}
    rows = []
    for i, sid in enumerate(sids):
        r = {"sample_id": sid, "plate": plates[i], "sample_type": "Sample"}
        for p in PANEL:
            v = base[p] + rng.normal(0, 0.6)
            for k, members in effects.items():
                if p in members:
                    v += 1.2 * drv(k)[i]
            if p in undetectable:
                v = rng.normal(4, 0.5)
            r[p] = v + shifts[plates[i]]
        rows.append(r)
    for k in range(n_plates):
        for j in range(ipc_per_plate):
            r = {"sample_id": f"IPC_p{k + 1}_{j}", "plate": f"plate{k + 1}", "sample_type": "IPC"}
            for p in PANEL:
                r[p] = base[p] + 1.0 + rng.normal(0, 0.1) + shifts[f"plate{k + 1}"]
            rows.append(r)
    wide = pd.DataFrame(rows)
    lod = pd.Series({p: 6.0 for p in PANEL})
    if long_format:
        long = wide.melt(id_vars=["sample_id", "plate", "sample_type"], var_name="Target", value_name="NPQ")
        return long.rename(columns={"sample_id": "SampleName", "plate": "Plate", "sample_type": "SampleType"}), lod, sids
    return wide, lod, sids
