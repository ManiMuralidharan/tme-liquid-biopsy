"""Blood proteomics (NULISA / PEA-style NPQ data): QC, detectability and immune pathway scores.

Proximity-based immunoassays read out many proteins by sequencing barcoded reporter DNA and
report log2-scale normalised values (NULISA calls them NPQ). Two technical issues matter
before biology: plate-to-plate drift (corrected with inter-plate control samples run on every
plate) and proteins below the limit of detection (LOD) in most samples (uninformative noise).

Proteins complement cfDNA: ctDNA says how much tumour DNA is circulating, while cytokines and
chemokines report what the immune system is doing now. The pathway sets below are starting
points chosen to mirror tissue features measured by tme-3d-histology (e.g. CXCL9/10/11 for an
interferon-gamma-driven, T-cell-inflamed tumour; CXCL13/CCL19/CCL21 for tertiary lymphoid
structures). Edit them for your panel and question.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

PATHWAY_SETS: dict[str, list[str]] = {
    "ifng_axis": ["IFNG", "CXCL9", "CXCL10", "CXCL11"],
    "cytotoxic": ["GZMA", "GZMB", "PRF1", "GNLY", "FASLG"],
    "tls_bcell": ["CXCL13", "CCL19", "CCL21", "LTA", "CXCL12"],
    "myeloid_inflammation": ["IL6", "IL1B", "TNF", "CXCL8", "CCL2", "IL1RN"],
    "immunosuppressive": ["IL10", "TGFB1", "CD274", "VEGFA", "CSF1"],
}
ALIASES = {"IL8": "CXCL8", "PD-L1": "CD274", "PDL1": "CD274", "IP-10": "CXCL10", "IP10": "CXCL10",
           "MIG": "CXCL9", "I-TAC": "CXCL11", "ITAC": "CXCL11", "BLC": "CXCL13", "MCP1": "CCL2",
           "MCP-1": "CCL2", "TNFA": "TNF", "TNF-A": "TNF", "IFN-G": "IFNG", "IFNGAMMA": "IFNG"}
CONTROL_TYPES = {"ipc", "nc", "sc", "control", "inter-plate control", "negative control", "sample control"}
META = {"sample_id", "plate", "sample_type"}


def _canon(name: str) -> str:
    n = str(name).strip().upper()
    return ALIASES.get(n, n)


def read_npq(path_or_df) -> pd.DataFrame:
    """Read protein data in wide (one row per sample, one column per protein) or long format
    (sample_id, target, npq[, plate, sample_type]; e.g. a NULISA export). Column names are
    matched case-insensitively; protein names are upper-cased and common aliases unified
    (IL8 -> CXCL8, IP-10 -> CXCL10, ...). Returns a wide table."""
    df = pd.read_csv(path_or_df, sep=None, engine="python") if isinstance(path_or_df, str) else path_or_df.copy()
    lower = {c: c.strip().lower() for c in df.columns}
    df = df.rename(columns=lower)
    for a, b in [("samplename", "sample_id"), ("sample", "sample_id"), ("sampleid", "sample_id"),
                 ("platename", "plate"), ("plateid", "plate"), ("sampletype", "sample_type")]:
        if a in df.columns and b not in df.columns:
            df = df.rename(columns={a: b})
    if "sample_id" not in df.columns:
        raise ValueError("Protein table needs a sample_id column")
    if {"target", "npq"} <= set(df.columns):                          # long format
        keys = ["sample_id"] + [c for c in ("plate", "sample_type") if c in df.columns]
        df["target"] = df["target"].map(_canon)
        wide = df.pivot_table(index=keys, columns="target", values="npq", aggfunc="mean").reset_index()
        wide.columns.name = None
        return wide
    prot = [c for c in df.columns if c not in META]
    df = df.rename(columns={c: _canon(c) for c in prot})
    return df


def plate_correct(df: pd.DataFrame, method: str = "auto") -> tuple[pd.DataFrame, str]:
    """Remove plate-to-plate shifts.

    method "ipc": subtract, per plate and protein, how far that plate's inter-plate control
    (IPC) samples sit from the IPC median across plates. Valid even when biology is unevenly
    spread across plates. "median": centre each plate's samples on the overall median; only
    valid when samples were randomised across plates (otherwise it removes real differences).
    "auto" uses IPC if present, else median (with a warning), "none" skips.
    Control rows are dropped from the output.
    """
    prot = [c for c in df.columns if c not in META]
    out = df.copy()
    is_ctrl = out["sample_type"].astype(str).str.lower().isin(CONTROL_TYPES) if "sample_type" in out else pd.Series(False, index=out.index)
    if "plate" not in out.columns or out["plate"].nunique() < 2 or method == "none":
        return out[~is_ctrl].reset_index(drop=True), "none"
    ipc = out["sample_type"].astype(str).str.lower().isin({"ipc", "inter-plate control"}) if "sample_type" in out else pd.Series(False, index=out.index)
    if method == "auto":
        method = "ipc" if ipc.groupby(out["plate"]).any().all() else "median"
    if method == "ipc":
        if not ipc.groupby(out["plate"]).any().all():
            raise ValueError("IPC correction needs inter-plate control samples on every plate")
        ref = out.loc[ipc, prot].median()
        shift = out.loc[ipc].groupby("plate")[prot].median() - ref
    elif method == "median":
        warnings.warn("Plate correction by sample medians: valid only if samples were randomised across plates")
        ref = out.loc[~is_ctrl, prot].median()
        shift = out.loc[~is_ctrl].groupby("plate")[prot].median() - ref
    else:
        raise ValueError("method must be auto, ipc, median or none")
    out[prot] = out[prot] - shift.reindex(out["plate"]).to_numpy()
    return out[~is_ctrl].reset_index(drop=True), method


def detectability(df: pd.DataFrame, lod: pd.Series | None = None) -> pd.Series:
    """Fraction of samples above each protein's LOD (same scale as the data). Without an LOD
    table every protein counts as detectable (fraction 1)."""
    prot = [c for c in df.columns if c not in META]
    if lod is None:
        return pd.Series(1.0, index=prot)
    lod = lod.rename(index=_canon)
    return pd.Series({p: float((df[p] > lod[p]).mean()) if p in lod.index else np.nan for p in prot})


def read_lod(path: str) -> pd.Series:
    """LOD table with columns target (or protein) and lod, on the same scale as the data."""
    d = pd.read_csv(path, sep=None, engine="python")
    d.columns = [c.lower() for c in d.columns]
    name = "target" if "target" in d.columns else "protein"
    return pd.Series(d["lod"].to_numpy(float), index=d[name].map(_canon))


def pathway_scores(df: pd.DataFrame, sets: dict[str, list[str]] | None = None, min_proteins: int = 2) -> pd.DataFrame:
    """Per-sample pathway score = mean z-score of the set's measured proteins (z across samples).
    Sets with fewer than `min_proteins` measured proteins are skipped (reported as NaN)."""
    sets = sets or PATHWAY_SETS
    prot = [c for c in df.columns if c not in META]
    z = (df[prot] - df[prot].mean()) / df[prot].std(ddof=0).replace(0, np.nan)
    out = pd.DataFrame({"sample_id": df["sample_id"]})
    for name, members in sets.items():
        have = [p for p in map(_canon, members) if p in z.columns]
        out[f"prot_score_{name}"] = z[have].mean(axis=1) if len(have) >= min_proteins else np.nan
        out.attrs[f"members_{name}"] = have
    return out


def protein_features(npq, lod: pd.Series | None = None, min_detect: float = 0.5, plate_method: str = "auto",
                     sets: dict[str, list[str]] | None = None) -> tuple[pd.DataFrame, dict]:
    """Full protein workflow: read -> plate correction -> detectability filter -> pathway scores.

    Returns (features, qc): features has one row per biological sample with prot_<PROTEIN>
    columns for detectable proteins and prot_score_<pathway> columns; qc records the plate
    method and which proteins were dropped as undetectable.
    """
    df = read_npq(npq)
    df, used = plate_correct(df, plate_method)
    det = detectability(df, lod)
    keep = det.index[det.fillna(1.0) >= min_detect].tolist()
    dropped = sorted(set(det.index) - set(keep))
    base = df[["sample_id"] + keep]
    scores = pathway_scores(base, sets)
    feats = base.rename(columns={p: f"prot_{p}" for p in keep}).merge(scores, on="sample_id")
    if feats["sample_id"].duplicated().any():
        raise ValueError("Duplicate sample_id in protein data (after removing controls)")
    qc = {"plate_correction": used, "n_proteins_measured": len(det), "n_proteins_detectable": len(keep),
          "dropped_undetectable": dropped,
          "pathway_members": {k.replace("members_", ""): v for k, v in scores.attrs.items()}}
    return feats, qc
