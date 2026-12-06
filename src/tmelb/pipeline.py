"""Combine all liquid-biopsy modalities into one feature row per blood sample."""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .cnv import estimate_tumor_fraction, log2_ratio, read_bins, segment
from .fragmentomics import length_summary, read_fragments
from .methylation import deconvolve, group_fractions, read_matrix
from .mutations import detect_ctdna, read_vaf
from .proteomics import protein_features, read_lod


def _present(x) -> bool:
    return isinstance(x, str) and x.strip() != "" and x.lower() != "nan"


def sample_features(sample_id: str, patient_id: str, timepoint=None, fragments: pd.DataFrame | None = None,
                    bins: pd.DataFrame | None = None, normals: list[pd.DataFrame] | None = None,
                    vaf: pd.DataFrame | None = None, beta: pd.Series | None = None,
                    atlas: pd.DataFrame | None = None, background_error: float = 1e-4) -> tuple[dict, dict]:
    """Features for one blood draw from whichever modalities are available.

    Returns (feature_row, details) where details holds segments and per-cell-type fractions.
    Missing modalities simply produce missing columns, so samples with different assays
    can share one cohort table.
    """
    row = {"sample_id": sample_id, "patient_id": patient_id, "timepoint": timepoint}
    details: dict = {}
    if fragments is not None:
        row.update({f"frag_{k}": v for k, v in length_summary(fragments["length"]).items()})
    if bins is not None:
        if not normals:
            raise ValueError("CNV analysis needs a panel of normal bin tables (healthy donors, same assay)")
        seg = segment(log2_ratio(bins, normals))
        details["segments"] = seg
        row.update({f"cnv_{k}": v for k, v in estimate_tumor_fraction(seg).items()})
        row["cnv_noise_sd"] = seg.attrs.get("noise_sd", np.nan)
    if vaf is not None:
        row.update({f"mut_{k}": v for k, v in detect_ctdna(vaf, background_error).items()})
    if beta is not None:
        if atlas is None:
            raise ValueError("Methylation deconvolution needs a reference atlas")
        fr = deconvolve(beta, atlas)
        details["cell_types"] = fr
        row.update(group_fractions(fr))
        row.update({f"meth_ct_{ct}": f for ct, f in zip(fr["cell_type"], fr["fraction"])})
    # one consensus burden: the most sensitive assay that detected tumour DNA
    burden = [row.get("mut_ctdna_fraction") if row.get("mut_ctdna_detected") else None,
              row.get("cnv_tumor_fraction") if row.get("cnv_cnv_detected") else None]
    burden = [b for b in burden if b is not None]
    row["tumor_burden_estimate"] = float(np.max(burden)) if burden else 0.0
    return row, details


def run_sheet(sheet: pd.DataFrame, normals: list[str] | None = None, atlas: str | None = None,
              out_dir: str | Path | None = None, background_error: float = 1e-4,
              proteomics: str | pd.DataFrame | None = None, protein_lod: str | pd.Series | None = None,
              plate_method: str = "auto", min_detect: float = 0.5) -> pd.DataFrame:
    """Process a sample sheet with columns sample_id, patient_id and any of
    timepoint, fragments, bins, vaf, methylation (paths; leave blank when not measured).

    proteomics: one cohort-wide protein table (NULISA/PEA NPQ, wide or long; plates and
    inter-plate controls included), matched to the sheet by sample_id. Protein platforms run
    whole plates, so this is one file for the cohort rather than one per sample."""
    need = {"sample_id", "patient_id"}
    if not need <= set(sheet.columns):
        raise ValueError(f"Sample sheet needs columns {sorted(need)}")
    if sheet["sample_id"].duplicated().any():
        raise ValueError("Duplicate sample_id in the sample sheet")
    norm_tabs = [read_bins(p) for p in (normals or [])]
    atlas_df = read_matrix(atlas) if atlas else None
    rows = []
    for _, s in sheet.iterrows():
        get = lambda c: s[c] if c in s and _present(str(s[c])) else None
        beta = None
        if get("methylation"):
            m = read_matrix(get("methylation"))
            beta = m[s["sample_id"]] if s["sample_id"] in m.columns else m.iloc[:, 0]
        row, det = sample_features(
            str(s["sample_id"]), str(s["patient_id"]), get("timepoint"),
            read_fragments(get("fragments")) if get("fragments") else None,
            read_bins(get("bins")) if get("bins") else None, norm_tabs,
            read_vaf(get("vaf")) if get("vaf") else None, beta, atlas_df, background_error)
        rows.append(row)
        if out_dir is not None:
            d = Path(out_dir) / str(s["sample_id"]); d.mkdir(parents=True, exist_ok=True)
            if "segments" in det:
                det["segments"].to_csv(d / "cnv_segments.csv", index=False)
            if "cell_types" in det:
                det["cell_types"].to_csv(d / "methylation_cell_types.csv", index=False)
    out = pd.DataFrame(rows)
    if proteomics is not None:
        lod = read_lod(protein_lod) if isinstance(protein_lod, str) else protein_lod
        pf, qc = protein_features(proteomics, lod, min_detect, plate_method)
        missing = set(out["sample_id"]) - set(pf["sample_id"])
        if missing:
            warnings.warn(f"{len(missing)} samples have no protein data (e.g. {sorted(missing)[:3]})")
        out = out.merge(pf, on="sample_id", how="left")
        if out_dir is not None:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            (Path(out_dir) / "protein_qc.json").write_text(json.dumps(qc, indent=2))
    if out_dir is not None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        out.to_csv(Path(out_dir) / "blood_features.csv", index=False)
    return out
