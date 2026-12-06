"""Command line: tmelb run | demo."""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import pandas as pd

from .pipeline import run_sheet
from .synthetic import simulate_bins, simulate_fragments, simulate_methylation, simulate_proteomics, simulate_vaf


def _demo(out: Path) -> pd.DataFrame:
    """Write a small synthetic cohort to disk, then process it like real data."""
    data = out / "demo_data"; data.mkdir(parents=True, exist_ok=True)
    for i in range(6):
        simulate_bins(0.0, seed=100 + i).to_csv(data / f"normal_{i}_bins.csv", index=False)
    cts = {"t_cell": .2, "neutrophil": .35, "monocyte": .15, "fibroblast": .05, "endothelial": .05, "tumor": .2}
    atlas, _ = simulate_methylation(cts, seed=1)
    atlas.to_csv(data / "atlas.csv")
    rows = []
    for k, tf in enumerate([0.0, 0.03, 0.10, 0.25]):
        sid = f"D{k + 1}_baseline"
        simulate_fragments(tf, n=50_000, seed=k)[["chrom", "start", "end"]].to_csv(
            data / f"{sid}_fragments.bed", sep="\t", header=False, index=False)
        simulate_bins(tf, seed=k).to_csv(data / f"{sid}_bins.csv", index=False)
        simulate_vaf(tf, seed=k).to_csv(data / f"{sid}_vaf.csv", index=False)
        mix = dict(cts, tumor=max(tf, 1e-3))
        _, beta = simulate_methylation(mix, seed=1)
        beta.rename(sid).to_frame().to_csv(data / f"{sid}_methylation.csv")
        rows.append({"sample_id": sid, "patient_id": f"D{k + 1}", "timepoint": 0, "true_tumor_fraction": tf,
                     "fragments": str(data / f"{sid}_fragments.bed"), "bins": str(data / f"{sid}_bins.csv"),
                     "vaf": str(data / f"{sid}_vaf.csv"), "methylation": str(data / f"{sid}_methylation.csv")})
    sheet = pd.DataFrame(rows)
    sheet.to_csv(out / "demo_sheet.csv", index=False)
    npq, lod, sids = simulate_proteomics(n_samples=4, n_plates=2, seed=3,
                                         latent={"ifng": [-1.0, -0.3, 0.6, 1.5]})
    npq["sample_id"] = npq["sample_id"].replace(dict(zip(sids, sheet["sample_id"])))
    npq.to_csv(data / "proteins_npq.csv", index=False)
    lod.rename_axis("target").rename("lod").reset_index().to_csv(data / "protein_lod.csv", index=False)
    res = run_sheet(sheet, sorted(glob.glob(str(data / "normal_*_bins.csv"))), str(data / "atlas.csv"), out,
                    proteomics=str(data / "proteins_npq.csv"), protein_lod=str(data / "protein_lod.csv"))
    return res.merge(sheet[["sample_id", "true_tumor_fraction"]], on="sample_id")


def main(argv=None):
    p = argparse.ArgumentParser(prog="tmelb", description="Liquid biopsy TME features from cfDNA")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="process a sample sheet")
    r.add_argument("--sheet", required=True,
                   help="CSV: sample_id,patient_id[,timepoint,fragments,bins,vaf,methylation]")
    r.add_argument("--normals", nargs="*", default=[], help="healthy-donor bin tables (globs allowed)")
    r.add_argument("--atlas", help="methylation reference atlas (regions x cell types)")
    r.add_argument("--background-error", type=float, default=1e-4)
    r.add_argument("--proteomics", help="cohort protein table (NULISA/PEA NPQ; wide or long, with plate and control rows)")
    r.add_argument("--protein-lod", help="LOD table: target,lod (same scale as the protein data)")
    r.add_argument("--plate-method", default="auto", choices=["auto", "ipc", "median", "none"])
    r.add_argument("--min-detect", type=float, default=0.5, help="keep proteins above LOD in at least this fraction of samples")
    r.add_argument("--out", required=True)
    d = sub.add_parser("demo", help="simulate and analyse a small cohort")
    d.add_argument("--out", default="tmelb_demo")
    a = p.parse_args(argv)
    if a.cmd == "run":
        normals = sorted({f for g in a.normals for f in glob.glob(g)})
        res = run_sheet(pd.read_csv(a.sheet), normals, a.atlas, a.out, a.background_error,
                        a.proteomics, a.protein_lod, a.plate_method, a.min_detect)
        print(f"{len(res)} samples -> {Path(a.out) / 'blood_features.csv'}")
    else:
        res = _demo(Path(a.out))
        cols = ["sample_id", "true_tumor_fraction", "mut_ctdna_fraction", "mut_ctdna_detected",
                "cnv_tumor_fraction", "frag_frac_short_100_150", "meth_tumor_fraction", "prot_score_ifng_axis"]
        print(res[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
