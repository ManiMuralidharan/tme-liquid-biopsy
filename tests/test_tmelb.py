import numpy as np
import pandas as pd
import pytest

from tmelb.cnv import estimate_tumor_fraction, gc_correct, log2_ratio, segment
from tmelb.fragmentomics import binned_short_long, length_profile, length_summary, zscore_vs_reference
from tmelb.methylation import deconvolve, group_fractions
from tmelb.mutations import detect_ctdna
from tmelb.pipeline import run_sheet, sample_features
from tmelb.synthetic import simulate_bins, simulate_fragments, simulate_methylation, simulate_vaf


@pytest.fixture(scope="module")
def normals():
    return [simulate_bins(0.0, seed=100 + i) for i in range(8)]


# ---- copy number -----------------------------------------------------------------
@pytest.mark.parametrize("tf", [0.05, 0.1, 0.2, 0.4])
@pytest.mark.parametrize("seed", [1, 2])
def test_tumor_fraction_recovered(normals, tf, seed):
    seg = segment(log2_ratio(simulate_bins(tf, seed=seed), normals))
    r = estimate_tumor_fraction(seg)
    assert r["cnv_detected"]
    assert abs(r["tumor_fraction"] - tf) <= max(0.025, 0.15 * tf)


@pytest.mark.parametrize("seed", range(1, 11))
def test_no_false_cnv_in_healthy(normals, seed):
    r = estimate_tumor_fraction(segment(log2_ratio(simulate_bins(0.0, seed=seed), normals)))
    assert not r["cnv_detected"] and r["tumor_fraction"] == 0


def test_gc_correction_removes_bias():
    b = simulate_bins(0.0, gc_bias=3.0, seed=4)
    raw_r = np.corrcoef(b["gc"], b["count"])[0, 1]
    cor_r = np.corrcoef(b["gc"], gc_correct(b["count"], b["gc"]))[0, 1]
    assert raw_r > 0.5 and abs(cor_r) < 0.1


def test_segmentation_finds_breakpoint(normals):
    seg = segment(log2_ratio(simulate_bins(0.3, events=[("5", 40, 99, 1)], seed=5), normals))
    s5 = seg[seg["chrom"] == "5"]
    assert len(s5) == 2
    assert abs(s5.iloc[1]["start"] - 40_000_000) <= 3_000_000
    assert s5.iloc[1]["log2"] < -0.1


# ---- mutations -------------------------------------------------------------------
def test_ctdna_detected_and_quantified():
    r = detect_ctdna(simulate_vaf(0.02, seed=1))
    assert r["ctdna_detected"] and abs(r["ctdna_fraction"] - 0.02) < 0.006
    assert r["ctdna_fraction_ci_low"] <= 0.02 <= r["ctdna_fraction_ci_high"]


def test_no_ctdna_not_detected():
    hits = [detect_ctdna(simulate_vaf(0.0, seed=s))["ctdna_detected"] for s in range(20)]
    assert sum(hits) <= 1                      # alpha = 0.01: rare false positives at most


def test_vaf_input_validation():
    with pytest.raises(ValueError):
        detect_ctdna(pd.DataFrame({"variant_id": ["a"], "alt_reads": [0], "depth": [0]}))


# ---- fragmentomics ---------------------------------------------------------------
def test_short_fragments_rise_with_ctdna():
    s0 = length_summary(simulate_fragments(0.0, seed=1)["length"])
    s3 = length_summary(simulate_fragments(0.3, seed=1)["length"])
    assert 160 <= s0["mode_length"] <= 175
    assert s3["frac_short_100_150"] > s0["frac_short_100_150"] + 0.1
    assert s3["median_length"] < s0["median_length"]


def test_length_profile_and_bins():
    f = simulate_fragments(0.1, n=20000, seed=2)
    prof = length_profile(f["length"])
    assert abs(prof["fraction"].sum() - 1) < 1e-9
    bins = binned_short_long(f, bin_size=20_000_000)
    assert {"n_short", "n_long", "short_long_ratio"} <= set(bins.columns)
    refs = [binned_short_long(simulate_fragments(0.0, n=20000, seed=10 + i), 20_000_000) for i in range(5)]
    z = zscore_vs_reference(bins, refs)
    assert z["z"].mean() > 1                  # tumour sample: more short fragments than healthy references


# ---- methylation -----------------------------------------------------------------
def test_deconvolution_recovers_mixture():
    true = {"t_cell": .15, "neutrophil": .4, "monocyte": .1, "fibroblast": .05, "endothelial": .1, "tumor": .2}
    atlas, beta = simulate_methylation(true, seed=3)
    fr = deconvolve(beta, atlas, n_boot=50)
    est = dict(zip(fr["cell_type"], fr["fraction"]))
    for ct, v in true.items():
        assert abs(est[ct] - v) < 0.04
    g = group_fractions(fr)
    assert abs(g["meth_immune_fraction"] - .65) < .05 and abs(g["meth_tumor_fraction"] - .2) < .04
    assert (fr["ci_low"] <= fr["fraction"]).all() and (fr["fraction"] <= fr["ci_high"]).all()


def test_deconvolution_needs_overlap():
    atlas, beta = simulate_methylation({"a": .5, "b": .5}, n_regions=10)
    with pytest.raises(ValueError):
        deconvolve(beta, atlas)


# ---- pipeline --------------------------------------------------------------------
def test_sample_features_partial_modalities(normals):
    row, _ = sample_features("s1", "p1", vaf=simulate_vaf(0.1, seed=1))
    assert row["mut_ctdna_detected"] and "cnv_tumor_fraction" not in row
    assert abs(row["tumor_burden_estimate"] - 0.1) < 0.02
    with pytest.raises(ValueError):
        sample_features("s1", "p1", bins=simulate_bins(0.1))           # no normals


def test_cli_demo(tmp_path):
    from tmelb.cli import main
    main(["demo", "--out", str(tmp_path)])
    out = pd.read_csv(tmp_path / "blood_features.csv")
    assert len(out) == 4 and {"sample_id", "patient_id", "timepoint"} <= set(out.columns)
    sheet = pd.read_csv(tmp_path / "demo_sheet.csv")
    m = out.merge(sheet[["sample_id", "true_tumor_fraction"]], on="sample_id")
    assert np.corrcoef(m["true_tumor_fraction"], m["tumor_burden_estimate"])[0, 1] > 0.98
    assert (tmp_path / "D4_baseline" / "cnv_segments.csv").exists()


def test_run_sheet_rejects_duplicates():
    with pytest.raises(ValueError):
        run_sheet(pd.DataFrame({"sample_id": ["a", "a"], "patient_id": ["p", "p"]}))
