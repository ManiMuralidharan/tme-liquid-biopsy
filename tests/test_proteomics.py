import numpy as np
import pandas as pd
import pytest

from tmelb.pipeline import run_sheet
from tmelb.proteomics import pathway_scores, plate_correct, protein_features, read_npq
from tmelb.synthetic import simulate_proteomics


def _latent(n=60, seed=1):
    rng = np.random.default_rng(seed)
    return {"ifng": rng.normal(size=n), "tls": rng.normal(size=n), "inflammation": rng.normal(size=n)}


def test_ipc_plate_correction_removes_shift():
    npq, lod, _ = simulate_proteomics(plate_shift=3.0, seed=2)
    raw = npq[npq.sample_type == "Sample"]
    before = raw.groupby("plate")["CXCL9"].mean().std()
    corr, used = plate_correct(npq, "ipc")
    after = corr.groupby("plate")["CXCL9"].mean().std()
    assert used == "ipc" and after < before / 4
    assert not corr["sample_type"].eq("IPC").any()


def test_detectability_drops_below_lod():
    npq, lod, _ = simulate_proteomics(seed=3)
    f, qc = protein_features(npq, lod)
    assert set(qc["dropped_undetectable"]) == {"IL2", "IL4", "IL17A"}
    assert "prot_IL2" not in f.columns and "prot_CXCL9" in f.columns


def test_scores_track_latent_signal():
    lat = _latent()
    npq, lod, _ = simulate_proteomics(latent=lat, seed=4)
    f, _ = protein_features(npq, lod)
    assert np.corrcoef(f.prot_score_ifng_axis, lat["ifng"])[0, 1] > 0.8
    assert np.corrcoef(f.prot_score_tls_bcell, lat["tls"])[0, 1] > 0.8
    assert abs(np.corrcoef(f.prot_score_ifng_axis, lat["tls"])[0, 1]) < 0.4


def test_long_format_and_aliases():
    npq, lod, _ = simulate_proteomics(seed=5, long_format=True)
    npq.loc[npq.Target == "CXCL8", "Target"] = "IL8"
    wide = read_npq(npq)
    assert "CXCL8" in wide.columns and "plate" in wide.columns
    f, qc = protein_features(npq, lod)
    assert qc["plate_correction"] == "ipc" and len(f) == 60


def test_median_method_warns():
    npq, _, _ = simulate_proteomics(ipc_per_plate=0, seed=6)
    with pytest.warns(UserWarning):
        _, used = plate_correct(npq, "auto")
    assert used == "median"


def test_score_needs_two_proteins():
    df = pd.DataFrame({"sample_id": list("abc"), "CXCL13": [1.0, 2, 3]})
    s = pathway_scores(df)
    assert s["prot_score_tls_bcell"].isna().all()


def test_run_sheet_merges_proteins(tmp_path):
    npq, lod, sids = simulate_proteomics(n_samples=3, n_plates=1, seed=7)
    sheet = pd.DataFrame({"sample_id": sids, "patient_id": ["P1", "P2", "P3"]})
    out = run_sheet(sheet, proteomics=npq, protein_lod=lod, out_dir=tmp_path)
    assert "prot_score_ifng_axis" in out.columns and len(out) == 3
    assert (tmp_path / "protein_qc.json").exists()
