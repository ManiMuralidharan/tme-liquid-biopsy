# Changelog

## 0.2.0 (2026-12-06)
- New plasma protein module (`tmelb.proteomics`) for NULISA, Olink or similar NPQ data: wide or long input, plate correction with inter-plate controls (median fallback with a warning), LOD-based detectability filter, immune pathway scores (IFN-gamma axis, cytotoxic, TLS/B-cell, myeloid inflammation, immunosuppressive).
- `tmelb run` gains `--proteomics`, `--protein-lod`, `--plate-method` and `--min-detect`; protein features are merged into `blood_features.csv` and QC goes to `protein_qc.json`.
- `simulate_proteomics` for tests and demos; the demo now includes proteins.

## 0.1.0 (2026-12-04)
- First release: fragmentomics, copy number, tumour-informed ctDNA, methylation deconvolution.
