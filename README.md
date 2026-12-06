# tme-liquid-biopsy

Blood-based readouts of the tumour and its microenvironment from cell-free DNA (cfDNA).

A blood draw can be repeated during treatment and captures DNA released from every lesion, not just the one that was biopsied. This package turns cfDNA data into one feature row per blood sample: how much tumour DNA is present, and which cell types (immune, stromal, tumour) are releasing DNA.

Part of a four-repository framework for multimodal tumour-microenvironment (TME) analysis:

| Repository | Role |
|---|---|
| [tme-3d-histology](https://github.com/ManiMuralidharan/tme-3d-histology) | Tissue architecture in 3D |
| **tme-liquid-biopsy** (this) | ctDNA tumour fraction, fragmentomics, methylation cell-of-origin |
| [tme-multiomics-fusion](https://github.com/ManiMuralidharan/tme-multiomics-fusion) | Integration of omics layers with missing modalities |
| [tme-tissue-blood-bridge](https://github.com/ManiMuralidharan/tme-tissue-blood-bridge) | Predicting tissue TME state from blood |

## Modules

| Module | Input | Output |
|---|---|---|
| **Fragmentomics** | Fragment coordinates (BED: chrom, start, end) | Median/mode length, fraction of short (100 to 150 bp) fragments, short/long ratio, 10-bp periodicity, per-bin short/long profile with z-scores against healthy references |
| **Copy number** | Read counts in fixed genomic bins with GC content, plus a panel of healthy-donor normals from the same assay | GC-corrected log2 ratios, segments, tumour fraction, fraction of genome altered |
| **Tumour-informed ctDNA** | Alt reads and depth at the patient's known tumour variants | Pooled VAF, ctDNA fraction with exact 95% CI, detection p-value against background error |
| **Methylation cell-of-origin** | cfDNA methylation (beta values per region) and a reference atlas (regions x cell types) | Cell-type fractions with bootstrap CIs, summed into immune / stromal / tumour groups |
| **Plasma proteins** (new in 0.2.0) | One cohort table of log2 NPQ values from NULISA, Olink or similar (wide or long; plate and control rows included) plus an optional LOD table | Plate-corrected protein levels for detectable proteins, and immune pathway scores: IFN-gamma axis (CXCL9/10/11), cytotoxic, TLS/B-cell (CXCL13, CCL19, CCL21), myeloid inflammation, immunosuppressive |

Samples with only some assays are fine: missing modalities leave their columns empty, so mixed-assay cohorts share one table. `tumor_burden_estimate` takes the largest tumour fraction from the assays that detected tumour DNA.

## Install

```bash
git clone https://github.com/ManiMuralidharan/tme-liquid-biopsy.git
cd tme-liquid-biopsy
pip install -e ".[dev]"
pytest -q
```

## Quick start

```bash
# Simulated 4-patient cohort (0%, 3%, 10%, 25% tumour DNA), processed end to end
tmelb demo --out demo_out

# Your cohort
tmelb run --sheet samples.csv --normals "normals/*_bins.csv" --atlas atlas.csv --out results/
```

Sample sheet (`examples/samples_template.csv`); leave a cell blank if that assay wasn't run:

```
sample_id,patient_id,timepoint,fragments,bins,vaf,methylation
P01_C1,P01,0,data/P01_C1.bed.gz,data/P01_C1_bins.csv,data/P01_C1_vaf.csv,data/P01_C1_meth.csv
P01_C3,P01,2,data/P01_C3.bed.gz,data/P01_C3_bins.csv,data/P01_C3_vaf.csv,
```

Input formats:
- **bins:** CSV/TSV with `chrom,start,end,count,gc` (e.g. 1 Mb bins from `samtools bedcov` plus GC from the reference genome).
- **vaf:** `variant_id,alt_reads,depth` for variants found in the patient's tumour.
- **methylation / atlas:** first column region id; methylation has one column per sample (or a single column), the atlas one column per cell type. Atlas cell-type names are mapped to immune / stromal / tumour groups (see `DEFAULT_GROUPS` in `methylation.py`).

### Plasma proteins

Protein panels run whole plates, so give one cohort-wide table, matched to the sheet by `sample_id`:

```bash
tmelb run --sheet samples.csv --proteomics npq.csv --protein-lod lod.csv --out results/
```

- Wide (`sample_id,plate,sample_type,CXCL9,CXCL10,...`) or long (`SampleName,Plate,SampleType,Target,NPQ`, as in a NULISA export). Names are case-insensitive and common aliases are unified (IL8 to CXCL8, IP-10 to CXCL10).
- **Plate correction:** with inter-plate controls (`sample_type` = IPC) on every plate, each plate is shifted so its controls match the cross-plate control median (`--plate-method ipc`, the default when controls exist). Without controls the fallback centres each plate on the sample median, which is valid only if samples were randomised across plates (a warning is printed). Control rows are removed afterwards.
- **Detectability:** proteins above the LOD in fewer than 50% of samples are dropped (`--min-detect`); the list goes to `protein_qc.json`.
- **Pathway scores:** mean z-score of the set's detected proteins (at least two). The sets are chosen to mirror spatial tissue features from tme-3d-histology, so they can be tested against them in tme-tissue-blood-bridge. Edit `PATHWAY_SETS` in `proteomics.py` for your panel.

Output: `blood_features.csv`, one row per sample with `sample_id`, `patient_id`, `timepoint` and all features, ready for the fusion and tissue-to-blood repositories.

## Validation status

The test suite (30 tests) runs on simulated cfDNA with known truth:
- **Copy number:** tumour fraction recovered within about ±0.02 from 5% to 70%; no false calls in 60 simulated healthy samples; detection about 95% at 5% and 100% at 8% tumour fraction (depth around 400 reads per bin)
- **Tumour-informed ctDNA:** detects and quantifies 2% ctDNA; at most one false positive in 20 healthy samples (alpha 0.01)
- **Methylation:** recovers a 6-cell-type mixture within 4 percentage points
- **Fragmentomics:** short-fragment fraction rises and median length falls with ctDNA

It has **not been validated on clinical samples**. Real data has assay-specific noise, clonal haematopoiesis variants (CHIP; filter them against matched white-blood-cell sequencing before using `vaf`), and pre-analytical variation (tube type, time to plasma processing) that should be recorded and adjusted for.

## Method notes and limitations

- **Copy number assumes a diploid genome and mostly single-copy changes.** Tumour fraction and copy number are not separately identifiable from depth alone (a 2-copy gain at half the fraction looks the same), so tumours dominated by high-level amplifications will be under-called. Allele-aware tools (e.g. ichorCNA with heterozygous SNPs) handle this better at higher depth.
- **Segmentation** is recursive binary segmentation with a t-statistic threshold, a lightweight stand-in for CBS or HMM segmentation.
- **Methylation deconvolution** is only as good as the atlas: it must contain the cell types actually present, measured on the same platform and regions.
- **The panel of normals** must come from the same library prep, sequencer and bin definitions as the samples.

## Citation

See `CITATION.cff`, or use GitHub's "Cite this repository" button.

## License

MIT
