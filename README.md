# HammettML-OP

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25403881.svg)](https://doi.org/10.5281/zenodo.25403881)

Data and code for *Auditing an embedded Hammett constraint in QSPR models of
organophosphorus hydrolysis: three diagnostics, a data-derived scale, and a
descriptor-permutation control*.

Every release is archived at Zenodo. The DOI above,
[10.5281/zenodo.25403881](https://doi.org/10.5281/zenodo.25403881), always
resolves to the latest version; each release also has a DOI of its own, listed
on the Zenodo record.

The paper audits whether a Hammett relationship written into a machine-learning
model of organophosphorus hydrolysis actually constrains it. Three diagnostics
(an initialization sweep, a profiled loss, an ablation) are calibrated against
the between-source scatter of the compiled kinetic data, and a
descriptor-permutation control asks whether any ablation is reading the
substituent constants or only the column they sit in.

## Data

| File | Contents |
|---|---|
| `recollect/recollected_v5.csv` | Recompiled hydrolysis records, 132 rows: 117 retrieved kinetic records for 46 compounds plus 15 documented unsuccessful retrievals. Rate constants in d<sup>-1</sup>. |
| `pkg/bakboyeon1_ml_package/data/master_dataset_FINAL.csv` | The 73 compounds, with the original compiled target, substituent constants and WHO acute hazard class. |
| `smiles_73.csv` | Structures of the 73 compounds as SMILES, with CAS number, PubChem CID and the source each structure was recovered from. |
| `gfn2_descriptors_73.csv` | GFN2-xTB descriptors, single lowest-energy conformer. |
| `ph_canonical.csv` | Per-compound outcome of the five rate-law gates described in the Methods. |

## Analysis

| Script | Produces | Used for |
|---|---|---|
| `canon.py` | `canon_fits.json`, `ph_canonical.csv` | pH-resolved rate-law fits and gate outcomes |
| `diag5.py`, `refit_log.py` | `kB_fits.json`, `kB_fits_log.json` | Pooled basic rate constants |
| `ai2.py` | `ai2_hier.json` | Hierarchical between-source scatter, tau |
| `floor_src.py` | `floor_by_source.json` | Per-compound source disagreement |
| `grid2x2.py`, `grid_ctrl.py` | `grid2x2.json`, `grid_ctrl.json` | Cascade sweep, profile and ablation |
| `curves.py` | `curves.json` | Sweep and profile curves, linear specifications |
| `g31.py`, `g31b.py`, `g31c.py` | `g31*.json` | Coupling isolated from architecture |
| `g32b.py`, `seeds_abl.py` | `g32b.json`, `seeds_abl.json` | Descriptor-permutation control, original target |
| `seeds_abl_re.py` | `seeds_abl_re.json` | Descriptor-permutation control, recompiled target |
| `seeds_abl_inputs.py` | `seeds_abl_inputs.json` | Cascade control with the substituent-constant columns deleted from the inputs, and those columns permuted at a fixed initialization |
| `sr_real.py`, `sr_post.py` | `sr_real.json` | Symbolic regression and its sign/dominance analysis |
| `conf_sens.py`, `conf_boot.py` | `conf_sens.json`, `conf_boot.json` | Conformer sensitivity, conformal intervals |

`conf_sens.py` takes its output path as the second command-line argument.

## Figures

`fig1_final.py`, `fig2_final.py`, `fig3_final.py`, `fig4_cov.py` and
`figS1_final.py` regenerate Figures 1 to 4 and Figure S1 from the files above.
Run them from the repository root; all paths are relative to it. Each writes a
PNG at 600 dpi for a 171 mm column width and a vector PDF. `toc.py` writes the
graphical abstract at 8 by 4 cm.

`make_tiff.py` is a post-processing step, not part of the analysis. It takes the
figures the scripts above produce and rewrites them as the artwork the journal
asks for: TIFF, RGB with any transparency composited onto white, and the
resolution tagged for a 175 mm printed width. No pixel is resampled, so the
converted files carry the same image data as the PNGs.

## Installation

Python 3.11 or later. From a clone of the repository:

```
pip install -r requirements.txt
```

`requirements-lock.txt` pins the exact versions under which the deposited
results were reproduced byte for byte (Python 3.13, CPU); install from it
instead if a newer release of a dependency changes a number. There is nothing to
build: the scripts are run from the repository root.

## Reproducing

```
python seeds_abl.py        # descriptor-permutation control, original target
python seeds_abl_re.py     # the same on the recompiled target
python fig1_final.py       # Figure 1 from the files the two scripts write
```

The repository is self-contained. `pkg/run/ml/results/` holds the model inputs
the diagnostics read, so a fresh clone runs without any file from outside it.

The result files here are the ones the manuscript reports, so the figures can be
regenerated without rerunning the fits. The cascade network takes roughly a
minute per seed on CPU; `seeds_abl.py` and `seeds_abl_re.py` run twenty-four
seeds each and take a few minutes in total.

Every script was rerun in a copy holding only the deposited files, and each
output was compared with the deposited one.

- Byte for byte: `canon_fits.json`, `ph_canonical.csv`, `kB_fits.json`,
  `kB_fits_log.json`, `floor_by_source.json`, `grid2x2.json`, `grid_ctrl.json`,
  `curves.json`, `g31.json`, `g31b.json`, `g31c.json`, `g32b.json`,
  `seeds_abl.json`, `seeds_abl_re.json`, `seeds_abl_inputs.json`,
  `conf_boot.json` and `sr_real.json`.
- To floating-point tolerance: `ai2_hier.json` (Markov chain Monte Carlo; every
  stored value within 1e-6) and `conf_sens.json` (within 1e-11).
- Pixel for pixel: Figures 1 to 4, Figure S1 and the graphical abstract.

`conf_sens.py` takes its input and output as arguments:
`python conf_sens.py smiles_73.csv conf_sens.json`. `gfn2_descriptors_73.csv` is
deposited as data and has no generating script here.

Several scripts reuse the setup of an earlier one by executing its source up to
a named marker line (for example `g31.py` up to `TARG = {`). The marker strings
are part of the code path; keep them intact if you reformat.

## Code style

The code is formatted with [black](https://github.com/psf/black); the
configuration is in `pyproject.toml`, and `black --check .` passes.

## Questions and problems

Please open an issue at
<https://github.com/bisu9082/HammettML-OP/issues>.

## Citing

Cite the Zenodo record: Kang K (2026) HammettML-OP: recompiled organophosphorus
hydrolysis dataset, diagnostics and descriptor-permutation code. Zenodo.
https://doi.org/10.5281/zenodo.25403881

## Licence

Code (`*.py`) is released under the MIT licence, see `LICENSE`. Data and result
files (`*.csv`, `*.json`, `*.npy`, figures) are released under CC BY 4.0, see
`LICENSE-DATA`.
