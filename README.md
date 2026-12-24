# HammettML-OP

Data and code for *Embedded physical constraints in hydrolysis prediction: three
diagnostics, a data-derived scale, and a shuffle control*.

The paper audits whether a Hammett relationship written into a machine-learning
model of organophosphorus hydrolysis actually constrains it. Three diagnostics
(an initialisation sweep, a profiled loss, an ablation) are calibrated against
the between-source scatter of the compiled kinetic data, and a shuffle control
asks whether any ablation is reading the substituent constants or only the
column they sit in.

## Data

| File | Contents |
|---|---|
| `recollect/recollected_v5.csv` | Recompiled hydrolysis records, 132 rows: 117 retrieved kinetic records for 46 compounds plus 15 documented unsuccessful retrievals. Rate constants in d<sup>-1</sup>. |
| `pkg/bakboyeon1_ml_package/data/master_dataset_FINAL.csv` | The 73 compounds, with the original compiled target, substituent constants and WHO acute hazard class. |
| `gfn2_descriptors_73.csv` | GFN2-xTB descriptors, single lowest-energy conformer. |
| `ph_canonical.csv` | Per-compound outcome of the five rate-law gates of Section 2.5. |

## Analysis

| Script | Produces | Used for |
|---|---|---|
| `canon.py` | `canon_fits.json`, `ph_canonical.csv` | pH-resolved rate-law fits and gate outcomes |
| `diag5.py`, `refit_log.py` | `kB_fits.json`, `kB_fits_log.json` | Pooled basic rate constants |
| `ai2.py` | `ai2_hier.json` | Hierarchical between-source scatter, tau |
| `floor_src.py` | `floor_by_source.json` | Per-compound source disagreement |
| `grid2x2.py`, `grid_ctrl.py` | `grid2x2.json` | Cascade sweep, profile and ablation |
| `curves.py` | `curves.json` | Sweep and profile curves, linear specifications |
| `g31.py`, `g31b.py`, `g31c.py` | `g31*.json` | Coupling isolated from architecture |
| `g32b.py`, `seeds_abl.py` | `g32b.json`, `seeds_abl.json` | Shuffle control, original target |
| `seeds_abl_re.py` | `seeds_abl_re.json` | Shuffle control, recompiled target |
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

## Reproducing

```
pip install -r requirements.txt
python fig1_final.py
```

The repository is self-contained. `pkg/run/ml/results/` holds the model inputs
the diagnostics read, so a fresh clone runs without any file from outside it.

The result files here are the ones the manuscript reports, so the figures can be
regenerated without rerunning the fits. The cascade network takes roughly a
minute per seed on CPU; `seeds_abl.py` and `seeds_abl_re.py` run twenty-four
seeds each and take a few minutes in total.

Everything is deterministic. Running the two ablation scripts in a clean clone
reproduces `seeds_abl.json` and `seeds_abl_re.json` byte for byte, and running
`fig1_final.py`, `figS1_final.py` and `toc.py` reproduces the figures of the
manuscript pixel for pixel.

## Licence

CC BY 4.0. See `LICENSE`.
