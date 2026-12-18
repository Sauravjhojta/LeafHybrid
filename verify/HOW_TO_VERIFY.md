# How to check every number in the paper

`verify/check_value.py` reads only the raw result files under `results/` with plain pandas and scipy. It does not use
the scripts that made the paper's tables, so it is an independent second computation. Run it from the repository root:

```
python verify/check_value.py                         # lists all commands
python verify/check_value.py summary LeafHybrid-11M-B-LESCROP
python verify/check_value.py compare LeafHybrid-11M-B-LESCROP LeafHybrid-11M-FD-MIXSTYLE
```

Two scripts compare every cell of the paper's tables (`paper/tables/`) with this independent computation:

```
python verify/tables_vs_independent.py               # result tables, 450 cells
python verify/eval_tables_vs_independent.py          # evaluation tables, 313 cells
```

Each run in `results/<model>/results_<model>.csv` records its split, seed, scores, software versions and the trained
weights it produced; the weights of the final model are in `results/LeafHybrid-11M-B-LESCROP/checkpoints/`, and the
evaluation scripts in `external/` reload them to produce the explanation, calibration, PlantWild and deployment results.

## Model names

Paper names map to the folder names under `results/` (`python verify/check_value.py models` lists all of them):

| Paper | Folder |
|---|---|
| LeafHybrid (final) | LeafHybrid-11M-B-LESCROP |
| LeafHybrid without leaf head / Minimal | LeafHybrid-11M-NOLEAF-LESCROP / LeafHybrid-11M-MINIMAL |
| TinyViT-11M + recipe (our backbone) | TinyViT-11M-BGF-V3 |
| DINOv2-B / Swin-B + recipe | DINOv2-B-BGF-V3 / Swin-B-BGF-V3 |
| DINOv2-B / Swin-B standard | DINOv2-ViT-B14 / Swin-B |
| Other models with the recipe | name + `-BGF-V3` (e.g. DeiT-S-BGF-V3, ResNet18-BGF-V3) |
| First version, + lesion pooling, + crop head | LeafHybrid-11M, LeafHybrid-11M-B-LESION, LeafHybrid-11M-B-CROP |
| Attention-MIL / class-activation pooling | LeafHybrid-11M-ABMIL / LeafHybrid-11M-CAMPOOL |
| Per-crop heads, hard routing | LeafHybrid-11M-HILEAD |
| U-Net masks (final / backbone) | LeafHybrid-11M-UNET / TinyViT-11M-BGF-UNET |

## Table by table

**Main comparison table.** For each row: `summary MODEL` gives Params, In-domain, LODO, Transfer, Cross.
The last three columns: `compare LeafHybrid-11M-B-LESCROP MODEL` gives the difference, the splits won and p.

**Recipe table.** Each row is `compare NEW OLD`:

| Row | Command |
|---|---|
| Strong aug. + lab. swap | `compare TinyViT-11M-BG TinyViT-11M` |
| + frozen BatchNorm | `compare TinyViT-11M-BG-BNF TinyViT-11M-BG` |
| + no stochastic depth | `compare TinyViT-11M-BG-BNF-DP0 TinyViT-11M-BG-BNF` |
| + field-photo swap | `compare TinyViT-11M-BGF-V3 TinyViT-11M-BG-BNF-DP0` |
| Whole recipe (TinyViT) | `compare TinyViT-11M-BGF-V3 TinyViT-11M` |
| Fixes only / + strong aug. / + swap | `compare TinyViT-11M-FIX TinyViT-11M`, `compare TinyViT-11M-FIX-AUG TinyViT-11M-FIX`, `compare TinyViT-11M-BGF-V3 TinyViT-11M-FIX-AUG` |
| DeiT-S rows | `compare DeiT-S-AUG DeiT-S`, `compare DeiT-S-BGO DeiT-S`, `compare DeiT-S-BG DeiT-S`, `compare DeiT-S-BGF-V3 DeiT-S-BG`, `compare DeiT-S-BGF-V3 DeiT-S` |
| Equalized vs plain rate | `compare TinyViT-11M-BGF-V3 TinyViT-11M-BGF-V3-FLAT` |

The ΔLODO and ΔTransfer columns: add `lodo` or `xfer` at the end of the command.

**Ablation table.** Built up: `compare LeafHybrid-11M TinyViT-11M-BGF-V3`, `compare LeafHybrid-11M-FD LeafHybrid-11M`,
`compare LeafHybrid-11M-FD-MIXSTYLE LeafHybrid-11M-FD`, `compare LeafHybrid-11M-B-LESION LeafHybrid-11M-FD-MIXSTYLE`,
`compare LeafHybrid-11M-B-LESCROP LeafHybrid-11M-B-LESION`.
Removal rows (the paper shows without minus with): `compare LeafHybrid-11M-B-CROP LeafHybrid-11M-B-LESCROP` (lesion pooling),
`compare LeafHybrid-11M-B-LESION LeafHybrid-11M-B-LESCROP` (crop head), `compare LeafHybrid-11M-FD-MIXSTYLE LeafHybrid-11M-B-LESCROP` (both),
`compare TinyViT-11M-BGF-V3 LeafHybrid-11M-B-LESCROP` (all proposed layers).

**Alternatives table.** `compare VARIANT LeafHybrid-11M-B-LESCROP` for HILEAD, ABMIL, CAMPOOL, UNET, MINIMAL, PLANT,
TAU25, TAU10, LAM025, LAM1 (all `LeafHybrid-11M-...`); swap rate: `compare TinyViT-11M-BGF-V3-RHO02 TinyViT-11M-BGF-V3` and `-RHO06`.

**Lesion localization table.** `lesion` (final model), `lesion _abmil`, `lesion _campool`.

**Faithfulness / localization / stability table.** `explain`, `explain _abmil`, `explain _campool` (rows `lesion` of each file).

**Calibration and corruption table.** `reliability MODEL` and `corruption MODEL` for the four models
(TinyViT-11M-BGF-V3, LeafHybrid-11M-B-LESCROP, DINOv2-B-BGF-V3, Swin-B-BGF-V3).

**Phone table.** `phone` (accuracy of float32 and 8-bit weights, with and without the mirror image, plus the phone timings).

**Field-PV table.** `fieldpv LeafHybrid-11M-B-LESCROP` (and the other models listed in the table).

**PlantWild table.** `plantwild MODEL` for each row.

**Reproduction table.** `repro`.

**Nested selection table.** `nested NEW OLD` with the same pairs as the recipe and ablation tables.

**Mask-source table.** Mask quality: `results/mask_v3/seg_baselines/summary.csv` and `results/mask_v3/report.md`;
the Cross column: `summary TinyViT-11M-BGF-V3`, `summary TinyViT-11M-BGF-UNET`, `summary TinyViT-11M-BGF-DLV3`.

**Dataset-level tests, equivalence tests, nested outer-fold scores**:
`results/comparison/review7_stats.txt`, recomputed by `python external/review7_stats.py`.

**Error and class tables** (crop correct, right crop / wrong disease, the three classes): computed from the saved
predictions `results/LeafHybrid-11M-B-LESCROP/preds/*.csv` (one row per test image: true and predicted class).

**Photographs in the figures.** `results/provenance/figure_photos.csv` lists the original file of every photograph
(`python external/figure_provenance.py` recomputes it).

## Numbers in the text

Most numbers in the text repeat a table cell; find the cell and check it as above. The others are listed with their
source in `paper/tables/numbers.txt` (written by the table script) or come from one of the commands above
(e.g. `compare` for any "adds x points (y of 9 splits, p = z)").

## Rounding

The paper rounds to one decimal (two for differences). A value like 45.45 may appear as 45.4 or 45.5 depending on
the next digit; differences up to 0.05 from rounding are expected, anything larger is a real mismatch.
