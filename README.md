# LeafHybrid: laboratory-to-field leaf disease recognition

Code, data splits, annotations, per-run results and trained weights for the paper

> **Class-Equalized Background Swap and Crop-Aware Classification for Laboratory-to-Field Leaf Disease Recognition**
> Saurav, Ravi Sharma, Faisal Firdous, Pankaj Dhiman, Arvind Kumar. Jaypee University of Information Technology, India.
> Submitted to *Computers and Electronics in Agriculture*.

The repository contains **no photographs**. The images belong to the public datasets listed below and are rebuilt
from them, byte-exactly, with `prepare_images.py`.

## What is here

| Folder / file | Contents |
|---|---|
| `leafhybrid_final.py` | The final model, LeafHybrid (10.8M parameters), as one self-contained file; its self-test reloads a trained checkpoint and checks that it reproduces the training code exactly. |
| `vit_baselines.py` | Training and testing of every model in the paper (baselines, recipe, ablations), 12 splits, 3 seeds. |
| `leafhead.py`, `recipe_ext.py` | Model components (lesion blocks, leaf scorers, lesion-focused pooling, crop→disease head; `build_final()` builds the final model) and the class-equalized background swap. |
| `mask_v3.py`, `dsal_masks.py`, `seg_baselines.py`, `plant_masks.py` | Leaf masks of the field photographs: candidate generation, the learned mask selector, the U-Net / DeepLabV3+ alternatives and whole-plant masks. |
| `external/` | Evaluation: PlantWild, Field-PV, lesion localization, explanation faithfulness and stability, calibration, corruptions, 8-bit deployment, dataset-level statistics. |
| `verify/` | Independent re-computation of every table cell from the raw result files (see `verify/HOW_TO_VERIFY.md`). |
| `paper/` | The script that writes the paper's tables from the result files, the diagram script and the generated table bodies. |
| `data/manifest_master.csv` | All 29,939 images: dataset, original file, MD5 of the original file, perceptual hash, duplicate group, class and the role of the image (train / val / test / excluded) in each of the 12 splits. |
| `data/folds.json`, `data/fold_exclusions.csv` | Split definitions and every image excluded from a test set (duplicates and near-duplicates of training images). |
| `data/masks/`, `data/masks_v3/` | Leaf masks used for the background swap: laboratory photographs and field photographs (learned selector). `masks_unet/`, `masks_dlv3/`, `masks_plant/`: the alternatives compared in the paper. `masks_dsal/`: the depth-based candidate masks of the field photographs. One PNG per image, named by the MD5 of the original file. |
| `results/mask_v3/model.pkl`, `results/mask_v3/cache/` | The trained mask selector and the candidate masks, depth maps and leaf boxes of the 259 hand-labeled photographs it was fitted on. |
| `mask_gt/labels.json` | 259 hand-drawn leaf outlines (256 usable) used to fit and test the mask selector. |
| `mask_gt/lesion/lesion_labels.json` | Hand-painted lesions on 143 held-out diseased photographs (123 painted, 20 without a clearly visible lesion). The paint layer decides: one record flagged "none" also carries paint and counts as painted, and one record has neither flag nor paint. |
| `results/<model>/` | One row per training run (split, seed, all scores, software versions), per-class scores and summaries, for all models. Per-image predictions for the final model and the main baselines. |
| `results/LeafHybrid-11M-B-LESCROP/checkpoints/` | The 21 trained checkpoints of the final model: every split and seed (transfers from the same training dataset share one checkpoint). |
| `results/external/`, `results/comparison/` | Outputs of the evaluation scripts and of the statistical tests. |
| `results_repro/`, `results_fieldpv/`, `results_longtrain/` | Re-run of the final model with new seeds; Field-PV; longer training check. |

## Notes on the data

* Test-set exclusion uses direct matching, not the `group_global` column: a test image is excluded if it has the MD5 of
  a training image, a dHash within 4 bits of any training image, or within 6 bits of a training image of the same
  class (hashes with fewer than 8 or more than 56 set bits, i.e. nearly uniform images, are not compared). `group_global`
  is the original chained grouping and is kept for reference only; `data/fold_exclusions.csv` gives the reason for every
  excluded image.
* Not included: the photographs, the browser labelling tools with embedded photographs (`*_template.html` are the empty
  tools), figure sheets made of photographs, checkpoints of models other than the final one (their per-run results are
  included) and the ONNX files, which `external/quantize_final.py` regenerates from the checkpoints.

## Installation

Python 3.11, PyTorch 2.6 and timm 1.0.29 were used (NVIDIA A100 GPUs).

```
pip install -r requirements.txt               # training and evaluation
pip install -r requirements-masks.txt         # only to regenerate the field leaf masks
```

Pretrained backbones are downloaded by timm on first use.

## Data

Download the three datasets and place them anywhere under one folder:

| Dataset | Where to get it | Used |
|---|---|---|
| PlantVillage | Mohanty et al. (2016), github.com/spMohanty/PlantVillage-Dataset (color images; we used the Kaggle copy `abdallahalidev/plantvillage-dataset`) | tomato, corn, apple |
| PlantDoc | Singh et al. (2020), github.com/pratikkayal/PlantDoc-Dataset (we used the Kaggle copy `abdulhasibuddin/plant-doc-dataset`) | tomato, corn, apple |
| PlantCity | Khan et al. (2025), *Data in Brief* 63, 112130, doi:10.1016/j.dib.2025.112130 (Mendeley Data record linked from the article) | tomato, corn, apple |
| PlantWild (test only) | Wei et al. (2024), CC BY-NC-ND 4.0 | 16 classes |
| Field-PV (test only) | Gui et al. (2021) | 38 PlantVillage classes |

Then rebuild the image cache (`data/images/`, shorter side 256 pixels):

```
python prepare_images.py --raw-root /path/to/downloads
```

Images are matched by the MD5 of the original file, so the folder layout does not matter. If a copy of a dataset
differs from the one we used, the files that cannot be matched are listed in `data/images_missing.csv`.

For PlantWild, set `PLANTWILD_DIR` to the folder that contains `images/<class>/` before running `external/plantwild_eval.py`.

## Usage

```
python leafhybrid_final.py                                     # self-test of the final architecture on a checkpoint
python vit_baselines.py train --model LeafHybrid-11M-B-LESCROP # train and test the final model on all 12 splits (30 runs)
python vit_baselines.py train --model DINOv2-B-BGF-V3          # any other model of the paper (folder names under results/)
python vit_baselines.py compare                                # merge the results of all models
python paper/make_ieee_assets.py                               # rewrite the paper's tables from the result files
python verify/check_value.py summary LeafHybrid-11M-B-LESCROP  # independent check of one model's scores
```

Using the final model in your own code:

```python
import torch, leafhybrid_final as L
model = L.load_checkpoint('results/LeafHybrid-11M-B-LESCROP/checkpoints/'
                          'LeafHybrid-11M-B-LESCROP__split_lodo_plantdoc__s42.pt')
logits = model(images)                      # images: (B, 3, 224, 224), ImageNet normalization; classes in model.classes
lesion_map = model.explain(images, size=(224, 224))   # lesion-pooling weights, upsampled to the image
```

`verify/HOW_TO_VERIFY.md` maps every model name in the paper to its folder and every table to the command that
recomputes it.

## Protocol in short

Three crops (tomato, corn, apple), 25 crop–disease classes, three datasets (PlantVillage, PlantCity, PlantDoc).
Twelve splits: three in-domain (seed 42), three leave-one-dataset-out and six single-dataset transfers (seeds 42, 43
and 44), i.e. 30 runs per model. Exact and near-duplicate images are grouped and never cross the train/test boundary.

## Licence

Code: MIT licence (`LICENSE`). Annotations (leaf masks, hand-drawn outlines, painted lesions), split definitions,
results and trained weights: CC BY 4.0 (`LICENSE-DATA`). The photographs are not part of this repository and remain
under the licences of their datasets.

## Citation

Please cite the paper (see `CITATION.cff`) and the datasets you use.
