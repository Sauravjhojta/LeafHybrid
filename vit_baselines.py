#!/usr/bin/env python
"""ViT baselines for cross-dataset plant-disease classification, merged into one script for the JIIT cluster (PBS Pro).

This replaces notebooks 01-10 and 99 in ViT_Baselines/. Training code, protocol, splits, seeds, metrics and output
files are the same as in the notebooks. Only the model differs between runs.

    python vit_baselines.py prepare                          # unzip images.zip + download all pretrained weights
    python vit_baselines.py train --model DeiT-S             # the model's default stages
    python vit_baselines.py train --model 01 --stages 2      # by number; one stage only
    python vit_baselines.py train --model Swin-T --smoke     # 5-minute pipeline test on a few images
    python vit_baselines.py compare                          # notebook 99: merge all models' results

Training needs a GPU; the final model on all 12 splits (30 runs) took about 5.5 hours on one NVIDIA A100.
"""
import argparse, contextlib, gc, hashlib, json, math, os, random, shutil, sys, time, zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import fcntl          # Linux: lets two jobs of the same model write the same results file safely
except ImportError:       # Windows (local syntax checks only)
    fcntl = None

HERE = Path(__file__).resolve().parent

# ============================================================================================================
# Models (notebooks 01-10). batch size = the notebooks' total batch, kept the same for comparability.
# cross=True: the model also runs stages 2-3 (cross-dataset) by default (now every model: all 12 splits).
# ============================================================================================================
MODELS = {
    'DeiT-S':          dict(num='01', timm='deit_small_patch16_224.fb_in1k',               kw={},                 bs=128, cross=True),
    'Swin-T':          dict(num='02', timm='swin_tiny_patch4_window7_224.ms_in1k',         kw={},                 bs=128, cross=True),
    'ViT-B16':         dict(num='03', timm='vit_base_patch16_224.augreg2_in21k_ft_in1k',   kw={},                 bs=96,  cross=True),
    'Swin-B':          dict(num='04', timm='swin_base_patch4_window7_224.ms_in22k_ft_in1k', kw={},                bs=96,  cross=True),
    'MaxViT-T':        dict(num='05', timm='maxvit_tiny_tf_224.in1k',                      kw={},                 bs=64,  cross=True),
    'BEiT-B':          dict(num='06', timm='beit_base_patch16_224.in22k_ft_in22k_in1k',    kw={},                 bs=96,  cross=True),
    'DINOv2-ViT-B14':  dict(num='07', timm='vit_base_patch14_dinov2.lvd142m',              kw={'img_size': 224},  bs=96,  cross=True),
    'CLIP-ViT-B16':    dict(num='08', timm='vit_base_patch16_clip_224.openai',             kw={},                 bs=96,  cross=True),
    'DeiT-Ti':         dict(num='12', timm='deit_tiny_patch16_224.fb_in1k',                kw={},                 bs=128, cross=True),  # 5.7M, small size tier
    'MobileViT-S':     dict(num='09', timm='mobilevit_s.cvnets_in1k',                      kw={},                 bs=128, cross=True),
    # PlantXViT (Thakur et al. 2022) is not a timm model; '-paper' = the paper's own training recipe
    'PlantXViT':       dict(num='10', timm='', kw={}, bs=64, cross=True),
    'PlantXViT-paper': dict(num='10p', timm='', kw={}, bs=16, cross=True),
    # ---- proposed model, step 1: an efficient student (DeiT-S) + generalization recipe. Ablation, one change at a time:
    #   aug='strong'  stronger photometric augmentation (colour, blur, JPEG, grayscale)
    #   bg=p          PlantVillage leaves pasted onto new backgrounds on a share p of every class's lab images
    #                 (class-equalized, so the swap itself is no class cue; v1 used a flat 0.5, see PROGRESS.md)
    #   kd=<model>    distillation from that model's saved checkpoint trained on the SAME train/val data and seed
    'DeiT-S-AUG':    dict(num='11a', timm='deit_small_patch16_224.fb_in1k', kw={}, bs=128, cross=True, recipe={'aug': 'strong'}),
    'DeiT-S-BG':     dict(num='11b', timm='deit_small_patch16_224.fb_in1k', kw={}, bs=128, cross=True, recipe={'aug': 'strong', 'bg': 0.4}),
    'DeiT-S-KD':     dict(num='11c', timm='deit_small_patch16_224.fb_in1k', kw={}, bs=128, cross=True, recipe={'kd': 'DINOv2-ViT-B14'}),
    'DeiT-S-KD-BG':  dict(num='11d', timm='deit_small_patch16_224.fb_in1k', kw={}, bs=128, cross=True,
                          recipe={'aug': 'strong', 'bg': 0.4, 'kd': 'DINOv2-ViT-B14'}),
    #   balance='source'  each training dataset drawn equally often; only multi-source splits differ, so LODO only (stage 2)
    'DeiT-S-BAL':    dict(num='11e', timm='deit_small_patch16_224.fb_in1k', kw={}, bs=128, cross=True, stages=[2],
                          recipe={'balance': 'source'}),
    # ---- proposed model, step 2: which small backbone generalizes best under the step-1 winner (strong aug + bg swap)?
    #   Same recipe and shared hyper-parameters for all; DeiT-S-BG (22M) is the reference. Two size tiers.
    #   DeiT-Ti/MobileViT-S also have plain baselines, so they show whether the bg-swap gain holds for other backbones.
    'DeiT-Ti-BG':         dict(num='13a', timm='deit_tiny_patch16_224.fb_in1k',      kw={}, bs=128, cross=True, recipe={'aug': 'strong', 'bg': 0.4}),
    'MobileViT-S-BG':     dict(num='13b', timm='mobilevit_s.cvnets_in1k',            kw={}, bs=128, cross=True, recipe={'aug': 'strong', 'bg': 0.4}),
    'LeViT-128S-BG':      dict(num='13c', timm='levit_128s.fb_dist_in1k',            kw={}, bs=128, cross=True, recipe={'aug': 'strong', 'bg': 0.4}),
    'EfficientViT-B1-BG': dict(num='13d', timm='efficientvit_b1.r224_in1k',          kw={}, bs=128, cross=True, recipe={'aug': 'strong', 'bg': 0.4}),
    'FastViT-T12-BG':     dict(num='13e', timm='fastvit_t12.apple_in1k',             kw={}, bs=128, cross=True, recipe={'aug': 'strong', 'bg': 0.4}),
    'LeViT-256-BG':       dict(num='13f', timm='levit_256.fb_dist_in1k',             kw={}, bs=128, cross=True, recipe={'aug': 'strong', 'bg': 0.4}),
    'EffFormerV2-S2-BG':  dict(num='13g', timm='efficientformerv2_s2.snap_dist_in1k', kw={}, bs=128, cross=True, recipe={'aug': 'strong', 'bg': 0.4}),
    'TinyViT-11M-BG':     dict(num='13h', timm='tiny_vit_11m_224.dist_in22k_ft_in1k', kw={}, bs=128, cross=True, recipe={'aug': 'strong', 'bg': 0.4}),
    # ---- step 1b: SDPM parts (Zhan et al. 2025, EAAI 156:111168) on top of DeiT-S-BG. Their public code has no method
    #   code, so both are written from the paper's equations:
    #   proto=1  logit-prototype matching (Eq. 14-17): per-class EMA of the logits (m), contrastive loss on logit . prototype / tau
    #   ssd=1    two views of each image (same crop, independent photometric aug, same bg); CE on both + L1 consistency of
    #            patch-token relation matrices (cosine) of every block. Loss form, not the paper's train-only feature
    #            reweighting, which has no defined test-time behaviour (it needs the augmented view)
    'DeiT-S-BG-PROTO': dict(num='15a', timm='deit_small_patch16_224.fb_in1k', kw={}, bs=128, cross=True,
                            recipe={'aug': 'strong', 'bg': 0.4, 'proto': 1}),
    # ---- step 1c: background swap on the field photos too (PlantCity, PlantDoc), with offline DSAL-style masks
    #   (Terzi 2026: Depth Anything V2 + HQ-SAM, dsal_masks.py -> data/masks_dsal/). bg_field='fg' uses all near leaves,
    #   'center' only the leaf nearest the centre (the paper's choice). Compare paired vs DeiT-S-BG.
    'DeiT-S-BGF':        dict(num='17a', timm='deit_small_patch16_224.fb_in1k', kw={}, bs=128, cross=True,
                              recipe={'aug': 'strong', 'bg': 0.4, 'bg_field': 'fg'}),
    'DeiT-S-BGF-CENTER': dict(num='17b', timm='deit_small_patch16_224.fb_in1k', kw={}, bs=128, cross=True,
                              recipe={'aug': 'strong', 'bg': 0.4, 'bg_field': 'center'}),
    #   'v3': masks from mask_v3.py (DSAL candidates + OWLv2 + classifier trained on the hand labels, data/masks_v3/)
    'DeiT-S-BGF-V3':     dict(num='17c', timm='deit_small_patch16_224.fb_in1k', kw={}, bs=128, cross=True,
                              recipe={'aug': 'strong', 'bg': 0.4, 'bg_field': 'v3'}),
    # ---- step 1d: the missing step-1 pairs (2026-10-28). Step 1 never ran the bg swap without strong aug; strong aug
    #   hurt PV-trained runs (-1.8) but helped the others (+3.2). Compare paired vs DeiT-S-BG.
    'DeiT-S-BGO':      dict(num='19a', timm='deit_small_patch16_224.fb_in1k', kw={}, bs=128, cross=True,
                            recipe={'bg': 0.4}),                          # bg swap only, plain augmentation
    'DeiT-S-BG-FAUG':  dict(num='19b', timm='deit_small_patch16_224.fb_in1k', kw={}, bs=128, cross=True,
                            recipe={'aug': 'field', 'bg': 0.4}),          # bg swap + strong aug on field photos only
    'DeiT-S-BG-SSD':   dict(num='15b', timm='deit_small_patch16_224.fb_in1k', kw={}, bs=128, cross=True,
                            recipe={'aug': 'strong', 'bg': 0.4, 'ssd': 1}),
    'DeiT-S-BG-SDPM':  dict(num='15c', timm='deit_small_patch16_224.fb_in1k', kw={}, bs=128, cross=True,
                            recipe={'aug': 'strong', 'bg': 0.4, 'ssd': 1, 'proto': 1}),
}
# ---- step 2b: the BatchNorm backbones of step 2 again, with BatchNorm statistics frozen in phase 2 (recipe bn='frozen').
#   Found 2026-10-28: every BN model's val F1 collapsed when phase 2 switched BN to train mode (head trained on
#   ImageNet-statistics features in phase 1); pure ViTs never did. Only change vs the 13x entry: bn='frozen'.
for _src, _num in [('MobileViT-S-BG', '18a'), ('LeViT-128S-BG', '18b'), ('EfficientViT-B1-BG', '18c'), ('FastViT-T12-BG', '18d'),
                   ('LeViT-256-BG', '18e'), ('EffFormerV2-S2-BG', '18f'), ('TinyViT-11M-BG', '18g')]:
    MODELS[_src + '-BNF'] = dict(MODELS[_src], num=_num, recipe={**MODELS[_src]['recipe'], 'bn': 'frozen'})
# ---- step 2c (2026-10-29): TinyViT is the only backbone with timm drop-path on by default (stochastic depth up to 0.10;
#   EffFormerV2 0.02, the rest none). It makes train-mode outputs differ from eval mode, so phase 2 dropped train acc
#   0.81 -> 0.50 and TinyViT-BNF underfit (in-domain PlantDoc 39.8 F1 vs DeiT-S-BG 63.7). Same as 18g, drop-path off:
#   shows whether TinyViT's LODO lead comes from its in22k pretraining or from the extra regularization.
MODELS['TinyViT-11M-BG-BNF-DP0'] = dict(MODELS['TinyViT-11M-BG-BNF'], num='18h', kw={'drop_path_rate': 0.0})
# ---- step 2d (2026-11-11): the proposed model moves to a lightweight CNN-Transformer hybrid (TinyViT: MBConv stage +
#   3 windowed-attention stages). Full recipe = strong aug + bg swap on ALL sources (v3 field masks) + BatchNorm
#   statistics frozen + drop-path off. 22a = 11M tier (compare paired vs TinyViT-11M-BG-BNF-DP0 and DeiT-S-BGF-V3),
#   22b = 5M tier.
_FULL = {'aug': 'strong', 'bg': 0.4, 'bg_field': 'v3', 'bn': 'frozen'}
MODELS['TinyViT-11M-BGF-V3'] = dict(num='22a', timm='tiny_vit_11m_224.dist_in22k_ft_in1k', kw={'drop_path_rate': 0.0},
                                    bs=128, cross=True, recipe=dict(_FULL))
MODELS['TinyViT-5M-BGF-V3'] = dict(num='22b', timm='tiny_vit_5m_224.dist_in22k_ft_in1k', kw={'drop_path_rate': 0.0},
                                   bs=128, cross=True, recipe=dict(_FULL))
# ---- step 3 (2026-11-11): leaf-aware head on the hybrid (leafhead.py). A scorer on the final 7 x 7 tokens predicts the
#   leaf share of each patch (supervised by the leaf masks the bg swap already uses); tokens are pooled with these
#   scores as weights. Only change vs 22a: recipe leaf. Compare paired vs TinyViT-11M-BGF-V3.
#   pool = proposed; aux = scorer loss but average pooling; attn = weighted pooling without mask supervision.
for _mode, _num, _sfx in [('pool', '23a', 'LEAF'), ('aux', '23b', 'LEAFAUX'), ('attn', '23c', 'LEAFATT')]:
    MODELS['TinyViT-11M-BGF-V3-' + _sfx] = dict(MODELS['TinyViT-11M-BGF-V3'], num=_num, recipe={**_FULL, 'leaf': _mode})
# ---- step 4 (2026-11-11): our own model, LeafHybrid = pretrained hybrid stages + our layers (leafhead.py):
#   ms=1           multi-scale lesion blocks (Inception idea of PlantXViT, zero-init residual) after the 56x56 and
#                  28x28 stages
#   leaf_scales=2  leaf-aware head on two scales (14x14 and 7x7 tokens, a mask-supervised scorer each)
#   24a proposed, 24b without the lesion blocks, 24c without the leaf head, 24d the 5M tier. Further ablation rows:
#   22a (neither), 23a (single-scale head). Compare paired vs 22a.
_OWN = {**_FULL, 'leaf': 'pool', 'leaf_scales': 2, 'ms': 1}
MODELS['LeafHybrid-11M'] = dict(MODELS['TinyViT-11M-BGF-V3'], num='24a', recipe=dict(_OWN))
MODELS['LeafHybrid-11M-noMS'] = dict(MODELS['TinyViT-11M-BGF-V3'], num='24b', recipe={**_FULL, 'leaf': 'pool', 'leaf_scales': 2})
MODELS['LeafHybrid-11M-noLeaf'] = dict(MODELS['TinyViT-11M-BGF-V3'], num='24c', recipe={**_FULL, 'ms': 1})
MODELS['LeafHybrid-5M'] = dict(MODELS['TinyViT-5M-BGF-V3'], num='24d', recipe=dict(_OWN))
# ---- step 5 (2026-11-11): two training-only additions taken from Gui et al. 2021 (Field-PV, 72.0 %), no inference cost:
#   zoom=0.4    "leaf resizing": a background-swapped leaf is also shrunk to 40-100 % of the frame at a random position
#   species=1   auxiliary crop-species classifier on the 14x14 stage, loss weight SPECIES_LAMBDA
#   26a on the plain hybrid (compare paired vs 22a), 26b on LeafHybrid (vs 24a), 26c / 26d one addition each (vs 22a).
MODELS['TinyViT-11M-BGF-V3-ZS'] = dict(MODELS['TinyViT-11M-BGF-V3'], num='26a', recipe={**_FULL, 'zoom': 0.4, 'species': 1})
MODELS['LeafHybrid-11M-ZS'] = dict(MODELS['TinyViT-11M-BGF-V3'], num='26b', recipe={**_OWN, 'zoom': 0.4, 'species': 1})
MODELS['TinyViT-11M-BGF-V3-ZOOM'] = dict(MODELS['TinyViT-11M-BGF-V3'], num='26c', recipe={**_FULL, 'zoom': 0.4})
MODELS['TinyViT-11M-BGF-V3-SPECIES'] = dict(MODELS['TinyViT-11M-BGF-V3'], num='26d', recipe={**_FULL, 'species': 1})
#   multi=0.5   half of the swapped images get 1-3 more leaves of the same class (field photos show several leaves);
#               26e = 26a + multi (compare paired vs 26a and 22a).
MODELS['TinyViT-11M-BGF-V3-ZSM'] = dict(MODELS['TinyViT-11M-BGF-V3'], num='26e',
                                        recipe={**_FULL, 'zoom': 0.4, 'species': 1, 'multi': 0.5})
# ---- plain backbones (2026-11-12): standard fine-tuning, no recipe (as the DeiT-S baseline). The "does the recipe
#   beat the backbone" comparison for the hybrid: 22a vs 27a and 22b vs 27b, paired.
MODELS['TinyViT-11M'] = dict(num='27a', timm='tiny_vit_11m_224.dist_in22k_ft_in1k', kw={}, bs=128, cross=True)
MODELS['TinyViT-5M'] = dict(num='27b', timm='tiny_vit_5m_224.dist_in22k_ft_in1k', kw={}, bs=128, cross=True)
# ---- step 6 (2026-11-12): leaf-guided token pruning in the 14x14 stage (leafhead.py, _stage3_pruned). After 1 of the 6
#   blocks a mask-supervised scorer keeps the top share of the 196 tokens; the rest skip the remaining 5 blocks.
#   prune=0.5: 2.02 -> 1.56 GMACs (11M). Goal: same accuracy as the unpruned model at lower cost.
#   28a pruning on the plain hybrid (vs 22a), 28b on LeafHybrid (vs 24a), 28c control with random tokens (vs 28a).
MODELS['TinyViT-11M-BGF-V3-P50'] = dict(MODELS['TinyViT-11M-BGF-V3'], num='28a', recipe={**_FULL, 'prune': 0.5})
MODELS['LeafHybrid-11M-P50'] = dict(MODELS['TinyViT-11M-BGF-V3'], num='28b', recipe={**_OWN, 'prune': 0.5})
MODELS['TinyViT-11M-BGF-V3-P50R'] = dict(MODELS['TinyViT-11M-BGF-V3'], num='28c',
                                         recipe={**_FULL, 'prune': 0.5, 'prune_score': 'rand'})
# ---- step 7 (2026-11-12): four training-only ideas, screened on the LODO runs first (jobs/29*.pbs), full protocol only
#   for what passes. Development split for any choice between them: split_lodo_plantcity, seed 42.
#   29a fuse_drop=0.3  LeafHybrid: the 14x14 branch of the head is switched off for 30 % of the images. Reason: the
#                      two-scale head loses 4-9 points when trained on lab photos only (PV -> PD 47.6 -> 39.1) and
#                      gains 4-8 when trained on PlantDoc; the single-scale head does neither. Compare vs 24a.
#   29b coc=1          channel-orthogonal loss of Gui et al. 2021 on the final 7x7 map (alpha 0.1). Vs 22a.
#   29c cropmix=0.5    same-crop, different-disease leaf patches mixed inside the leaf masks, labels mixed. Vs 22a.
#   29d mixstyle=1     MixStyle after the 56x56 and 28x28 stages. Vs 22a.
MODELS['LeafHybrid-11M-FD'] = dict(MODELS['TinyViT-11M-BGF-V3'], num='29a', recipe={**_OWN, 'fuse_drop': 0.3})
MODELS['TinyViT-11M-BGF-V3-COC'] = dict(MODELS['TinyViT-11M-BGF-V3'], num='29b', recipe={**_FULL, 'coc': 1})
MODELS['TinyViT-11M-BGF-V3-CMIX'] = dict(MODELS['TinyViT-11M-BGF-V3'], num='29c', recipe={**_FULL, 'cropmix': 0.5})
MODELS['TinyViT-11M-BGF-V3-MIXSTYLE'] = dict(MODELS['TinyViT-11M-BGF-V3'], num='29d', recipe={**_FULL, 'mixstyle': 1})
# ---- step 8 (2026-11-13): the two screening ideas that passed on LODO (29a head fix +0.83, 7/9; 29d MixStyle +1.25, 8/9),
#   now on the full 30-run protocol, alone (29a, 29d: same tags, remaining runs) and together on our model:
#   30a LeafHybrid + head fix + MixStyle. Compare paired vs 24a (LeafHybrid) and 22a (backbone + recipe).
MODELS['LeafHybrid-11M-FD-MIXSTYLE'] = dict(MODELS['TinyViT-11M-BGF-V3'], num='30a',
                                            recipe={**_OWN, 'fuse_drop': 0.3, 'mixstyle': 1})
# ---- step 9 (2026-11-13): adversarial alignment of the TRAINING datasets (after Guo et al. 2025, Plant Phenomics 7:100001,
#   multi-granularity alignment; there with unlabeled target data, here training data only): dataset discriminators on
#   the 14x14 tokens and on the pooled feature, gradient reversal, weight 0.1. Only acts in runs with >= 2 training
#   datasets (the 9 LODO runs). Screening: jobs/31a_screen_*.pbs, compare paired vs 22a.
MODELS['TinyViT-11M-BGF-V3-DANN'] = dict(MODELS['TinyViT-11M-BGF-V3'], num='31a', recipe={**_FULL, 'dann': 1})
# ---- step 10 (2026-11-14): four more ideas on top of the best model 30a (LeafHybrid + head fix + MixStyle), user request.
#   Screening on 15 cross-dataset runs (9 LODO, seeds 42-44 + 6 transfer, seed 42); compare paired vs 30a.
#   34a mixstyle='leaf'   MixStyle statistics from leaf pixels only (mask in training)
#   34b ema=1             exponential moving average of the weights in phase 2 (~2 epochs), used for validation and test
#   34c lesion14=5        14x14 branch pools towards tokens that deviate from the mean leaf token (tau 5)
#   34d crophead=1        hierarchical head P(class) = P(crop) P(class | crop)
_BEST = {**_OWN, 'fuse_drop': 0.3, 'mixstyle': 1}
MODELS['LeafHybrid-11M-B-LEAFMIX'] = dict(MODELS['TinyViT-11M-BGF-V3'], num='34a', recipe={**_BEST, 'mixstyle': 'leaf'})
MODELS['LeafHybrid-11M-B-EMA'] = dict(MODELS['TinyViT-11M-BGF-V3'], num='34b', recipe={**_BEST, 'ema': 1})
MODELS['LeafHybrid-11M-B-LESION'] = dict(MODELS['TinyViT-11M-BGF-V3'], num='34c', recipe={**_BEST, 'lesion14': 5.0})
MODELS['LeafHybrid-11M-B-CROP'] = dict(MODELS['TinyViT-11M-BGF-V3'], num='34d', recipe={**_BEST, 'crophead': 1})
#   34e = 34c without MixStyle: attributes the lesion-pooling gain to the architecture (compare vs 29a LeafHybrid-11M-FD)
MODELS['LeafHybrid-11M-FD-LESION'] = dict(MODELS['TinyViT-11M-BGF-V3'], num='34e', recipe={**_OWN, 'fuse_drop': 0.3, 'lesion14': 5.0})
#   34f = 34c + 34d: lesion pooling and hierarchical crop head together on the best model (candidate final model)
MODELS['LeafHybrid-11M-B-LESCROP'] = dict(MODELS['TinyViT-11M-BGF-V3'], num='34f', recipe={**_BEST, 'lesion14': 5.0, 'crophead': 1})
# ---- same-size comparison under the FULL recipe (2026-11-15, user decision; were pending P1-P3): identical training to
#   TinyViT-11M-BGF-V3 / LeafHybrid (strong aug, class-equalized swap on lab + field photos with v3 masks, BatchNorm frozen,
#   no stochastic depth). Compare paired vs LeafHybrid-11M-B-LESION and TinyViT-11M-BGF-V3.
#   Note: these use ImageNet-1k weights; TinyViT is distilled from ImageNet-21k.
MODELS['EffFormerV2-S2-BGF-V3'] = dict(num='36a', timm='efficientformerv2_s2.snap_dist_in1k', kw={'drop_path_rate': 0.0}, bs=128, cross=True, recipe=dict(_FULL))
MODELS['ResNet18-BGF-V3'] = dict(num='36b', timm='resnet18.tv_in1k', kw={'drop_path_rate': 0.0}, bs=128, cross=True, recipe=dict(_FULL))
# 37a (reviewer ablation, 2026-11-16): plain fixed-rate background swap instead of the class-equalized one. Same total number
#   of swapped images per source (p = bg / mask coverage of the source, for every image with a mask), no strip top-up, so the
#   per-class swap rate follows mask availability. Tests the claim that an unequal swap rate is itself a class cue.
MODELS['TinyViT-11M-BGF-V3-FLAT'] = dict(MODELS['TinyViT-11M-BGF-V3'], num='37a', recipe={**_FULL, 'bg_eq': 0})
# 41a-e (16 November): five candidate recipe additions on top of the final model (recipe_ext.py), 15-run screens vs 34f
_FINAL = {**_BEST, 'lesion14': 5.0, 'crophead': 1}
MODELS['LeafHybrid-11M-F-XSRC'] = dict(MODELS['TinyViT-11M-BGF-V3'], num='41a', recipe={**_FINAL, 'xsrc': 0.5})
MODELS['LeafHybrid-11M-F-SWAPCONS'] = dict(MODELS['TinyViT-11M-BGF-V3'], num='41b', bs=64, recipe={**_FINAL, 'swapcons': 1.0})
MODELS['LeafHybrid-11M-F-LABREL'] = dict(MODELS['TinyViT-11M-BGF-V3'], num='41c', recipe={**_FINAL, 'labrel': 1})
MODELS['LeafHybrid-11M-F-LESTRANS'] = dict(MODELS['TinyViT-11M-BGF-V3'], num='41d', recipe={**_FINAL, 'lestrans': 0.3})
MODELS['LeafHybrid-11M-F-LEAFFDA'] = dict(MODELS['TinyViT-11M-BGF-V3'], num='41e', recipe={**_FINAL, 'leaffda': 0.5})
# 42a/b (17 November): foundation-model baselines that reviewers ask for (Xiang et al. 2026: frozen DINOv2; Devi et al. 2026:
#   DINOv2 + LoRA), standard protocol (no recipe), full 30 runs
MODELS['DINOv2-B-PROBE'] = dict(MODELS['DINOv2-ViT-B14'], num='42a', recipe={'probe': 1})
MODELS['DINOv2-B-LORA'] = dict(MODELS['DINOv2-ViT-B14'], num='42b', recipe={'lora': 8, 'lora_alpha': 16})
# ---- reviewer round 2 (2026-11-18): large models WITH our recipe (fair "small vs large" comparison), full protocol
MODELS['DINOv2-B-BGF-V3'] = dict(MODELS['DINOv2-ViT-B14'], num='44a', kw={'img_size': 224, 'drop_path_rate': 0.0}, recipe=dict(_FULL))
MODELS['Swin-B-BGF-V3'] = dict(MODELS['Swin-B'], num='44b', kw={'drop_path_rate': 0.0}, recipe=dict(_FULL))
#   final model WITHOUT the mask-supervised leaf head: lesion pooling on plain backbone tokens (uniform leaf weights),
#   no leaf scorers, no leaf-mask loss; everything else as the final model (lesion blocks, branch dropout, MixStyle, crop head)
#   isolate the background swap on the hybrid: the two fine-tuning fixes alone, and the fixes + strong augmentation (no swap);
#   swap effect = TinyViT-11M-BGF-V3 - TinyViT-11M-FIX-AUG, augmentation effect = FIX-AUG - FIX, fixes = FIX - TinyViT-11M
MODELS['TinyViT-11M-FIX'] = dict(MODELS['TinyViT-11M'], num='46a', kw={'drop_path_rate': 0.0}, recipe={'bn': 'frozen'})
MODELS['TinyViT-11M-FIX-AUG'] = dict(MODELS['TinyViT-11M'], num='46b', kw={'drop_path_rate': 0.0}, recipe={'bn': 'frozen', 'aug': 'strong'})
#   mask-source comparison (2026-11-18, user request): field-photo swap with masks from a U-Net (ResNet-34) or a DeepLabV3+
#   (ResNet-50) trained on the same 256 hand labels (seg_baselines.py apply) instead of our learned selection; compare
#   paired vs TinyViT-11M-BGF-V3. Lab masks unchanged (colour rule).
MODELS['TinyViT-11M-BGF-UNET'] = dict(MODELS['TinyViT-11M-BGF-V3'], num='48a', recipe={**_FULL, 'bg_field': 'unet'})
MODELS['TinyViT-11M-BGF-DLV3'] = dict(MODELS['TinyViT-11M-BGF-V3'], num='48b', recipe={**_FULL, 'bg_field': 'dlv3'})
#   distillation (2026-11-19, user request): final LeafHybrid as student, DINOv2-B trained with the recipe as teacher
#   (its checkpoint for the same train/val data and seed); T=2, alpha=0.5 as in DeiT-S-KD (fixed, not tuned).
MODELS['LeafHybrid-11M-KD-DINO'] = dict(MODELS['TinyViT-11M-BGF-V3'], num='49a', recipe={**_FINAL, 'kd': 'DINOv2-B-BGF-V3'})
MODELS['LeafHybrid-11M-NOLEAF-LESCROP'] = dict(MODELS['TinyViT-11M-BGF-V3'], num='45a',
                                               recipe={**_FULL, 'leaf_scales': 2, 'ms': 1, 'fuse_drop': 0.3, 'mixstyle': 1, 'lesion14': 5.0, 'crophead': 1})
# 2026-11-20 review round 4 (user: 'do 1 and 2'):
#   50a HiLeaD baseline on the final model: crop classifier + per-crop disease heads, loss CE(crop) + CE(disease | true crop),
#       hard routing at test (Nalwanga et al.); compare vs final (soft factorized head) and vs B-LESION (flat head)
#   51a/b swap rate rho 0.2 / 0.6 on the backbone + recipe (vs TinyViT-11M-BGF-V3, rho 0.4)
#   51c/d lesion temperature tau 2.5 / 10 on the final model (vs 5); 51e/f leaf-loss weight lambda 0.25 / 1.0 (vs 0.5)
#   52a final model with U-Net field masks (swap and leaf supervision)
#   53a/b pooling baselines in place of lesion pooling: attention-MIL (Ilse et al. 2018) and CAM-weighted pooling
_B = dict(MODELS['TinyViT-11M-BGF-V3'])
MODELS['LeafHybrid-11M-HILEAD'] = dict(_B, num='50a', recipe={**_FINAL, 'crophead': 'hilead'})
MODELS['TinyViT-11M-BGF-V3-RHO02'] = dict(_B, num='51a', recipe={**_FULL, 'bg': 0.2})
MODELS['TinyViT-11M-BGF-V3-RHO06'] = dict(_B, num='51b', recipe={**_FULL, 'bg': 0.6})
MODELS['LeafHybrid-11M-TAU25'] = dict(_B, num='51c', recipe={**_FINAL, 'lesion14': 2.5})
MODELS['LeafHybrid-11M-TAU10'] = dict(_B, num='51d', recipe={**_FINAL, 'lesion14': 10.0})
MODELS['LeafHybrid-11M-LAM025'] = dict(_B, num='51e', recipe={**_FINAL, 'leaf_lambda': 0.25})
MODELS['LeafHybrid-11M-LAM1'] = dict(_B, num='51f', recipe={**_FINAL, 'leaf_lambda': 1.0})
MODELS['LeafHybrid-11M-UNET'] = dict(_B, num='52a', recipe={**_FINAL, 'bg_field': 'unet'})
MODELS['LeafHybrid-11M-ABMIL'] = dict(_B, num='53a', recipe={**_FINAL, 'lespool': 'abmil'})
MODELS['LeafHybrid-11M-CAMPOOL'] = dict(_B, num='53b', recipe={**_FINAL, 'lespool': 'cam'})
# 2026-11-21 E3 of the leaf-mask ablation: whole-plant field masks (plant_masks.py, data/masks_plant) for swap and leaf head
MODELS['LeafHybrid-11M-PLANT'] = dict(_B, num='56a', recipe={**_FINAL, 'bg_field': 'plant'})
# 2026-11-21 review round 5: LeafHybrid-Minimal = backbone + recipe + lesion pooling on backbone tokens (no leaf head) + crop head;
#   no lesion blocks, no MixStyle, no branch dropout (components without an established effect). Compare vs final and vs backbone.
MODELS['LeafHybrid-11M-MINIMAL'] = dict(_B, num='57a', recipe={**_FULL, 'leaf_scales': 2, 'lesion14': 5.0, 'crophead': 1})
# 2026-11-26 single-component ablation of the FINAL model (user: ablate every component of the final architecture, not Minimal).
#   Already available from the final model: lesion pooling (B-CROP), crop head (B-LESION), leaf head (NOLEAF-LESCROP).
#   New: lesion blocks (59a), branch dropout (59b), MixStyle (59c), leaf-mask supervision of the scorers (59d, lambda = 0).
MODELS['LeafHybrid-11M-F-NOMS'] = dict(_B, num='59a', recipe={**_FINAL, 'ms': 0})
MODELS['LeafHybrid-11M-F-NOFD'] = dict(_B, num='59b', recipe={**_FINAL, 'fuse_drop': 0.0})
MODELS['LeafHybrid-11M-F-NOMIX'] = dict(_B, num='59c', recipe={**_FINAL, 'mixstyle': 0})
MODELS['LeafHybrid-11M-F-LAM0'] = dict(_B, num='59d', recipe={**_FINAL, 'leaf_lambda': 0.0})
MODELS['EfficientNet-B0-BGF-V3'] = dict(num='36c', timm='efficientnet_b0.ra_in1k', kw={'drop_path_rate': 0.0}, bs=128, cross=True, recipe=dict(_FULL))
STEP2 = [t for t, m in MODELS.items() if m['num'].startswith('13')]

SOURCES = ['plantvillage', 'plantcity', 'plantdoc']
STAGES = {
    1: [('split_indomain', [42]), ('split_indomain_plantcity', [42]), ('split_indomain_plantdoc', [42])],
    2: [('split_lodo_plantdoc', [42, 43, 44]), ('split_lodo_plantcity', [42, 43, 44]), ('split_lodo_plantvillage', [42, 43, 44])],
    3: [(f'split_xfer_{a}_to_{b}', [42, 43, 44]) for a in SOURCES for b in SOURCES if a != b],
}
SPLIT_ORDER = [c for st in (1, 2, 3) for c, _ in STAGES[st]]

# ============================================================================================================
# Shared hyper-parameters (identical for every model, as in the notebooks)
# ============================================================================================================
IMG_SIZE           = 224
HEAD_EPOCHS        = 3       # phase 1: head only
MAX_EPOCHS         = 30      # phase 2: full fine-tune, upper bound
PATIENCE           = 5       # early stopping on val loss
LR_HEAD_PHASE1     = 1e-3
LR_HEAD            = 1e-4
LR_BACKBONE        = 1e-5
WEIGHT_DECAY       = 0.05
WARMUP_EPOCHS      = 1
LABEL_SMOOTHING    = 0.1
CLASS_WEIGHT_POWER = 0.5     # class weight ∝ n^-0.5
TTA_FLIP           = True
AMP                = True    # fp16 autocast
GRAD_CLIP          = 1.0
SAVE_CHECKPOINTS   = True    # per-epoch resume checkpoints + best weights (also in --smoke)
DROP_LABEL_SUSPECTS = False  # True drops kNN-audit suspects from train/val (never test); keep the same for every model
KD_TEMPERATURE     = 2.0     # distillation (recipe kd): loss = (1 - a) * CE + a * T^2 * KL(teacher_T || student_T)
KD_ALPHA           = 0.5
PROTO_LAMBDA       = 0.1     # recipe proto: loss += lambda * prototype contrastive loss (paper's best: 0.1, m 0.99, tau 0.8)
PROTO_M            = 0.99
PROTO_TAU          = 0.8
SSD_LAMBDA         = 1.0     # recipe ssd: loss = mean CE of both views + lambda * relation consistency (not in the paper)

# filled in by main()
PROTOCOL = 'shared'
MODEL_TAG = TIMM_NAME = ''
MODEL_KW = {}
LEAF_LAMBDA        = 0.5     # recipe leaf: loss += lambda * BCE(token leaf score, leaf share of the patch), see leafhead.py
EMA_EPOCHS         = 2       # recipe ema: exponential moving average of the weights in phase 2, horizon ~2 epochs; validation, early stopping and test use the averaged weights
EMA = None             # recipe ema: averaged state of the current run (phase 2)
DANN_LAMBDA        = 0.1     # recipe dann: loss += lambda * (token-level + image-level dataset discrimination), Guo et al. 2025: 0.1
DOMAINS = []           # recipe dann: training datasets of the current run (index = domain label)
DOM_OFFSET = 1000      # recipe dann: the training set returns class + DOM_OFFSET * dataset index
COC_ALPHA          = 0.1     # recipe coc: loss += alpha * channel-orthogonal constraint (Gui et al. 2021: alpha 0.1)
SPECIES_LAMBDA     = 1.0     # recipe species: loss += lambda * CE(crop species from the 14x14 stage), as Gui et al. 2021
CLS2SP = None          # recipe species: class index -> species index of the current run (set_species)
N_SPECIES = 0
LEAF_BCE = None        # recipe leaf: mean scorer loss of the last training epoch (logged)
RECIPE = {}            # extra training recipe of the proposed-model variants (see MODELS)
TEACHER = None         # (frozen teacher, renormalize fn) during a distillation run
PROTO = None           # recipe proto: {'p': n x n logit prototypes, 'init': which classes have one}, reset every run
LABREL = None          # recipe labrel: tensor (training datasets x classes) of loss weights, set at the start of phase 2
LABREL_SRC = None      # recipe labrel: (image paths, class index, dataset index, eval transform) of the training set
FEATS = None           # recipe ssd: block outputs collected by forward hooks while training (None = not collecting)
OUT_ROOT = None        # results/ (teacher checkpoints are read from here, also in --smoke)
BATCH_SIZE = 64
NUM_WORKERS = 4
DATA = OUT = RES = CKPT = None
RESULTS_CSV = PERCLASS_CSV = None
SMOKE = False
EVAL_ONLY = False      # `evaluate` command: load saved best weights and test only, never train
MIN_STEPS = 0          # --min-steps: small training sets get more epochs (and proportionally more patience) so that
                       # MAX_EPOCHS x steps/epoch reaches at least this many updates; 0 = off (original protocol)
SESSION_HOURS = 23.0
T_START = time.time()

torch = nn = T = timm = None   # imported lazily so `compare` runs without a GPU stack


def log(*a, **kw):
    print(*a, **kw, flush=True)


def import_torch():
    global torch, nn, T, timm
    import torch as _torch, torch.nn as _nn, timm as _timm
    from torchvision import transforms as _T
    torch, nn, T, timm = _torch, _nn, _T, _timm
    torch.backends.cudnn.benchmark = True


def model_stages(tag):
    m = MODELS[tag]
    return m.get('stages', [1, 2, 3] if m['cross'] else [1])


def resolve_model(name):
    if name in MODELS:
        return name
    for tag, m in MODELS.items():
        if name.lower() in (tag.lower(), m['num'], f"{m['num']}_{tag}".lower()):
            return tag
    sys.exit(f'unknown model {name!r}. Choose from: {", ".join(MODELS)} (or their numbers 01-12, 10p, 11a-11e, 13a-13h, 15a-15c)')


@contextlib.contextmanager
def locked(path):
    if fcntl is None:
        yield
        return
    with open(f'{path}.lock', 'w') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


# ============================================================================================================
# Data: manifest_master.csv + folds.json + images/ (256 px cache made by notebook 00)
# ============================================================================================================
def images_complete(data_dir, man, n=None):
    paths = man.img_path if n is None else man.img_path.sample(min(n, len(man)), random_state=0)
    return all((data_dir / p).exists() for p in paths)


def read_manifest(data_dir):
    p = data_dir / 'manifest_master.csv'
    if not p.exists():
        sys.exit(f'{p} not found. Copy manifest_master.csv (and folds.json, images.zip) from notebook 00 into {data_dir}')
    return pd.read_csv(p, dtype={'md5': str, 'dhash': str}, low_memory=False)


def read_folds(data_dir, man):
    fj = data_dir / 'folds.json'
    if fj.exists():
        return json.load(open(fj))
    log('folds.json not found: rebuilding it from manifest_master.csv')
    folds = {}
    for c in [c for c in man.columns if c.startswith('split_') and c != 'split_original']:
        s = man[c]
        test_src = man.source[s == 'test'].mode()[0]
        present = sorted(man.label[s == 'test'].unique())
        total = man.label[man.source == test_src].nunique()
        folds[c] = {'train_sources': sorted(man.source[s.isin(['train', 'val'])].unique()), 'test_source': test_src,
                    'classes': sorted(man.label[s == 'train'].unique()),
                    'n_train': int((s == 'train').sum()), 'n_val': int((s == 'val').sum()), 'n_test': int((s == 'test').sum()),
                    'test_classes_present': present, 'test_source_classes_total': total,
                    'coverage': f'{len(present)}/{total}',
                    'test_images_usable': f'{int((s == "test").sum())}/{int((man.source == test_src).sum())}'}
    return folds


_RAW_ROOTS = []


def _locate(p):
    # orig_path was recorded on Kaggle (/kaggle/input/...): find the longest tail of it under one of the raw roots
    if os.path.exists(p):
        return p
    parts = Path(p).parts
    for k in range(1, len(parts) - 1):
        for r in _RAW_ROOTS:
            q = r / Path(*parts[k:])
            if q.exists():
                return str(q)
    return None


def _resize(args):
    from PIL import Image, ImageOps, ImageFile
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    src, dst = args
    if not os.path.exists(dst):
        im = ImageOps.exif_transpose(Image.open(src)).convert('RGB')
        w, h = im.size
        k = 256 / min(w, h)
        if k < 1:
            im = im.resize((max(1, round(w * k)), max(1, round(h * k))), Image.BICUBIC)
        im.save(dst, 'JPEG', quality=95)


def prepare_images(data_dir, raw_root, workers):
    man = read_manifest(data_dir)
    if images_complete(data_dir, man):
        log(f'images/ complete: {len(man):,} images under {data_dir / "images"}')
        return
    z = data_dir / 'images.zip'
    if z.exists():
        log(f'extracting {z} ...')
        with zipfile.ZipFile(z) as f:
            f.extractall(data_dir)
        if not (data_dir / 'images').is_dir():            # zip with an extra top folder
            inner = next((d for d in data_dir.rglob('images') if d.is_dir()), None)
            if inner is not None:
                shutil.move(str(inner), str(data_dir / 'images'))
    if not images_complete(data_dir, man) and raw_root:
        from multiprocessing import Pool
        from tqdm import tqdm
        log(f'rebuilding the 256 px cache from the raw datasets under {raw_root} ...')
        rr = Path(raw_root)
        _RAW_ROOTS[:] = [rr] + [p for p in rr.glob('*') if p.is_dir()] + [p for p in rr.glob('*/*') if p.is_dir()]
        src = [_locate(p) for p in tqdm(man.orig_path.astype(str), desc='locating originals', mininterval=30)]
        n_miss = sum(s is None for s in src)
        if n_miss:
            sys.exit(f'{n_miss:,} original images not found under {raw_root}. Put the PlantVillage, PlantDoc and PlantCity '
                     'datasets there with their Kaggle folder layout, or use images.zip from notebook 00 instead.')
        (data_dir / 'images').mkdir(parents=True, exist_ok=True)
        jobs = [(s, str(data_dir / d)) for s, d in zip(src, man.img_path)]
        with Pool(workers) as pool:
            list(tqdm(pool.imap_unordered(_resize, jobs, chunksize=64), total=len(jobs), desc='resizing', mininterval=30))
    missing = int((~man.img_path.map(lambda p: (data_dir / p).exists())).sum())
    if missing:
        sys.exit(f'{missing:,} images still missing under {data_dir / "images"}. Put images.zip (output of notebook 00) '
                 f'in {data_dir}, or pass --raw-root with the three raw datasets.')
    log(f'images/ ready: {len(man):,} images')


# ============================================================================================================
# Background swap (recipe bg): PlantVillage leaves are photographed on one plain background (grey, blue or black),
# which a model can use as a shortcut. A leaf mask is computed once per image (cached in data/masks/), and during
# training the leaf is pasted onto a new background. Only lab images are swapped; field photos keep theirs.
# ============================================================================================================
BG_SOURCES = ['plantvillage']
BG_ACCEPT = {}      # class -> share of its lab images with a usable leaf mask (set by ensure_masks)
FIELD_ACCEPT = {}   # (source, class) -> share of its field photos with a usable DSAL mask (recipe bg_field)
BG_COVER = {}       # 'lab' -> share of all lab images with a usable leaf mask (recipe bg_eq=0)
FIELD_COVER = {}    # source -> share of its field photos with a usable mask (recipe bg_eq=0)


def bg_flat():
    """recipe bg_eq=0: plain fixed-rate swap (ablation of the class equalization)."""
    return str(RECIPE.get('bg_eq', 1)) in ('0', 'False', 'false')


def leaf_mask(rgb):
    """Leaf mask for lab photos: the background is one uniform, non-green colour touching the image border; shadows
    keep its tint. Everything else (leaf, lesions, stem) is foreground. Returns a bool HxW mask, or None when the mask
    is not trustworthy (leaf fills the frame, border not uniform, part of the leaf cut away)."""
    from scipy import ndimage as ndi
    a = rgb.astype(np.float32) / 255
    mx = a.max(2)
    chroma = a / a.sum(2, keepdims=True).clip(1e-3)
    dark = mx < 0.13
    b = np.zeros(mx.shape, bool); b[[0, -1], :] = True; b[:, [0, -1]] = True
    lit = b & ~dark
    ref = np.median(chroma[lit], 0) if lit.sum() > 0.2 * b.sum() else np.array([1 / 3] * 3)
    if ref[1] > max(ref[0], ref[2]) + 0.02:
        return None                                    # border is green: the leaf fills the frame
    dc = np.abs(chroma - ref).sum(2)
    cand = (dc < 0.07) | dark
    if (cand & b).sum() < 0.5 * b.sum():
        return None                                    # border is not one uniform colour
    cand = ndi.binary_opening(cand, iterations=1)
    lab, _ = ndi.label(cand)
    touch = np.unique(lab[b & cand]); touch = touch[touch > 0]
    fg = ndi.binary_fill_holes(ndi.binary_opening(~np.isin(lab, touch), iterations=2))
    lab, n = ndi.label(fg)
    if n == 0:
        return None
    fg = ndi.binary_fill_holes(lab == 1 + np.argmax(ndi.sum(fg, lab, range(1, n + 1))))
    if not 0.12 < fg.mean() < 0.90:
        return None
    bg = ~fg
    if ((dc[bg] > 0.10) & ~dark[bg]).mean() > 0.06:   # background holds off-tint pixels: part of the leaf was cut
        return None
    return fg


def _mask_one(args):
    from PIL import Image
    src, dst = args
    m = leaf_mask(np.asarray(Image.open(src).convert('RGB')))
    if m is None:
        return False
    tmp = dst + '.tmp.png'
    Image.fromarray(m.astype(np.uint8) * 255).save(tmp)
    os.replace(tmp, dst)
    return True


def ensure_masks(man, workers):
    """Leaf masks of every lab image, once (data/masks/<md5>.png + index.csv). Returns {img_path: mask path}."""
    mdir = DATA / 'masks'; mdir.mkdir(exist_ok=True)
    idx_path = mdir / 'index.csv'
    rows = man[man.source.isin(BG_SOURCES)].drop_duplicates('img_path')
    with locked(idx_path):
        idx = pd.read_csv(idx_path, dtype={'md5': str}) if idx_path.exists() else pd.DataFrame(columns=['img_path', 'md5', 'ok'])
        todo = rows[~rows.img_path.isin(set(idx.img_path))]
        if len(todo):
            from multiprocessing import Pool
            log(f'computing leaf masks for {len(todo):,} lab images ({workers} workers) ...')
            jobs = [(str(DATA / p), str(mdir / f'{h}.png')) for p, h in zip(todo.img_path, todo.md5)]
            with Pool(max(1, workers)) as pool:
                ok = pool.map(_mask_one, jobs, chunksize=64)
            idx = pd.concat([idx, pd.DataFrame({'img_path': todo.img_path.values, 'md5': todo.md5.values, 'ok': ok})],
                            ignore_index=True)
            idx.to_csv(idx_path, index=False)
    idx = idx[idx.ok.astype(bool)]
    acc = rows.assign(ok=rows.img_path.isin(set(idx.img_path))).groupby('label').ok.mean()
    BG_ACCEPT.clear(); BG_ACCEPT.update(acc.to_dict())
    BG_COVER['lab'] = float(rows.img_path.isin(set(idx.img_path)).mean())
    target = RECIPE['bg']
    t = pd.DataFrame({'mask %': (acc * 100).round(0),
                      'p(swap | leaf mask)': [round(bg_probs(c, True), 2) for c in acc.index],
                      'p(swap | strip mask)': [round(bg_probs(c, False), 2) for c in acc.index]})
    t['effective %'] = ((acc * t['p(swap | leaf mask)'] + (1 - acc) * t['p(swap | strip mask)']) * 100).round(0)
    if bg_flat():
        log(f'leaf masks usable for {len(idx):,}/{len(rows):,} lab images. ABLATION bg_eq=0: every image with a mask is swapped with '
            f'the same probability {min(1, target / BG_COVER["lab"]):.2f} (overall {target:.0%} of lab images), no strip top-up, so the '
            f'share per class follows mask availability (effective %: {t["effective %"].min():.0f}-{t["effective %"].max():.0f}):\n{t.to_string()}')
    else:
        log(f'leaf masks usable for {len(idx):,}/{len(rows):,} lab images. Every class gets new backgrounds on {target:.0%} of '
            f'its lab images (frame-filling leaves via a strip mask where leaf masks are too few):\n{t.to_string()}')
    out = {p: str(mdir / f'{h}.png') for p, h in zip(idx.img_path, idx.md5)}
    if RECIPE.get('bg_field'):
        out.update(field_masks(man))
    return out


def field_masks(man):
    """recipe bg_field: DSAL masks of the field photos (made offline by dsal_masks.py). Returns {img_path: mask path}."""
    ddir = DATA / {'v3': 'masks_v3', 'unet': 'masks_unet', 'dlv3': 'masks_dlv3', 'plant': 'masks_plant'}.get(RECIPE['bg_field'], 'masks_dsal')
    if not (ddir / 'index.csv').exists():
        sys.exit(f'recipe bg_field needs {ddir}/index.csv: run  qsub jobs/16_dsal_masks.pbs  (or 20_mask_v3.pbs) first')
    suffix = {'fg': '_fg', 'center': '', 'v3': '', 'unet': '', 'dlv3': '', 'plant': ''}[RECIPE['bg_field']]
    d = pd.read_csv(ddir / 'index.csv', dtype={'md5': str}).drop_duplicates('md5', keep='last')
    d = d[d.ok.astype(bool) & ~d.source.isin(BG_SOURCES)]
    rows = man[~man.source.isin(BG_SOURCES)].drop_duplicates('img_path')
    have = set(d.md5)
    acc = rows.assign(ok=rows.md5.isin(have)).groupby(['source', 'label']).ok.mean()
    FIELD_ACCEPT.clear(); FIELD_ACCEPT.update(acc.to_dict())
    FIELD_COVER.clear(); FIELD_COVER.update(rows.assign(ok=rows.md5.isin(have)).groupby('source').ok.mean().to_dict())
    log(f"field masks (DSAL, {RECIPE['bg_field']}) usable for {rows.md5.isin(have).sum():,}/{len(rows):,} field photos; "
        f"per source: {rows.assign(ok=rows.md5.isin(have)).groupby('source').ok.mean().round(2).to_dict()}")
    m = rows[rows.md5.isin(have)]
    return {p: str(ddir / f'{h}{suffix}.png') for p, h in zip(m.img_path, m.md5)}


def field_prob(source, label, has_mask):
    """Swap probability of a field photo: RECIPE['bg'] of each (source, class), all from photos with a mask (no strip
    top-up: a field photo without a mask keeps its own background), so swapping stays class-equalized where possible."""
    if bg_flat():
        cov = FIELD_COVER.get(source, 0.0)
        return min(1.0, RECIPE['bg'] / cov) if has_mask and cov > 0 else 0.0
    acc = FIELD_ACCEPT.get((source, label), 0.0)
    return min(1.0, RECIPE['bg'] / acc) if has_mask and acc > 0 else 0.0


def strip_mask(im):
    """Mask for a leaf that fills the frame (no background to cut away, e.g. PlantVillage healthy corn): a tapered
    leaf-shaped strip along the dominant vein direction, so the rest of the frame can get a new background."""
    from PIL import Image
    g = np.asarray(im.convert('L').resize((64, 64)), np.float32)
    gy, gx = np.gradient(g)
    theta = 0.5 * np.arctan2(2 * (gx * gy).mean(), (gx * gx).mean() - (gy * gy).mean())   # dominant gradient direction
    d = theta + np.pi / 2 + np.random.uniform(-0.15, 0.15)                               # veins run across it
    W, H = im.size
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cx, cy = W * np.random.uniform(0.4, 0.6), H * np.random.uniform(0.4, 0.6)
    across = np.abs(-(xx - cx) * np.sin(d) + (yy - cy) * np.cos(d))
    along = ((xx - cx) * np.cos(d) + (yy - cy) * np.sin(d)) / max(W, H) + 0.5           # 0..1 along the strip
    half = min(W, H) * np.random.uniform(0.22, 0.38) * (1 - np.random.uniform(0, 0.4) * along.clip(0, 1))
    return Image.fromarray(((across < half) * 255).astype(np.uint8))


def bg_probs(label, has_mask):
    """Swap probability of one lab image so that every class gets a new background on the same share RECIPE['bg'] of
    its lab images: images with a leaf mask first, then frame-filling images (strip mask) make up any shortfall."""
    target, acc = RECIPE['bg'], BG_ACCEPT.get(label, 0.0)
    if bg_flat():
        cov = BG_COVER.get('lab', 0.0)
        return (min(1.0, target / cov) if cov > 0 else 0.0) if has_mask else 0.0
    p_mask = min(1.0, target / acc) if acc > 0 else 0.0
    if has_mask:
        return p_mask
    short = target - acc * p_mask
    return min(1.0, short / (1 - acc)) if short > 1e-9 and acc < 1 else 0.0


def random_background(size, bg_paths):
    """A new background: half the time a heavily blurred crop of another training image (real colours and clutter,
    no readable disease), otherwise multi-scale noise in a random field-like colour (foliage, soil, sky, grey)."""
    import colorsys
    from PIL import Image, ImageFilter
    w, h = size
    if bg_paths and np.random.rand() < 0.5:
        im = Image.open(bg_paths[np.random.randint(len(bg_paths))]).convert('RGB')
        W, H = im.size; s = np.random.uniform(0.3, 1.0)
        cw, ch = max(8, int(W * s)), max(8, int(H * s))
        x0, y0 = np.random.randint(0, W - cw + 1), np.random.randint(0, H - ch + 1)
        im = im.crop((x0, y0, x0 + cw, y0 + ch)).resize((w, h), Image.BILINEAR)
        return im.filter(ImageFilter.GaussianBlur(np.random.uniform(3, 10)))
    noise = np.zeros((h, w), np.float32)
    for k, wt in [(4, 1.0), (8, 0.6), (16, 0.35), (48, 0.2)]:
        n = (np.random.rand(k, k) * 255).astype(np.uint8)
        noise += wt * np.asarray(Image.fromarray(n).resize((w, h), Image.BICUBIC), np.float32) / 255
    noise = (noise - noise.mean()) / (noise.std() + 1e-6)
    hue = np.random.choice([np.random.uniform(0.17, 0.42), np.random.uniform(0.04, 0.12),
                            np.random.uniform(0.52, 0.66), np.random.rand()], p=[0.4, 0.3, 0.15, 0.15])
    base = np.array(colorsys.hsv_to_rgb(hue, np.random.uniform(0.1, 0.7), np.random.uniform(0.25, 0.9)), np.float32)
    tint = np.array(colorsys.hsv_to_rgb((hue + np.random.uniform(-0.08, 0.08)) % 1, np.random.uniform(0.1, 0.7),
                                        np.random.uniform(0.25, 0.9)), np.float32)
    t = (0.5 + np.random.uniform(0.2, 0.5) * noise).clip(0, 1)[..., None]   # blend of two colours, blotchy
    img = base * (1 - t) + tint * t
    return Image.fromarray((img.clip(0, 1) * 255).astype(np.uint8))


# ============================================================================================================
# PlantXViT (notebook 10): rebuilt from the paper, 850,500 parameters for 4 classes
# ============================================================================================================
KERAS_VGG16_URL = ('https://storage.googleapis.com/tensorflow/keras-applications/vgg16/'
                   'vgg16_weights_tf_dim_ordering_tf_kernels_notop.h5')
CAFFE_MEAN_RGB = [123.68 / 255, 116.779 / 255, 103.939 / 255]   # keras "caffe" preprocessing as a Normalize on RGB
CAFFE_STD = [1 / 255] * 3
PLANTXVIT_DROPOUT = 0.1        # assumption: Keras ViT example default
VGG_WEIGHTS = 'keras'          # 'keras' (as in the paper) | 'torchvision' | None


def define_plantxvit():
    import torch.nn.functional as F

    def glorot_(w):
        rf = w[0][0].numel() if w.dim() > 2 else 1
        lim = math.sqrt(6 / ((w.shape[0] + w.shape[1]) * rf))
        nn.init.uniform_(w, -lim, lim)

    class ConvReLU(nn.Conv2d):
        def __init__(self, cin, cout, k):
            super().__init__(cin, cout, k, padding='same')

        def forward(self, x):
            return F.relu(super().forward(x))

    class InceptionV7(nn.Module):
        def __init__(self, cin=128, f=128):
            super().__init__()
            fact = lambda: [ConvReLU(f, f, (3, 1)), ConvReLU(f, f, (1, 3))]
            self.b1 = ConvReLU(cin, f, 1)
            self.b2 = nn.Sequential(ConvReLU(cin, f, 1), *fact())
            self.b3 = nn.Sequential(ConvReLU(cin, f, 1), *fact(), *fact())
            self.b4 = nn.Sequential(nn.MaxPool2d(3, stride=1, padding=1), ConvReLU(cin, f, 1))

        def forward(self, x):
            return torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], 1)

    class KerasMHA(nn.Module):
        def __init__(self, dim, heads, key_dim, drop):
            super().__init__()
            self.h, self.k = heads, key_dim
            self.q = nn.Linear(dim, heads * key_dim)
            self.kp = nn.Linear(dim, heads * key_dim)
            self.v = nn.Linear(dim, heads * key_dim)
            self.o = nn.Linear(heads * key_dim, dim)
            self.drop = nn.Dropout(drop)

        def forward(self, x):
            B, N, _ = x.shape
            split = lambda t: t.view(B, N, self.h, self.k).transpose(1, 2)
            q, k, v = split(self.q(x)), split(self.kp(x)), split(self.v(x))
            a = self.drop((q @ k.transpose(-2, -1) / math.sqrt(self.k)).softmax(-1))
            return self.o((a @ v).transpose(1, 2).reshape(B, N, self.h * self.k))

    class TransformerBlock(nn.Module):
        def __init__(self, dim, heads, drop):
            super().__init__()
            self.n1, self.n2 = nn.LayerNorm(dim, eps=1e-6), nn.LayerNorm(dim, eps=1e-6)
            self.attn = KerasMHA(dim, heads, dim, drop)
            self.fc1, self.fc2 = nn.Linear(dim, 2 * dim), nn.Linear(2 * dim, dim)
            self.drop = nn.Dropout(drop)

        def forward(self, x):
            x = x + self.attn(self.n1(x))
            h = self.drop(F.gelu(self.fc1(self.n2(x))))
            return x + self.drop(F.gelu(self.fc2(h)))

    class PlantXViT(nn.Module):
        def __init__(self, n_cls, patch=5, dim=16, depth=4, heads=4, drop=0.1, vgg_weights='keras', img_size=224):
            super().__init__()
            self.vgg = nn.Sequential(ConvReLU(3, 64, 3), ConvReLU(64, 64, 3), nn.MaxPool2d(2),
                                     ConvReLU(64, 128, 3), ConvReLU(128, 128, 3), nn.MaxPool2d(2))
            self.inception = InceptionV7(128, 128)
            self.patch, self.n_side = patch, (img_size // 4) // patch
            self.proj = nn.Linear(patch * patch * 512, dim)
            self.pos = nn.Embedding(self.n_side ** 2, dim)
            self.blocks = nn.Sequential(*[TransformerBlock(dim, heads, drop) for _ in range(depth)])
            self.norm = nn.LayerNorm(dim, eps=1e-6)
            self.head = nn.Linear(dim, n_cls)
            for m in self.modules():
                if isinstance(m, (nn.Conv2d, nn.Linear)):
                    glorot_(m.weight); nn.init.zeros_(m.bias)
            nn.init.uniform_(self.pos.weight, -0.05, 0.05)
            if vgg_weights:
                self.load_vgg(vgg_weights)

        def load_vgg(self, which):
            convs = [m for m in self.vgg if isinstance(m, nn.Conv2d)]
            if which == 'torchvision':
                import torchvision
                tv = [m for m in torchvision.models.vgg16(weights='IMAGENET1K_V1').features[:10] if isinstance(m, nn.Conv2d)]
                for m, t in zip(convs, tv):
                    m.load_state_dict(t.state_dict())
            elif which == 'keras':
                import h5py
                path = Path(torch.hub.get_dir()) / 'keras_vgg16_notop.h5'
                if not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    torch.hub.download_url_to_file(KERAS_VGG16_URL, str(path))
                with h5py.File(path, 'r') as f:
                    for m, name in zip(convs, ['block1_conv1', 'block1_conv2', 'block2_conv1', 'block2_conv2']):
                        ds = []
                        f[name].visititems(lambda k, v: ds.append(v[()]) if isinstance(v, h5py.Dataset) else None)
                        kernel, bias = next(d for d in ds if d.ndim == 4), next(d for d in ds if d.ndim == 1)
                        m.weight.data.copy_(torch.from_numpy(kernel).permute(3, 2, 0, 1))
                        m.bias.data.copy_(torch.from_numpy(bias))
                convs[0].weight.data = convs[0].weight.data[:, [2, 1, 0]].contiguous()   # BGR -> RGB
            else:
                raise ValueError(f'VGG_WEIGHTS must be "keras", "torchvision" or None, not {which!r}')

        def get_classifier(self):
            # every layer that is NOT pretrained (trained alone in phase 1, head lr in phase 2)
            return nn.ModuleList([self.inception, self.proj, self.pos, self.blocks, self.norm, self.head])

        def forward(self, x):
            x = self.inception(self.vgg(x))
            p, n = self.patch, self.n_side
            x = x[:, :, :n * p, :n * p]
            B, C = x.shape[:2]
            x = x.reshape(B, C, n, p, n, p).permute(0, 2, 4, 3, 5, 1).reshape(B, n * n, p * p * C)
            x = self.proj(x) + self.pos.weight
            x = self.norm(self.blocks(x))
            return self.head(x.mean(1))

    n = sum(p.numel() for p in PlantXViT(4, vgg_weights=None).parameters())
    assert n == 850_500, f'{n:,} parameters, the paper reports 850,500 for 4 classes'
    return PlantXViT


_PLANTXVIT = None


def build_model(n_cls, pretrained=True):
    """Returns (model, mean, std): the model's own normalization (CLIP differs from ImageNet)."""
    global _PLANTXVIT
    if not TIMM_NAME:
        if _PLANTXVIT is None:
            _PLANTXVIT = define_plantxvit()
        model = _PLANTXVIT(n_cls, drop=PLANTXVIT_DROPOUT, vgg_weights=VGG_WEIGHTS if pretrained else None, img_size=IMG_SIZE)
        if VGG_WEIGHTS == 'keras':
            return model, CAFFE_MEAN_RGB, CAFFE_STD
        return model, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    from timm.data import resolve_data_config
    model = timm.create_model(TIMM_NAME, pretrained=pretrained, num_classes=n_cls, **MODEL_KW)
    cfg = resolve_data_config({}, model=model)
    if any(RECIPE.get(k) for k in ('leaf', 'ms', 'species', 'prune', 'coc', 'mixstyle', 'cropmix', 'dann', 'lesion14', 'crophead')):   # leafhead.py
        import leafhead
        model = leafhead.wrap_recipe(model, RECIPE, N_SPECIES or 1, len(DOMAINS))
        if RECIPE.get('crophead'):
            model.set_crop_map(CLS2SP)
    if RECIPE.get('lora'):
        add_lora(model, int(RECIPE['lora']), float(RECIPE.get('lora_alpha', 16)))
    return model, cfg['mean'], cfg['std']


def add_lora(model, r, alpha):
    """recipe lora (reviewer baseline, after Devi et al. 2026): low-rank adapters on the qkv projection of every attention
    block, W x + (alpha / r) * B A x with A (r x in, Kaiming) and B (out x r, zeros), so training starts at the pretrained model.
    The pretrained weights stay frozen; only the adapters and the classifier train (adapters at the head learning rate)."""
    class LoRALinear(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            self.A = nn.Parameter(torch.empty(r, base.in_features)); nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
            self.B = nn.Parameter(torch.zeros(base.out_features, r))
            self.scale = alpha / r
        def forward(self, x):
            return self.base(x) + (x @ self.A.t() @ self.B.t()) * self.scale
    mods = []
    for blk in model.blocks:
        blk.attn.qkv = LoRALinear(blk.attn.qkv); mods.append(blk.attn.qkv)
    model._lora = mods
    model.fast_modules = lambda: [nn.ParameterList([m.A, m.B]) for m in mods]   # head learning rate in param_groups
    return model


def needs_mask():
    """The model takes the leaf mask as a 4th input channel in training (leaf-aware head, leaf-guided pruning)."""
    return bool(RECIPE.get('leaf') or RECIPE.get('cropmix')
                or (RECIPE.get('prune') and RECIPE.get('prune_score', 'leaf') == 'leaf'))


def set_species(classes):
    """recipe species: the crop of a class is the part of its name before the first '__' (Tomato__late_blight)."""
    global CLS2SP, N_SPECIES
    sp = sorted({c.split('__')[0] for c in classes})
    CLS2SP, N_SPECIES = [sp.index(c.split('__')[0]) for c in classes], len(sp)
    return sp


def zoom_out(im, m, lo, hi=1.0):
    """recipe zoom ("leaf resizing" of Gui et al. 2021): the leaf is shrunk to lo..1 of the frame and placed at a
    random position; the caller fills the rest with a new background. Zoom-in is the random crop that follows."""
    from PIL import Image
    s = np.random.uniform(lo, hi)
    W, H = im.size
    w, h = max(8, int(round(W * s))), max(8, int(round(H * s)))
    if w >= W and h >= H:
        return im, m
    x0, y0 = np.random.randint(0, W - w + 1), np.random.randint(0, H - h + 1)
    im2, m2 = Image.new('RGB', (W, H)), Image.new('L', (W, H), 0)
    im2.paste(im.resize((w, h), Image.BICUBIC), (x0, y0)); m2.paste(m.resize((w, h), Image.BILINEAR), (x0, y0))
    return im2, m2


def add_leaves(im, m, others, lo):
    """recipe multi: field photos show several leaves of a plant. Up to three more leaves of the SAME class (image,
    mask pairs) are shrunk and pasted over the scene; returns the scene and the union of the leaf masks."""
    from PIL import Image, ImageChops
    for im2, m2 in others:
        if m2.size != im2.size:
            m2 = m2.resize(im2.size, Image.NEAREST)
        if im2.size != im.size:
            im2, m2 = im2.resize(im.size, Image.BICUBIC), m2.resize(im.size, Image.NEAREST)
        im2, m2 = zoom_out(im2, m2, lo, 0.75)
        im = Image.composite(im2, im, m2)
        m = ImageChops.lighter(m, m2)
    return im, m


def crop_mix(x, y, p):
    """recipe cropmix: half of all cross-dataset errors are "right crop, wrong disease". For a share p of the images,
    a random box of another image of the SAME crop but a DIFFERENT disease is pasted where both images show leaf
    (4th input channel = leaf mask), so lesions of two diseases sit on one leaf. Returns the mixed batch, the second
    label and its weight (pasted share of the leaf); weight 0 = image unchanged."""
    B, _, H, W = x.shape
    sp = torch.as_tensor(CLS2SP, device=y.device)[y]
    lam, y2 = torch.zeros(B, device=x.device), y.clone()
    src = x.clone()
    for i in torch.nonzero(torch.rand(B, device=x.device) < p).flatten().tolist():
        cand = torch.nonzero((sp == sp[i]) & (y != y[i])).flatten()
        if not len(cand):
            continue
        j = cand[torch.randint(len(cand), (1,)).item()].item()
        r = np.sqrt(np.random.uniform(0.15, 0.6))                          # box = 15-60 % of the frame
        bh, bw = max(8, int(H * r)), max(8, int(W * r))
        y0, x0 = np.random.randint(0, H - bh + 1), np.random.randint(0, W - bw + 1)
        mi, mj = src[i, 3, y0:y0 + bh, x0:x0 + bw] > 0.5, src[j, 3, y0:y0 + bh, x0:x0 + bw] > 0.5
        both, leaf = mi & mj, (src[i, 3] > 0.5).sum()
        if both.sum() < 64 or leaf < 64:                                   # no mask (-1) or hardly any overlap
            continue
        x[i, :3, y0:y0 + bh, x0:x0 + bw] = torch.where(both, src[j, :3, y0:y0 + bh, x0:x0 + bw], src[i, :3, y0:y0 + bh, x0:x0 + bw])
        lam[i], y2[i] = (both.sum() / leaf).clamp(max=0.9), y[j]
    return x, y2, lam


def apply_protocol():
    """PlantXViT-paper: the paper's training recipe (Sec. 3) instead of the shared one."""
    global MAX_EPOCHS, PATIENCE, HEAD_EPOCHS, LABEL_SMOOTHING, CLASS_WEIGHT_POWER, TTA_FLIP, AMP, GRAD_CLIP
    if PROTOCOL == 'paper':
        MAX_EPOCHS, PATIENCE, HEAD_EPOCHS = 50, 10, 0      # 50 / 10 are assumptions: the paper gives no numbers
        LABEL_SMOOTHING, CLASS_WEIGHT_POWER, TTA_FLIP = 0.0, 0.0, False
        AMP, GRAD_CLIP = False, None                       # fp32, no clipping (Keras defaults)
    if MODEL_TAG == 'PlantXViT':
        # fp16 overflows here (0-255 inputs, no norm layers before the transformer): loss went NaN on PlantCity/PlantDoc
        AMP = False


# ============================================================================================================
# Training helpers
# ============================================================================================================
def seed_everything(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


class ImgDS:
    # top-level (picklable) so DataLoader workers also work where they are spawned, not forked
    def __init__(self, paths, y, tf, field=None):
        # tf may be a pair (lab_tf, field_tf) (recipe aug=field): field[i] picks the transform of image i
        self.p, self.y, self.tf, self.field = paths, y, tf, field

    def __len__(self):
        return len(self.p)

    def tf_for(self, i):
        return self.tf[int(self.field[i])] if isinstance(self.tf, tuple) else self.tf

    def __getitem__(self, i):
        from PIL import Image, ImageFile
        ImageFile.LOAD_TRUNCATED_IMAGES = True
        return self.tf_for(i)(Image.open(self.p[i]).convert('RGB')), self.y[i]


class BgSwapDS(ImgDS):
    """Training set with background swap: an image with a leaf mask gets a new background with probability p."""
    def __init__(self, paths, y, tf, masks, bg_paths, probs, field=None, leaf=False, zoom=None, multi=None, srcs=None, names=None, ext=None):
        super().__init__(paths, y, tf, field)
        self.ext = ext or {}       # recipe_ext.py additions (xsrc, swapcons, lestrans, leaffda); empty = unchanged behaviour
        if self.ext:
            if not leaf:
                raise ValueError('recipe_ext additions need the leaf-mask input (leaf recipe)')
            self.src, self.names = list(srcs), list(names)
            has = [bool(x) for x in masks]
            self.lab_pool = [i for i in range(len(paths)) if has[i] and self.src[i] in BG_SOURCES]
            self.field_pool = [i for i in range(len(paths)) if has[i] and self.src[i] not in BG_SOURCES]
            self.by_src = {}
            for i in range(len(paths)):
                if has[i]:
                    self.by_src.setdefault(self.src[i], []).append(i)
            self.healthy = {}
            for i in range(len(paths)):
                # PlantDoc 'healthy' contains fruit photos and drawings (class sheets), so it gives no recipients
                if has[i] and self.names[i].endswith('healthy') and self.src[i] != 'plantdoc':
                    self.healthy.setdefault(self.names[i].split('__')[0], []).append(i)
        self.m, self.bg, self.prob = masks, bg_paths, probs      # per-image swap probability (class-equalized)
        self.leaf = leaf     # recipe leaf: also return the leaf mask (4th channel), cropped and flipped with the image
        self.zoom = zoom     # recipe zoom: a swapped leaf is also shrunk to zoom..1 of the frame (zoom_out)
        self.multi = multi   # recipe multi: share of swapped images that get 1-3 more leaves of the same class
        self.by = {}         # class -> images with a leaf mask (donors of the extra leaves)
        if multi:
            for i, (c, mk) in enumerate(zip(y, masks)):
                if mk:
                    self.by.setdefault(int(c), []).append(i)

    def scene(self, i, im, m):
        """Shrinks the leaf (zoom) and adds same-class leaves (multi) before the new background is put in."""
        from PIL import Image
        if self.zoom:
            im, m = zoom_out(im, m, self.zoom)
        pool = self.by.get(int(self.y[i]), [])
        if self.multi and pool and np.random.rand() < self.multi:
            js = [pool[np.random.randint(len(pool))] for _ in range(np.random.randint(1, 4))]
            others = [(Image.open(self.p[j]).convert('RGB'), Image.open(self.m[j]).convert('L')) for j in js]
            im, m = add_leaves(im, m, others, self.zoom or 0.4)
        return im, m

    def __getitem__(self, i):
        from PIL import Image, ImageFile, ImageFilter
        ImageFile.LOAD_TRUNCATED_IMAGES = True
        im = Image.open(self.p[i]).convert('RGB')
        if self.leaf:
            m = Image.open(self.m[i]).convert('L') if self.m[i] else None
            if m is not None and m.size != im.size:
                m = m.resize(im.size, Image.NEAREST)
            if self.ext:
                return self.ext_item(i, im, m)
            if self.prob[i] and np.random.rand() < self.prob[i]:
                if m is None:
                    m = strip_mask(im)       # after the swap the strip is exactly what is left of the leaf
                im, m = self.scene(i, im, m)
                im = Image.composite(im, random_background(im.size, self.bg), m.filter(ImageFilter.GaussianBlur(1.2)))
            return self.tf_for(i)(im, m), self.y[i]      # m None (no usable mask, not swapped): no scorer loss
        if self.prob[i] and np.random.rand() < self.prob[i]:
            m = Image.open(self.m[i]).convert('L') if self.m[i] else strip_mask(im)
            if m.size != im.size:
                m = m.resize(im.size, Image.NEAREST)
            im, m = self.scene(i, im, m)
            im = Image.composite(im, random_background(im.size, self.bg), m.filter(ImageFilter.GaussianBlur(1.2)))
        return self.tf_for(i)(im), self.y[i]


    def ext_item(self, i, im0, m0):
        """recipe_ext.py additions (training images, leaf-mask input). Order: lesion transplant, leaf style transfer,
        background swap (cross-source real background with probability xsrc). swapcons: two views, edited and unchanged."""
        import recipe_ext as rx
        from PIL import Image, ImageFilter
        e = self.ext
        im, m = im0, m0
        if m is not None and e.get('lestrans') and not self.names[i].endswith('healthy') and np.random.rand() < e['lestrans']:
            pool = self.healthy.get(self.names[i].split('__')[0], [])
            if pool:
                j = pool[np.random.randint(len(pool))]
                r = rx.transplant(im, m, Image.open(self.p[j]).convert('RGB'), Image.open(self.m[j]).convert('L'))
                if r is not None:
                    im, m = r
        if m is not None and e.get('leaffda') and np.random.rand() < e['leaffda']:
            other = [k for s_, ix in self.by_src.items() if s_ != self.src[i] for k in ix]
            if other:
                j = other[np.random.randint(len(other))]
                im, m = rx.leaf_fda(im, m.resize(im.size, Image.NEAREST), Image.open(self.p[j]), Image.open(self.m[j]))
        swap = bool(self.prob[i]) and (np.random.rand() < self.prob[i] or (e.get('swapcons') and m is not None))
        if swap:
            if m is None:
                m = strip_mask(im)
            m = m.resize(im.size, Image.NEAREST)
            bg = None
            if e.get('xsrc') and np.random.rand() < e['xsrc']:
                pool = self.field_pool if self.src[i] in BG_SOURCES else (self.lab_pool or
                       [k for k in self.field_pool if self.src[k] != self.src[i]])
                if pool:
                    j = pool[np.random.randint(len(pool))]
                    bg = rx.real_background(im.size, self.p[j], self.m[j], 'lab' if self.src[j] in BG_SOURCES else 'field')
            im = Image.composite(im, bg if bg is not None else random_background(im.size, self.bg), m.filter(ImageFilter.GaussianBlur(1.2)))
        a = self.tf_for(i)(im, m)
        if e.get('swapcons'):
            import torch as _torch
            return _torch.stack([a, self.tf_for(i)(im0, m0)]), self.y[i]
        return a, self.y[i]


EXT_KEYS = ('xsrc', 'swapcons', 'lestrans', 'leaffda')


def make_dataset(d, tf, c2i, masks=None):
    paths, y = [str(DATA / x) for x in d.img_path], d.label.map(c2i).values.astype(int)
    field = [s not in BG_SOURCES for s in d.source] if isinstance(tf, tuple) else None   # recipe aug=field
    if masks is None:
        return ImgDS(paths, y, tf, field)
    # class-equalized: P(new background | class) is the same for every class, so "was the background swapped" carries
    # no class information
    if (RECIPE.get('dann') or RECIPE.get('labrel')) and len(DOMAINS) >= 2:      # training set only (val / test take the branch above)
        y = y + DOM_OFFSET * d.source.map({s: i for i, s in enumerate(DOMAINS)}).values.astype(int)
    probs = [bg_probs(l, bool(masks.get(x))) if s in BG_SOURCES
             else field_prob(s, l, bool(masks.get(x))) if RECIPE.get('bg_field') else 0.0
             for x, l, s in zip(d.img_path, d.label, d.source)]
    ext = {k: RECIPE[k] for k in EXT_KEYS if RECIPE.get(k)}
    return BgSwapDS(paths, y, tf, [masks.get(x, '') for x in d.img_path], paths, probs, field, leaf=needs_mask(),
                    zoom=RECIPE.get('zoom'), multi=RECIPE.get('multi'), srcs=d.source.values, names=d.label.values, ext=ext)


class TwoViews:
    """recipe ssd: one crop/flip, then two independent photometric draws -> tensor (2, 3, H, W). Same geometry, so
    patch token i shows the same leaf region in both views and their token relations can be compared."""
    def __init__(self, geo, photo):
        self.geo, self.photo = geo, photo

    def __call__(self, im):
        import torch as _torch      # also works in spawned DataLoader workers
        g = self.geo(im)
        return _torch.stack([self.photo(g), self.photo(g)])


def make_transforms(mean, std):
    if PROTOCOL == 'paper':      # paper: resize to 224 x 224, no augmentation
        tf = T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)), T.ToTensor(), T.Normalize(mean, std)])
        return tf, tf
    plain = T.Compose([
        T.RandomResizedCrop(IMG_SIZE, scale=(0.5, 1.0)),
        T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
        T.RandomApply([T.ColorJitter(0.2, 0.2, 0.2, 0.02)], p=0.5),
        T.ToTensor(), T.Normalize(mean, std)])
    if RECIPE.get('aug') in ('strong', 'field'):   # imaging conditions: light, colour cast, focus, compression, framing
        from torchvision.transforms import v2
        geo = [T.RandomResizedCrop(IMG_SIZE, scale=(0.35, 1.0)), T.RandomHorizontalFlip(), T.RandomVerticalFlip()]
        photo = [T.RandomApply([T.ColorJitter(0.4, 0.4, 0.3, 0.05)], p=0.8),
                 T.RandomGrayscale(p=0.05),
                 T.RandomApply([T.GaussianBlur(9, sigma=(0.1, 2.5))], p=0.3),
                 T.RandomApply([v2.JPEG((30, 95))], p=0.3),
                 T.ToTensor(), T.Normalize(mean, std)]
        strong = (TwoViews(T.Compose(geo), T.Compose(photo)) if RECIPE.get('ssd') else T.Compose(geo + photo))
        if needs_mask():   # same crop + flips on image and leaf mask (RandomResizedCrop + both flips, as geo)
            import leafhead
            strong = leafhead.JointTF(IMG_SIZE, (0.35, 1.0), T.Compose(photo))
        # aug=field: strong aug only on field photos (PlantCity / PlantDoc), plain aug on lab photos (PlantVillage).
        # Step 1: strong aug helped when PV was not in training (+3.2) and hurt when it was (-1.8).
        train = (plain, strong) if RECIPE['aug'] == 'field' else strong
    else:
        train = plain
    ev = T.Compose([T.Resize(int(round(IMG_SIZE / 0.875))), T.CenterCrop(IMG_SIZE), T.ToTensor(), T.Normalize(mean, std)])
    return train, ev


def _seed_worker(seed, w):
    np.random.seed(seed * 100 + w)


def _worker_init(seed):
    import functools
    return functools.partial(_seed_worker, seed)


def loader(ds, train, seed, weights=None):
    g = torch.Generator(); g.manual_seed(seed)
    sampler = (torch.utils.data.WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), len(ds), replacement=True,
                                                      generator=g) if weights is not None else None)
    return torch.utils.data.DataLoader(
        ds, batch_size=BATCH_SIZE if train else BATCH_SIZE * 2, shuffle=train and sampler is None, sampler=sampler,
        drop_last=train and len(ds) > BATCH_SIZE,
        num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=train and NUM_WORKERS > 0, generator=g,
        worker_init_fn=_worker_init(seed))


def head_modules(model):
    """Classifier head(s). Distilled timm models (LeViT, EfficientFormer) return (head, head_dist)."""
    h = model.get_classifier()
    return list(h) if isinstance(h, (tuple, list)) else [h]


def head_params(model):
    return [p for h in head_modules(model) for p in h.parameters()]


def param_groups(model, head_lr, backbone_lr):
    head_ids = {id(p) for p in head_params(model)}
    # new layers inside the backbone (recipe ms): frozen in phase 1 like the backbone, head learning rate in phase 2
    head_ids |= {id(p) for m in getattr(model, 'fast_modules', lambda: [])() for p in m.parameters()}
    groups = {(h, d): [] for h in (True, False) for d in (True, False)}
    for p in model.parameters():
        groups[(id(p) in head_ids, p.ndim > 1)].append(p)     # no weight decay on biases / norm / tokens
    return [{'params': ps, 'lr': head_lr if h else backbone_lr, 'weight_decay': WEIGHT_DECAY if d else 0.0}
            for (h, d), ps in groups.items() if ps]


def proto_loss(logits, y):
    """Logit-prototype matching (Zhan et al. 2025, Eq. 14-17). Prototype of class k = EMA (momentum PROTO_M) of the
    batch-mean logits of class k, started at its first batch mean (Eq. 14-15). Loss = cross-entropy over classes of
    (logits . prototype_k) / tau: pulls each image's logits to its class prototype and away from the others (Eq. 17).
    Prototypes carry no gradient; classes not seen yet are left out of the softmax."""
    c = logits.float()
    p, init = PROTO['p'], PROTO['init']
    with torch.no_grad():
        for k in y.unique():
            mk = c[y == k].mean(0)
            p[k] = mk if not init[k] else PROTO_M * p[k] + (1 - PROTO_M) * mk
            init[k] = True
    sim = (c @ p.t()) / PROTO_TAU
    sim = sim.masked_fill(~init, float('-inf'))
    return nn.functional.cross_entropy(sim, y)


def relation_consistency(feats):
    """recipe ssd: for every hooked block, cosine relation matrix of the patch tokens (prefix tokens dropped) in each
    view; mean L1 difference between the two views (first half of the batch = view 1, second half = view 2).
    Penalizes token relations that change with colour / blur / compression, i.e. style-sensitive relations."""
    tot = 0.0
    for z, npre in feats:
        z = nn.functional.normalize(z[:, npre:].float(), dim=-1)
        r = z @ z.transpose(1, 2)
        b = r.shape[0] // 2
        tot = tot + (r[:b] - r[b:]).abs().mean()
    return tot / len(feats)


def add_feature_hooks(model):
    """recipe ssd: collect the output of every transformer block into FEATS while training."""
    blocks = getattr(model, 'blocks', None)
    if blocks is None:
        sys.exit('recipe ssd needs a plain ViT with model.blocks (DeiT / ViT)')
    npre = getattr(model, 'num_prefix_tokens', 1)

    def hook(_m, _i, out):
        if FEATS is not None:
            FEATS.append((out, npre))
    return [b.register_forward_hook(hook) for b in blocks]


def freeze_bn_stats(model):
    """recipe bn=frozen: BatchNorm layers normalise with their pretrained running statistics and do not update them
    (eval mode); their affine weights still train. Keeps phase-2 features consistent with the phase-1 head."""
    from torch.nn.modules.batchnorm import _BatchNorm
    n = 0
    for m in model.modules():
        if isinstance(m, _BatchNorm):
            m.eval(); n += 1
    return n


def train_one_epoch(net, model, dl, crit, opt, scaler, sched=None, head_only=False):
    if head_only:      # frozen backbone: keep its norm statistics / dropout in eval mode
        model.eval(); [h.train() for h in head_modules(model)]
    else:
        model.train()
        if RECIPE.get('bn') == 'frozen':
            n_bn = freeze_bn_stats(model)
            if not getattr(freeze_bn_stats, 'logged', False):
                log(f'recipe bn=frozen: {n_bn} BatchNorm layers kept in eval mode (running statistics frozen)')
                freeze_bn_stats.logged = True
    global FEATS
    params = [p for g in opt.param_groups for p in g['params']]
    tot, n, correct = 0.0, 0, 0
    global LEAF_BCE
    leaf_sum, leaf_n = 0.0, 0.0
    for x, y in dl:
        x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
        dom = None
        if (RECIPE.get('dann') or RECIPE.get('labrel')) and len(DOMAINS) >= 2:
            dom, y = y // DOM_OFFSET, y % DOM_OFFSET
        two = x.ndim == 5                # recipe ssd: (B, 2, 3, H, W) -> view 1 of all images, then view 2
        if two:
            x = torch.cat([x[:, 0], x[:, 1]]); y = torch.cat([y, y])
            if dom is not None:
                dom = torch.cat([dom, dom])
        FEATS = [] if two and not head_only else None
        mix = None
        if RECIPE.get('cropmix') and not head_only and x.ndim == 4 and x.shape[1] == 4:
            x, y_b, lam = crop_mix(x, y, RECIPE['cropmix'])
            mix = (y_b, lam) if lam.any() else None
        with torch.autocast('cuda', dtype=torch.float16, enabled=AMP):
            logits = net(x)
            leaf = None
            if isinstance(logits, tuple):    # recipe leaf: (logits, scorer loss per image, has-mask flag per image)
                logits, la, lv = logits
                leaf = la.sum() / lv.sum().clamp(min=1)
                leaf_sum += la.sum().item(); leaf_n += lv.sum().item()
            if mix is None and LABREL is not None and dom is not None and not head_only:
                # recipe labrel: cross-entropy of each image weighted by the reliability of its (dataset, class) label
                ce = nn.functional.cross_entropy(logits.float(), y, weight=crit.weight, label_smoothing=crit.label_smoothing, reduction='none')
                wr = LABREL[dom, y]; wc = crit.weight[y] if crit.weight is not None else torch.ones_like(wr)
                loss = (wr * ce).sum() / (wr * wc).sum().clamp_min(1e-6)
            elif mix is None:
                loss = crit(logits, y)       # with two views: mean CE over both
                hl = getattr(model, 'hl', None)
                if hl is not None:
                    # crophead=hilead (baseline): L = CE(crop) + CE(disease | head of the true crop), as in HiLeaD;
                    # class weights on the disease term (the recipe's imbalance handling), no label smoothing
                    cl, L, M = hl; ky = model.cls2crop[y]
                    loss = (nn.functional.cross_entropy(cl.float(), ky)
                            + nn.functional.cross_entropy(L.float().masked_fill(~M[ky], float('-inf')), y, weight=crit.weight))
                    model.hl = None
            else:                            # recipe cropmix: both labels, weighted by the pasted share of the leaf
                ce = lambda t: nn.functional.cross_entropy(logits.float(), t, weight=crit.weight,
                                                           label_smoothing=crit.label_smoothing, reduction='none')
                w = crit.weight if crit.weight is not None else torch.ones(logits.shape[1], device=y.device)
                loss = (((1 - mix[1]) * ce(y) + mix[1] * ce(mix[0])).sum()
                        / ((1 - mix[1]) * w[y] + mix[1] * w[mix[0]]).sum())
            dl_ = getattr(model, 'dann_logits', None)
            if dl_ is not None and dom is not None:      # recipe dann: dataset discrimination through gradient reversal
                wd = 1.0 / torch.bincount(dom, minlength=len(DOMAINS)).clamp(min=1).float()   # each dataset counts equally
                tok = nn.functional.cross_entropy(dl_[0], dom[:, None, None].expand(-1, *dl_[0].shape[-2:]), weight=wd)
                loss = loss + DANN_LAMBDA * (tok + nn.functional.cross_entropy(dl_[1], dom, weight=wd))
            if RECIPE.get('swapcons') and two:   # recipe swapcons: same prediction with and without the edits
                lp = logits.float().log_softmax(1); h = lp.shape[0] // 2
                pa, pb = lp[:h], lp[h:]
                lm = torch.logsumexp(torch.stack([pa, pb]), 0) - math.log(2)
                jsd = 0.5 * ((pa.exp() * (pa - lm)).sum(1) + (pb.exp() * (pb - lm)).sum(1)).mean()
                loss = loss + float(RECIPE['swapcons']) * jsd
            coc = getattr(model, 'coc_loss', None)
            if coc is not None:              # recipe coc: channel-orthogonal constraint on the final feature map
                loss = loss + COC_ALPHA * coc
            if leaf is not None:
                loss = loss + float(RECIPE.get('leaf_lambda', LEAF_LAMBDA)) * leaf
            sp = getattr(model, 'sp_logits', None)
            if sp is not None:               # recipe species: auxiliary crop-species task (training only)
                loss = loss + SPECIES_LAMBDA * nn.functional.cross_entropy(
                    sp, torch.as_tensor(CLS2SP, device=y.device)[y], label_smoothing=LABEL_SMOOTHING)
            if FEATS:
                loss = loss + SSD_LAMBDA * relation_consistency(FEATS)
            if PROTO is not None:
                loss = loss + PROTO_LAMBDA * proto_loss(logits, y)
            if TEACHER is not None:      # distillation: match the teacher's softened class probabilities
                teacher, renorm = TEACHER
                with torch.no_grad():
                    t_logits = teacher(renorm(x[:, :3])).float()      # RGB only (leaf models get a 4th mask channel)
                Tk = KD_TEMPERATURE
                kd = nn.functional.kl_div(nn.functional.log_softmax(logits.float() / Tk, 1),
                                          nn.functional.log_softmax(t_logits / Tk, 1), log_target=True,
                                          reduction='batchmean') * Tk * Tk
                loss = (1 - KD_ALPHA) * loss + KD_ALPHA * kd
        FEATS = None
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if GRAD_CLIP:
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(params, GRAD_CLIP)
        scaler.step(opt); scaler.update()
        if sched is not None:
            sched.step()
        if EMA is not None and not head_only:     # recipe ema
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    if v.is_floating_point():
                        EMA['w'][k].mul_(EMA['d']).add_(v.detach(), alpha=1 - EMA['d'])
                    else:
                        EMA['w'][k].copy_(v)
        tot += loss.item() * len(y); n += len(y)
        correct += (logits.argmax(1) == y).sum().item()
    LEAF_BCE = leaf_sum / leaf_n if leaf_n else None
    return tot / n, correct / n


def predict(net, dl, tta=False):
    net.eval(); P, Y = [], []
    with torch.no_grad():
        for x, y in dl:
            x = x.cuda(non_blocking=True)
            with torch.autocast('cuda', dtype=torch.float16, enabled=AMP):
                p = net(x).float().softmax(1)
                if tta:
                    p = (p + net(torch.flip(x, dims=[3])).float().softmax(1)) / 2
            P.append(p.cpu()); Y.append(y)
    return torch.cat(P).numpy(), torch.cat(Y).numpy()


def scores(y, P):
    from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
    pr = P.argmax(1); present = sorted(np.unique(y))
    Pr = np.full_like(P, -1.0); Pr[:, present] = P[:, present]
    prec, rec, f1, sup = precision_recall_fscore_support(y, pr, labels=present, zero_division=0)
    return {'acc': accuracy_score(y, pr),
            'macro_f1': f1_score(y, pr, labels=present, average='macro', zero_division=0),
            'weighted_f1': f1_score(y, pr, labels=present, average='weighted', zero_division=0),
            'balanced_acc': float(np.mean(rec)),
            'acc_restricted_to_present_classes': accuracy_score(y, Pr.argmax(1)),
            'n_classes_present': len(present)}, (present, prec, rec, f1, sup)


def val_loss(P, y):
    return float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-8, 1)).mean())


# ============================================================================================================
# Training loop with per-epoch checkpoints: a job killed by walltime (or a crash) resumes at the last epoch
# ============================================================================================================
def phases():
    if PROTOCOL == 'paper':
        return [('paper', MAX_EPOCHS)]
    if RECIPE.get('probe'):        # reviewer baseline: frozen backbone, linear classifier only, early stopping as usual
        return [('head', HEAD_EPOCHS), ('probe', MAX_EPOCHS)]
    return [('head', HEAD_EPOCHS), ('full', MAX_EPOCHS)]


def setup_phase(model, name, steps_per_epoch):
    if name in ('head', 'probe'):
        for p in model.parameters(): p.requires_grad = False
        for p in head_params(model): p.requires_grad = True
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR_HEAD_PHASE1, weight_decay=WEIGHT_DECAY)
        return opt, None
    for p in model.parameters(): p.requires_grad = True
    if RECIPE.get('lora'):         # only the adapters and the classifier train
        keep = {id(p) for p in head_params(model)} | {id(p) for m in model._lora for p in (m.A, m.B)}
        for p in model.parameters():
            p.requires_grad = id(p) in keep
    if name == 'paper':
        return torch.optim.Adam(model.parameters(), lr=1e-4, eps=1e-7), None
    opt = torch.optim.AdamW(param_groups(model, LR_HEAD, LR_BACKBONE))
    steps, warm = MAX_EPOCHS * steps_per_epoch, WARMUP_EPOCHS * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: (i + 1) / warm if i < warm else
                                              0.5 * (1 + math.cos(math.pi * (i - warm) / max(1, steps - warm))))
    return opt, sched


def train_model(model, net, tl, vl, y_va, crit, scaler, partial_path):
    global EMA
    from sklearn.metrics import accuracy_score, f1_score
    try:
        return _train_model(model, net, tl, vl, y_va, crit, scaler, partial_path)
    finally:
        EMA = None


def set_label_reliability(model, per_group=300):
    """recipe labrel: weights per (training dataset, class) from cross-dataset nearest neighbours of the pooled features
    after the head-only phase (recipe_ext.label_reliability). Training images only."""
    global LABREL
    import recipe_ext as rx
    from PIL import Image
    paths, y, dom, tf = LABREL_SRC
    df = pd.DataFrame({'p': paths, 'y': y, 'd': dom})
    df = pd.concat([g.sample(min(per_group, len(g)), random_state=0) for _, g in df.groupby(['d', 'y'])])
    feats = []
    hook = model.backbone.head.fc.register_forward_hook(lambda m_, i_, o_: feats.append(i_[0].detach().float().cpu()))
    model.eval()
    try:
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=AMP):
            for k in range(0, len(df), 256):
                xb = torch.stack([tf(Image.open(p).convert('RGB')) for p in df.p.values[k:k + 256]]).cuda()
                model(xb)
    finally:
        hook.remove()
    w, agree = rx.label_reliability(torch.cat(feats).numpy(), df.y.values, df.d.values)
    n_cls = int(max(y)) + 1
    LABREL = torch.ones(len(DOMAINS), n_cls, device='cuda')
    for (d, c), v in w.items():
        LABREL[d, c] = v
    low = sorted(agree.items(), key=lambda kv: kv[1])[:6]
    log('recipe labrel: cross-dataset neighbour agreement per (dataset, class); lowest: ' +
        ', '.join(f'{DOMAINS[d]}/{c} {a:.2f} -> w {w[(d, c)]:.2f}' for (d, c), a in low))


def _ema_predict(model, net, vl):
    """Validation with the averaged weights (recipe ema); the training weights are put back afterwards."""
    if EMA is None:
        return predict(net, vl)
    cur = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(EMA['w'])
    try:
        return predict(net, vl)
    finally:
        model.load_state_dict(cur)


def _train_model(model, net, tl, vl, y_va, crit, scaler, partial_path):
    global EMA
    from sklearn.metrics import accuracy_score, f1_score
    ck = torch.load(partial_path, map_location='cpu', weights_only=False) if partial_path.exists() else None
    if ck is not None:
        model.load_state_dict(ck['model'])
        if PROTO is not None and ck.get('proto') is not None:
            PROTO['p'].copy_(ck['proto']['p']); PROTO['init'].copy_(ck['proto']['init'])
        log(f'resuming from {partial_path.name}: phase {ck["pi"] + 1}, epoch {ck["epoch"]} done')
    hist = ck['hist'] if ck else []
    best, best_ep, best_state, bad = (ck['best'], ck['best_ep'], ck['best_state'], ck['bad']) if ck else (float('inf'), 0, None, 0)

    for pi, (name, n_ep) in enumerate(phases()):
        if ck is not None and pi < ck['pi']:
            continue
        opt, sched = setup_phase(model, name, len(tl))
        first = 1
        if ck is not None and pi == ck['pi']:
            opt.load_state_dict(ck['opt'])
            if sched is not None and ck['sched'] is not None:
                sched.load_state_dict(ck['sched'])
            scaler.load_state_dict(ck['scaler'])
            first = ck['epoch'] + 1 if not ck['stopped'] else n_ep + 1
        if name != 'head' and RECIPE.get('labrel') and LABREL is None and LABREL_SRC is not None and len(DOMAINS) >= 2:
            set_label_reliability(model)
        if name != 'head' and RECIPE.get('ema'):
            d = 1 - 1 / max(1, EMA_EPOCHS * len(tl))
            w = ck['ema'] if ck is not None and ck.get('ema') is not None else model.state_dict()
            EMA = {'d': d, 'w': {k: v.detach().clone().to(next(model.parameters()).device) for k, v in w.items()}}
        else:
            EMA = None
        ck = None
        if name != 'head' and first == 1:
            best, best_ep, best_state, bad = float('inf'), 0, None, 0
        for ep in range(first, n_ep + 1):
            t0 = time.time()
            train_loss, train_acc = train_one_epoch(net, model, tl, crit, opt, scaler, sched, head_only=(name in ('head', 'probe')))
            P, _ = _ema_predict(model, net, vl)
            r = {'phase': 1 if name == 'head' else 2, 'epoch': ep, 'train_loss': train_loss, 'train_acc': train_acc,
                 'val_loss': val_loss(P, y_va), 'val_acc': accuracy_score(y_va, P.argmax(1)),
                 'val_macro_f1': f1_score(y_va, P.argmax(1), average='macro'), 'sec': time.time() - t0}
            if LEAF_BCE is not None:     # recipe leaf: scorer loss on images with a mask (ln 2 = 0.693 = knows nothing)
                r['leaf_bce'] = LEAF_BCE
            hist.append(r)
            log(' | '.join(f'{k}={v:.4f}' if isinstance(v, float) else f'{k}={v}' for k, v in r.items()))
            stop = False
            if name != 'head':
                if r['val_loss'] < best - 1e-4:
                    best, best_ep, bad = r['val_loss'], ep, 0
                    best_state = {k: v.detach().cpu().clone() for k, v in (EMA['w'] if EMA is not None else model.state_dict()).items()}
                else:
                    bad += 1
                    stop = bad >= PATIENCE
            if SAVE_CHECKPOINTS:
                tmp = partial_path.with_suffix('.tmp')
                torch.save({'pi': pi, 'epoch': ep, 'stopped': stop, 'model': model.state_dict(), 'opt': opt.state_dict(),
                            'sched': sched.state_dict() if sched is not None else None, 'scaler': scaler.state_dict(),
                            'hist': hist, 'best': best, 'best_ep': best_ep, 'best_state': best_state, 'bad': bad,
                            'proto': {k: v.cpu() for k, v in PROTO.items()} if PROTO is not None else None,
                            'ema': {k: v.cpu() for k, v in EMA['w'].items()} if EMA is not None else None}, tmp)
                os.replace(tmp, partial_path)
            if stop:
                log(f'early stop at epoch {ep} (best {best_ep})')
                break
    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return best_state, hist, best, best_ep


# ============================================================================================================
# One run = one (split column, seed)
# ============================================================================================================
def train_key(man, col):
    # fingerprint of a split's train + val rows: two splits with the same key train an identical model
    s = man[col]
    return hashlib.md5((','.join(sorted(man.md5[s == 'train'])) + '|' + ','.join(sorted(man.md5[s == 'val']))).encode()).hexdigest()


def find_trained(key, seed, ckpt_dir=None):
    """Finished weights of another split with identical train/val data (e.g. PV -> PlantDoc and PV -> PlantCity)."""
    for meta in sorted((ckpt_dir or CKPT).glob('*.meta.json')):
        m = json.load(open(meta))
        if m['train_key'] == key and m['seed'] == seed and m['drop_label_suspects'] == DROP_LABEL_SUSPECTS:
            pt = meta.with_name(meta.name.replace('.meta.json', '.pt'))
            if pt.exists():
                return m, pt
    return None, None


def test_rows(man, folds, split_col):
    """The test images a run is scored on (test rows of classes the model head knows)."""
    s = man[split_col]
    te = man[s == 'test']
    return te[te.label.isin(set(folds[split_col]['classes']))].reset_index(drop=True)


def test_set_id(te):
    # fingerprint of the exact test images; lets `evaluate` find results scored on an older test set
    return hashlib.md5(','.join(sorted(te.md5)).encode()).hexdigest()[:16]


def load_teacher(key, seed, classes, mean, std):
    """The kd teacher: that model's saved best weights for the SAME train/val data and seed (never sees test data).
    Returns (frozen model, fn that turns student-normalized input into teacher-normalized input)."""
    from timm.data import resolve_data_config
    t_tag = RECIPE['kd']
    m = MODELS[t_tag]
    meta, pt = find_trained(key, seed, OUT_ROOT / t_tag / 'checkpoints')
    if meta is None:
        sys.exit(f'distillation teacher {t_tag} has no checkpoint for this train/val data and seed {seed}: train it first '
                 f'(qsub jobs/{m["num"]}_{t_tag}.pbs)')
    ck = torch.load(pt, map_location='cpu')
    if list(ck['classes']) != list(classes):
        sys.exit(f'teacher {pt.name} has a different class list than this split')
    teacher = timm.create_model(m['timm'], pretrained=False, num_classes=len(classes), **m['kw'])
    teacher.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck['state_dict'].items()})
    teacher = teacher.cuda().eval()
    for p in teacher.parameters():
        p.requires_grad = False
    cfg = resolve_data_config({}, model=teacher)
    s_m, s_s, t_m, t_s = (torch.tensor(v, dtype=torch.float32).view(1, 3, 1, 1).cuda() for v in (mean, std, cfg['mean'], cfg['std']))
    same = torch.allclose(s_m, t_m) and torch.allclose(s_s, t_s)
    renorm = (lambda x: x) if same else (lambda x: (x * s_s + s_m - t_m) / t_s)
    log(f'distilling from {t_tag} ({pt.name}, T={KD_TEMPERATURE}, alpha={KD_ALPHA})')
    return teacher, renorm


def recipe_str():
    return (';'.join(f'{k}={v}' for k, v in RECIPE.items()) + (f';T={KD_TEMPERATURE};alpha={KD_ALPHA}' if 'kd' in RECIPE else '')
            + (f';proto_lambda={PROTO_LAMBDA};m={PROTO_M};tau={PROTO_TAU}' if RECIPE.get('proto') else '')
            + (f';ssd_lambda={SSD_LAMBDA}' if RECIPE.get('ssd') else '')
            + (f';leaf_lambda={LEAF_LAMBDA}' if RECIPE.get('leaf') in ('pool', 'aux') or (RECIPE.get('prune') and needs_mask()) else '')
            + (f';species_lambda={SPECIES_LAMBDA}' if RECIPE.get('species') else '')
            + (f';coc_alpha={COC_ALPHA}' if RECIPE.get('coc') else '')
            + (f';dann_lambda={DANN_LAMBDA}' if RECIPE.get('dann') else '')
            + (f';ema_epochs={EMA_EPOCHS}' if RECIPE.get('ema') else ''))


def run(man, folds, keys, split_col, seed, keep=None, masks=None):
    global MAX_EPOCHS, PATIENCE, TEACHER, PROTO
    from sklearn.metrics import accuracy_score, f1_score
    info = folds[split_col]; classes = info['classes']; c2i = {c: i for i, c in enumerate(classes)}
    s = man[split_col]
    tr, va, te = (man[s == x].reset_index(drop=True) for x in ['train', 'val', 'test'])
    if DROP_LABEL_SUSPECTS and 'label_suspect' in man:
        tr, va = tr[~tr.label_suspect].reset_index(drop=True), va[~va.label_suspect].reset_index(drop=True)
    n_drop = int((~va.label.isin(c2i)).sum() + (~te.label.isin(c2i)).sum())
    va, te = va[va.label.isin(c2i)].reset_index(drop=True), te[te.label.isin(c2i)].reset_index(drop=True)
    run_id = f'{MODEL_TAG}__{split_col}__s{seed}'
    meta, pt = find_trained(keys[split_col], seed)
    if EVAL_ONLY and meta is None:
        log(f'SKIP {run_id}: no saved weights with the same train/val data, cannot evaluate without training')
        return None
    if n_drop:
        log(f'note: {n_drop} val/test images of classes absent from train were skipped')
    if SMOKE:
        tr, va, te = (d.sample(min(n, len(d)), random_state=seed).reset_index(drop=True) for d, n in [(tr, 512), (va, 256), (te, 256)])
    log(f'\n===== {MODEL_TAG} | {split_col} | seed {seed} | train {len(tr):,} val {len(va):,} test {len(te):,} | {len(classes)} classes =====')
    t_run = time.time()
    seed_everything(seed)

    if RECIPE.get('species') or RECIPE.get('cropmix') or RECIPE.get('crophead'):
        log(f'recipe species / cropmix / crophead: {len(set_species(classes))} crops')
    DOMAINS[:] = sorted(tr.source.unique()) if (RECIPE.get('dann') or RECIPE.get('labrel')) else []
    if RECIPE.get('dann'):
        log(f'recipe dann: {len(DOMAINS)} training datasets {DOMAINS}' + ('' if len(DOMAINS) >= 2 else ' -> one dataset only, no alignment in this run'))
    model, mean, std = build_model(len(classes), pretrained=not EVAL_ONLY)   # eval: saved weights replace everything
    model = model.cuda()
    net = nn.DataParallel(model) if torch.cuda.device_count() > 1 else model
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    tf_tr, tf_ev = make_transforms(mean, std)
    # recipe balance=source: every training dataset is drawn equally often (PlantVillage would otherwise dominate)
    w_s = (1.0 / tr.source.map(tr.source.value_counts())).values if RECIPE.get('balance') == 'source' else None
    if w_s is not None:
        log('source-balanced sampling: ' + ', '.join(f'{k} {v:,} images' for k, v in tr.source.value_counts().items()))
    global LABREL, LABREL_SRC
    LABREL = None
    LABREL_SRC = ([str(DATA / x) for x in tr.img_path], tr.label.map(c2i).values,
                  tr.source.map({s_: i for i, s_ in enumerate(DOMAINS)}).values, tf_ev) if RECIPE.get('labrel') and len(DOMAINS) >= 2 else None
    tl = loader(make_dataset(tr, tf_tr, c2i, masks), True, seed, weights=w_s)
    vl = loader(make_dataset(va, tf_ev, c2i), False, seed)
    tel = loader(make_dataset(te, tf_ev, c2i), False, seed)
    y_va = va.label.map(c2i).values

    if w_s is None:
        n_c = tr.label.value_counts().reindex(classes).fillna(0).clip(lower=1).values.astype(float)
    else:   # class counts as the balanced sampler actually draws them
        n_c = (pd.Series(w_s * len(tr) / w_s.sum()).groupby(tr.label.values).sum()
                 .reindex(classes).fillna(0).clip(lower=1).values.astype(float))
    w = n_c ** -CLASS_WEIGHT_POWER; w *= len(tr) / (w * n_c).sum()
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32).cuda(), label_smoothing=LABEL_SMOOTHING)
    scaler = torch.amp.GradScaler('cuda', enabled=AMP)

    budget = {}
    if meta is not None:
        budget = {k: meta[k] for k in ('max_epochs', 'patience') if k in meta}
        model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(pt, map_location='cpu')['state_dict'].items()})
        best_state, hist, best, best_ep, trained_with = None, meta['hist'], meta['best'], meta['best_ep'], meta['split_column']
        log(f'same train/val data as {trained_with} (seed {seed}): reusing its weights, testing only')
    else:
        partial = CKPT / f'_partial__{run_id}.pt'
        cap, pat = MAX_EPOCHS, PATIENCE
        if MIN_STEPS and len(tl) * MAX_EPOCHS < MIN_STEPS:
            MAX_EPOCHS = math.ceil(MIN_STEPS / len(tl))
            PATIENCE = math.ceil(pat * MAX_EPOCHS / cap)
            log(f'small training set ({len(tl)} steps/epoch): epoch cap {cap} -> {MAX_EPOCHS}, patience {pat} -> {PATIENCE} '
                f'(--min-steps {MIN_STEPS})')
        hooks = add_feature_hooks(model) if RECIPE.get('ssd') else []
        try:
            if 'kd' in RECIPE:
                TEACHER = load_teacher(keys[split_col], seed, classes, mean, std)
            if RECIPE.get('proto'):
                PROTO = {'p': torch.zeros(len(classes), len(classes), device='cuda'),
                         'init': torch.zeros(len(classes), dtype=torch.bool, device='cuda')}
            best_state, hist, best, best_ep = train_model(model, net, tl, vl, y_va, crit, scaler, partial)
            budget = {'max_epochs': MAX_EPOCHS, 'patience': PATIENCE}
        finally:
            MAX_EPOCHS, PATIENCE = cap, pat
            TEACHER = PROTO = None
            for h in hooks:
                h.remove()
        trained_with = split_col

    # ---- evaluate best weights
    if RECIPE.get('crophead') == 'hilead':
        model.hard = True            # HiLeaD baseline: hard routing by the predicted crop at test time
    P_va, _ = predict(net, vl)
    P_te, y_te = predict(net, tel, tta=TTA_FLIP)
    sc, (present, prec, rec, f1, sup) = scores(y_te, P_te)
    row = {'model': MODEL_TAG, 'timm_name': TIMM_NAME or 'PlantXViT', 'split_column': split_col, 'trained_with': trained_with,
           'train_sources': '+'.join(info['train_sources']), 'test_source': info['test_source'], 'seed': seed,
           **{f'test_{k}': v for k, v in sc.items()},
           'test_class_coverage': info['coverage'], 'test_images_usable': info['test_images_usable'],
           'val_acc': accuracy_score(y_va, P_va.argmax(1)), 'val_macro_f1': f1_score(y_va, P_va.argmax(1), average='macro'),
           'best_val_loss': best, 'best_epoch': best_ep, 'epochs_phase2': hist[-1]['epoch'] if hist else 0,
           'n_train': len(tr), 'n_val': len(va), 'n_test': len(te), 'n_classes_head': len(classes),
           'params_M': round(n_params, 2), 'train_minutes': round((time.time() - t_run) / 60, 1),
           'img_size': IMG_SIZE, 'batch_size': BATCH_SIZE, 'drop_label_suspects': DROP_LABEL_SUSPECTS,
           'timm_version': timm.__version__, 'torch_version': torch.__version__, 'gpu': torch.cuda.get_device_name(0),
           'pbs_job': os.environ.get('PBS_JOBID', ''), 'finished_at': datetime.now().isoformat(timespec='seconds'),
           'test_set_id': test_set_id(te), 'evaluated_at': datetime.now().isoformat(timespec='seconds'),
           'max_epochs': budget.get('max_epochs', MAX_EPOCHS), 'patience': budget.get('patience', PATIENCE), 'min_steps': MIN_STEPS}
    if RECIPE:
        row['recipe'] = recipe_str()
    if keep:     # re-evaluation: keep the original training record (time, job, date)
        row.update(keep)

    # ---- save results (locked: two jobs of the same model may run at once), per-class metrics, preds, history, weights
    pc = pd.DataFrame({'model': MODEL_TAG, 'split_column': split_col, 'seed': seed, 'class': [classes[i] for i in present],
                       'n_test': sup, 'precision': prec, 'recall': rec, 'f1': f1})
    with locked(RESULTS_CSV):
        old = [pd.read_csv(RESULTS_CSV)] if RESULTS_CSV.exists() else []
        pd.concat(old + [pd.DataFrame([row])], ignore_index=True) \
          .drop_duplicates(['split_column', 'seed'], keep='last').to_csv(RESULTS_CSV, index=False)
        old = [pd.read_csv(PERCLASS_CSV)] if PERCLASS_CSV.exists() else []
        pd.concat(old + [pc], ignore_index=True) \
          .drop_duplicates(['split_column', 'seed', 'class'], keep='last').to_csv(PERCLASS_CSV, index=False)
    te.assign(pred=[classes[i] for i in P_te.argmax(1)], confidence=P_te.max(1))[
        ['img_path', 'source', 'orig_class', 'label', 'pred', 'confidence']].to_csv(RES / 'preds' / f'{run_id}.csv', index=False)
    json.dump(hist, open(RES / 'history' / f'{run_id}.json', 'w'), indent=1)
    if best_state is not None and SAVE_CHECKPOINTS:
        torch.save({'state_dict': {k: v.half() if v.is_floating_point() else v for k, v in best_state.items()},
                    'classes': classes, 'timm_name': TIMM_NAME, 'model_kw': MODEL_KW, 'img_size': IMG_SIZE,
                    'mean': mean, 'std': std, 'split_column': split_col, 'seed': seed}, CKPT / f'{run_id}.pt')
        json.dump({'train_key': keys[split_col], 'seed': seed, 'drop_label_suspects': DROP_LABEL_SUSPECTS, **budget,
                   'split_column': split_col, 'hist': hist, 'best': best, 'best_ep': best_ep},
                  open(CKPT / f'{run_id}.meta.json', 'w'))
        (CKPT / f'_partial__{run_id}.pt').unlink(missing_ok=True)

    log(f'TEST {info["test_source"]} ({info["coverage"]} classes): acc={sc["acc"]:.4f}  macro-F1={sc["macro_f1"]:.4f}  '
        f'balanced-acc={sc["balanced_acc"]:.4f}  | {row["train_minutes"]} min')
    del model, net, tl, vl, tel, best_state
    gc.collect(); torch.cuda.empty_cache()
    return row


# ============================================================================================================
# Per-model summary (mean ± std, generalization gap, confusion matrices, training curves) -> results/<model>/
# ============================================================================================================
def summarize(folds):
    if not RESULTS_CSV.exists():
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix
    res = pd.read_csv(RESULTS_CSV)
    agg = (res.groupby('split_column')
              .agg(seeds=('seed', 'nunique'), coverage=('test_class_coverage', 'first'),
                   acc_mean=('test_acc', 'mean'), acc_std=('test_acc', 'std'),
                   f1_mean=('test_macro_f1', 'mean'), f1_std=('test_macro_f1', 'std'),
                   bal_acc_mean=('test_balanced_acc', 'mean'), minutes=('train_minutes', 'mean'))
              .reindex([o for o in SPLIT_ORDER if o in set(res.split_column)]))
    fmt = lambda m, s: f'{m:.4f} ± {0 if np.isnan(s) else s:.4f}'
    table = pd.DataFrame({'train -> test': [f'{" + ".join(folds[c]["train_sources"])} -> {folds[c]["test_source"]}' for c in agg.index],
                          'classes': agg.coverage, 'seeds': agg.seeds,
                          'accuracy': [fmt(m, s) for m, s in zip(agg.acc_mean, agg.acc_std)],
                          'macro-F1': [fmt(m, s) for m, s in zip(agg.f1_mean, agg.f1_std)],
                          'balanced acc': agg.bal_acc_mean.round(4), 'min / run': agg.minutes.round(1)}, index=agg.index)
    table.to_csv(RES / f'summary_{MODEL_TAG}.csv')
    with pd.option_context('display.width', 250, 'display.max_columns', 20):
        log(f'\n===== {MODEL_TAG}: summary (mean ± std over seeds) =====\n{table}')
    indomain_of = {folds[c]['test_source']: c for c in agg.index if folds[c]['train_sources'] == [folds[c]['test_source']]}
    gap = {c: agg.loc[indomain_of[folds[c]['test_source']], 'acc_mean'] - agg.loc[c, 'acc_mean']
           for c in agg.index if c not in indomain_of.values() and folds[c]['test_source'] in indomain_of}
    if gap:
        log('Accuracy drop vs in-domain on the same test source:\n' + pd.Series(gap).round(4).to_string())

    fig_dir = RES / 'figures'; fig_dir.mkdir(exist_ok=True)
    for col in agg.index:
        f = sorted((RES / 'preds').glob(f'{MODEL_TAG}__{col}__s*.csv'))
        if f:
            p = pd.read_csv(f[0]); classes = folds[col]['classes']
            rows_ = [c for c in classes if c in set(p.label)]
            cm = confusion_matrix(p.label, p.pred, labels=classes)[[classes.index(c) for c in rows_]]
            cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
            fig, ax = plt.subplots(figsize=(0.42 * len(classes) + 3, 0.36 * len(rows_) + 2))
            im = ax.imshow(cmn, cmap='Blues', vmin=0, vmax=1, aspect='auto')
            ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, rotation=75, ha='right', fontsize=8)
            ax.set_yticks(range(len(rows_))); ax.set_yticklabels(rows_, fontsize=8)
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    if cm[i, j]:
                        ax.text(j, i, cm[i, j], ha='center', va='center', fontsize=6.5, color='white' if cmn[i, j] > 0.5 else '#333333')
            ax.set_xlabel('Predicted'); ax.set_ylabel(f'True ({folds[col]["test_source"]})')
            ax.set_title(f'{MODEL_TAG} | {col} | {f[0].stem.split("__")[-1]}  (colour = row share, numbers = counts)', loc='left', fontsize=10)
            for s_ in ax.spines.values(): s_.set_visible(False)
            fig.colorbar(im, ax=ax, fraction=0.02); plt.tight_layout()
            fig.savefig(fig_dir / f'confusion__{col}.png', dpi=150); plt.close(fig)

        f = sorted((RES / 'history').glob(f'{MODEL_TAG}__{col}__s*.json'))
        if f:
            h = pd.DataFrame(json.load(open(f[0])))
            if not len(h):
                continue
            h['x'] = np.arange(1, len(h) + 1)
            n_head = int((h.phase == 1).sum())
            row_ = res[(res.split_column == col) & (res.seed == int(f[0].stem.split('__s')[-1]))]
            best_x = n_head + int(row_.best_epoch.iloc[0]) if len(row_) else None
            fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
            for ax, metric, label in [(axes[0], 'acc', 'Accuracy'), (axes[1], 'loss', 'Loss')]:
                if f'train_{metric}' in h:
                    ax.plot(h.x, h[f'train_{metric}'], color='#2a78b8', lw=2, marker='o', ms=3, label='train')
                ax.plot(h.x, h[f'val_{metric}'], color='#d9622b', lw=2, marker='o', ms=3, label='validation')
                if n_head:
                    ax.axvspan(0.5, n_head + 0.5, color='#888888', alpha=0.12, lw=0)
                if best_x:
                    ax.axvline(best_x, color='#555555', ls=':', lw=1)
                ax.set_xlabel('Epoch'); ax.set_ylabel(label); ax.grid(alpha=0.25)
                for s_ in ['top', 'right']: ax.spines[s_].set_visible(False)
                ax.legend(frameon=False, fontsize=9)
            fig.suptitle(f'{MODEL_TAG} | {col} | {f[0].stem.split("__")[-1]}', x=0.01, ha='left', fontsize=10)
            plt.tight_layout(); fig.savefig(fig_dir / f'curves__{col}.png', dpi=150); plt.close(fig)
    log(f'summary + figures: {RES}')


# ============================================================================================================
# Commands
# ============================================================================================================
def set_model(tag):
    global MODEL_TAG, TIMM_NAME, MODEL_KW, BATCH_SIZE, PROTOCOL, RECIPE
    m = MODELS[tag]
    MODEL_TAG, TIMM_NAME, MODEL_KW, BATCH_SIZE = tag, m['timm'], m['kw'], m['bs']
    RECIPE = dict(m.get('recipe', {}))
    PROTOCOL = 'paper' if tag == 'PlantXViT-paper' else 'shared'
    if needs_mask() and (RECIPE.get('aug') != 'strong' or not RECIPE.get('bg') or RECIPE.get('ssd')):
        sys.exit('recipe leaf needs aug=strong and bg (the leaf masks), and does not combine with ssd')
    if (RECIPE.get('zoom') or RECIPE.get('multi')) and not RECIPE.get('bg'):
        sys.exit('recipe zoom / multi needs bg (the shrunk leaf is placed on a new background)')


def cmd_prepare(a):
    data_dir = Path(a.data_dir).resolve()
    prepare_images(data_dir, a.raw_root, a.workers)
    if a.no_weights:
        return
    import_torch()
    for tag in (MODELS if a.model == 'all' else [resolve_model(x) for x in a.model.split(',')]):
        set_model(tag)
        if tag == 'PlantXViT-paper':
            continue                           # same weights as PlantXViT
        log(f'downloading pretrained weights: {tag} ({TIMM_NAME or "Keras VGG16"})')
        if TIMM_NAME and not timm.list_pretrained(TIMM_NAME):
            sys.exit(f'{TIMM_NAME} is not in timm {timm.__version__}: pip install -U timm')
        build_model(2)
    log('prepare: done')


def selected_runs(a, tag):
    if a.splits:
        seeds = [int(s) for s in a.seeds.split(',')] if a.seeds else [42, 43, 44]
        return [(c, seeds) for c in a.splits.split(',')]
    stages = model_stages(tag) if a.stages == 'default' else [int(x) for x in a.stages.replace('+', ',').split(',')]
    runs = [r for st in stages for r in STAGES[st]]
    if a.seeds:
        runs = [(c, [int(s) for s in a.seeds.split(',')]) for c, _ in runs]
    return runs


def setup_model(a, smoke=False):
    global DATA, OUT, RES, CKPT, RESULTS_CSV, PERCLASS_CSV, SMOKE, NUM_WORKERS, BATCH_SIZE, OUT_ROOT
    tag = resolve_model(a.model)
    set_model(tag); apply_protocol()
    SMOKE = smoke
    if a.batch_size:
        BATCH_SIZE = a.batch_size
    NUM_WORKERS = a.workers
    DATA = Path(a.data_dir).resolve()
    OUT_ROOT = Path(a.out_dir).resolve()
    OUT = OUT_ROOT / ('smoke' if SMOKE else '')
    RES = OUT / tag
    CKPT = RES / 'checkpoints'
    for d in [RES, RES / 'preds', RES / 'history', CKPT]:
        d.mkdir(parents=True, exist_ok=True)
    RESULTS_CSV, PERCLASS_CSV = RES / f'results_{tag}.csv', RES / f'perclass_{tag}.csv'
    return tag


def cmd_evaluate(a):
    """Re-test saved best weights on the current test sets (no training). By default only runs whose results were
    scored on a different test set than the current manifest gives (e.g. after fix_test_exclusion.py)."""
    global EVAL_ONLY
    EVAL_ONLY = True
    tag = setup_model(a)
    if not RESULTS_CSV.exists():
        log(f'{tag}: no results yet, nothing to evaluate'); return
    import_torch()
    if not torch.cuda.is_available():
        sys.exit('no GPU visible: submit to the gpu queue (jobs/eval_all.pbs)')
    man = read_manifest(DATA)
    folds = read_folds(DATA, man)
    with locked(RESULTS_CSV):
        res = pd.read_csv(RESULTS_CSV)
    # text column: an all-empty column is read as float64, which newer pandas refuses to put a string into
    res['test_set_id'] = res['test_set_id'].astype(object) if 'test_set_id' in res else pd.Series([None] * len(res), dtype=object)
    todo, filled = [], 0
    for i, r in res.iterrows():
        te = test_rows(man, folds, r.split_column)
        tid = test_set_id(te)
        if a.all:
            stale = True
        elif pd.isna(r.test_set_id):
            # results from before test_set_id existed: the test set changed only if its size changed
            stale = int(r.n_test) != len(te)
            if not stale:
                res.at[i, 'test_set_id'] = tid; filled += 1
        else:
            stale = r.test_set_id != tid
        if stale:
            todo.append((r.split_column, int(r.seed), {k: r[k] for k in ['train_minutes', 'pbs_job', 'finished_at'] if k in r}))
    if filled:
        with locked(RESULTS_CSV):
            cur = pd.read_csv(RESULTS_CSV)
            ids = res.set_index(['split_column', 'seed']).test_set_id
            cur['test_set_id'] = [ids.get((c, s)) if pd.isna(t) else t for c, s, t in
                                  zip(cur.split_column, cur.seed, cur.get('test_set_id', pd.Series([np.nan] * len(cur))))]
            cur.to_csv(RESULTS_CSV, index=False)
    log(f'{tag}: {len(res)} finished runs | test set unchanged: {len(res) - len(todo)} | to re-evaluate: {len(todo)}')
    keys = {c: train_key(man, c) for c in {c for c, _, _ in todo}}
    skipped = 0
    for c, sd, keep in sorted(todo, key=lambda x: (x[0], x[1])):
        if run(man, folds, keys, c, sd, keep=keep) is None:
            skipped += 1
    if skipped:
        log(f'WARNING: {skipped} run(s) could not be re-evaluated (no saved weights)')
    if todo:
        summarize(folds)


def cmd_train(a):
    global SESSION_HOURS, HEAD_EPOCHS, MAX_EPOCHS
    global MIN_STEPS
    tag = setup_model(a, smoke=a.smoke)
    SESSION_HOURS = a.hours
    MIN_STEPS = a.min_steps
    if SMOKE:
        HEAD_EPOCHS, MAX_EPOCHS = min(HEAD_EPOCHS, 1), 1

    import_torch()
    log(f'model {tag} | timm {TIMM_NAME or "(PlantXViT)"} | protocol {PROTOCOL} | batch {BATCH_SIZE} | workers {NUM_WORKERS}'
        f'{" | recipe " + recipe_str() if RECIPE else ""}{" | SMOKE TEST" if SMOKE else ""}')
    log('torch', torch.__version__, '| timm', timm.__version__, '| CUDA_VISIBLE_DEVICES =', os.environ.get('CUDA_VISIBLE_DEVICES'),
        '| GPUs:', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
    if not torch.cuda.is_available():
        sys.exit('no GPU visible: submit to the gpu queue (jobs/*.pbs)')
    if TIMM_NAME and not timm.list_pretrained(TIMM_NAME):
        sys.exit(f'{TIMM_NAME} is not in timm {timm.__version__}: pip install -U timm in your environment')

    man = read_manifest(DATA)
    if not images_complete(DATA, man, n=500):
        sys.exit(f'images missing under {DATA / "images"}: run `qsub jobs/00_prepare.pbs` first')
    folds = read_folds(DATA, man)
    runs = selected_runs(a, tag)
    unknown = [c for c, _ in runs if c not in folds or c not in man]
    if unknown:
        sys.exit(f'unknown split columns: {unknown}')
    keys = {c: train_key(man, c) for c, _ in runs}
    masks = ensure_masks(man, NUM_WORKERS) if RECIPE.get('bg') else None

    def done():
        if not RESULTS_CSV.exists():
            return set()
        r = pd.read_csv(RESULTS_CSV)
        return set(zip(r.split_column, r.seed.astype(int)))

    # by seed, then training data: two splits with identical train/val data run back to back and share one training
    todo = [(c, sd) for c, seeds in runs for sd in seeds if (c, sd) not in done()]
    todo.sort(key=lambda r: (r[1], keys[r[0]], SPLIT_ORDER.index(r[0]) if r[0] in SPLIT_ORDER else 99))
    log(f'already done: {len([1 for c, seeds in runs for sd in seeds]) - len(todo)} | to run now: {todo}')

    longest, left = 0.0, 0
    for i, (c, sd) in enumerate(todo):
        if (c, sd) in done():               # finished meanwhile by another job of this model
            continue
        elapsed_h = (time.time() - T_START) / 3600
        if elapsed_h + 1.2 * longest / 60 > SESSION_HOURS:
            left = len(todo) - i
            log(f'\nStopping before the walltime: {elapsed_h:.1f} h used, {left} run(s) left. '
                f'The job resubmits itself to continue (finished runs are skipped).')
            break
        t0 = time.time()
        run(man, folds, keys, c, sd, masks=masks)
        longest = max(longest, (time.time() - t0) / 60)
    else:
        log(f'\nall selected runs of {tag} are finished')
    summarize(folds)
    if left:
        sys.exit(3)                         # the job script resubmits itself on exit code 3


def cmd_status(a):
    """One-screen progress of every model: finished runs, run in progress, latest scores."""
    out = Path(a.out_dir).resolve()
    rows = []
    for tag, m in MODELS.items():
        stages = model_stages(tag)
        planned = {(c, s) for st in stages for c, seeds in STAGES[st] for s in seeds}
        f = out / tag / f'results_{tag}.csv'
        r = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=['split_column', 'seed', 'test_acc', 'test_macro_f1', 'finished_at'])
        done = set(zip(r.split_column, r.seed.astype(int))) & planned
        partial = sorted((out / tag / 'checkpoints').glob('_partial__*.pt')) if (out / tag / 'checkpoints').exists() else []
        last = r.sort_values('finished_at').iloc[-1] if len(r) else None
        rows.append({'model': tag, 'done': f'{len(done)}/{len(planned)}',
                     'state': 'finished' if len(done) == len(planned) else ('training' if partial else ('started' if done else 'not started')),
                     'in progress': ', '.join(p.stem.split('__', 1)[1] for p in partial),
                     'last finished': f'{last.split_column} s{int(last.seed)}  acc {last.test_acc:.3f}  F1 {last.test_macro_f1:.3f}' if last is not None else '',
                     'at': str(last.finished_at) if last is not None else ''})
    with pd.option_context('display.width', 250, 'display.max_colwidth', 60, 'display.max_columns', 20):
        log(pd.DataFrame(rows).set_index('model'))
    n_done = sum(int(x['done'].split('/')[0]) for x in rows); n_all = sum(int(x['done'].split('/')[1]) for x in rows)
    log(f'\noverall: {n_done}/{n_all} runs finished ({n_done / n_all:.0%})')
    cmp_file = out / 'comparison' / 'vit_baselines_table.csv'
    if cmp_file.exists():
        log(f'comparison table (updated after every job): {cmp_file}')


def cmd_compare(a):
    out = Path(a.out_dir).resolve()
    cmp_dir = out / 'comparison'; cmp_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in out.glob('*/results_*.csv') if 'smoke' not in p.parts)
    log(len(files), 'result files:', *[f'  {f}' for f in files], sep='\n')
    if not files:
        sys.exit('no results yet')
    res = (pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
             .drop_duplicates(['model', 'split_column', 'seed'], keep='last'))
    NAME = {'split_indomain': 'PV -> PV', 'split_indomain_plantcity': 'PC -> PC', 'split_indomain_plantdoc': 'PD -> PD',
            'split_lodo_plantdoc': 'PV+PC -> PlantDoc', 'split_lodo_plantcity': 'PV+PD -> PlantCity', 'split_lodo_plantvillage': 'PD+PC -> PV',
            'split_xfer_plantvillage_to_plantdoc': 'PV -> PlantDoc', 'split_xfer_plantvillage_to_plantcity': 'PV -> PlantCity',
            'split_xfer_plantcity_to_plantvillage': 'PC -> PV', 'split_xfer_plantcity_to_plantdoc': 'PC -> PlantDoc',
            'split_xfer_plantdoc_to_plantvillage': 'PD -> PV', 'split_xfer_plantdoc_to_plantcity': 'PD -> PlantCity'}
    models = [m for m in MODELS if m in set(res.model)] + sorted(set(res.model) - set(MODELS))
    splits = [s for s in SPLIT_ORDER if s in set(res.split_column)]
    pd.set_option('display.width', 300); pd.set_option('display.max_columns', 40)
    log('\nseeds finished per model and split:\n', res.groupby(['model', 'split_column']).seed.nunique().unstack().reindex(index=models, columns=splits))

    g = res.groupby(['model', 'split_column'])

    def ms(col):
        m, s, n = g[col].mean(), g[col].std(), g[col].count()
        return pd.Series([f'{x*100:.2f} ± {0 if np.isnan(y) else y*100:.2f}' + ('' if k > 1 else ' (1 seed)')
                          for x, y, k in zip(m, s, n)], index=m.index)
    table = pd.concat({'accuracy %': ms('test_acc').unstack(), 'macro-F1 %': ms('test_macro_f1').unstack()}, axis=1)
    table = table.reindex(index=models, columns=pd.MultiIndex.from_product([['accuracy %', 'macro-F1 %'], splits]))
    table.columns = pd.MultiIndex.from_tuples([(x, NAME[y]) for x, y in table.columns])
    table.insert(0, ('', 'params (M)'), res.groupby('model').params_M.first().reindex(models).round(1))
    log('\nMain table (mean ± std over seeds):\n', table)
    table.to_csv(cmp_dir / 'vit_baselines_table.csv')
    res.to_csv(cmp_dir / 'vit_baselines_all_runs.csv', index=False)

    mean_acc = res.groupby(['model', 'split_column']).test_acc.mean().unstack().reindex(index=models, columns=splits)
    INDOMAIN_OF = {'plantvillage': 'split_indomain', 'plantcity': 'split_indomain_plantcity', 'plantdoc': 'split_indomain_plantdoc'}
    test_src = res.groupby('split_column').test_source.first()
    gap = pd.DataFrame({f'{NAME[c]} vs {NAME[INDOMAIN_OF[test_src[c]]]} (pp)': (mean_acc[INDOMAIN_OF[test_src[c]]] - mean_acc[c]) * 100
                        for c in splits if c not in INDOMAIN_OF.values() and INDOMAIN_OF[test_src[c]] in mean_acc})
    if len(gap.columns):
        gap = gap.round(2).dropna(how='all').T
        log('\nGeneralization gap (in-domain minus cross-domain accuracy, percentage points):\n', gap)
        gap.to_csv(cmp_dir / 'generalization_gap.csv')

    pcs = sorted(p for p in out.glob('*/perclass_*.csv') if 'smoke' not in p.parts)
    if pcs:
        pc = pd.concat([pd.read_csv(f) for f in pcs]).drop_duplicates(['model', 'split_column', 'seed', 'class'], keep='last')
        for s in [x for x in splits if not x.startswith('split_indomain')]:
            t = (pc[pc.split_column == s].groupby(['class', 'model']).recall.mean().unstack()
                   .reindex(columns=models).dropna(axis=1, how='all') * 100).round(1)
            t['n_test'] = pc[pc.split_column == s].groupby('class').n_test.first()
            t.to_csv(cmp_dir / f'perclass_recall__{s}.csv')

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plot_macro_f1(plt, res, models, splits, NAME, cmp_dir)
    except ImportError:
        log('matplotlib not installed: chart skipped')
    log(f'\ncomparison written to {cmp_dir}')


def plot_macro_f1(plt, res, models, splits, NAME, cmp_dir):
    PALETTE =['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#8a5cd6', '#d6457a']
    FAMILIES = [(n, f) for n, f in [('in-domain', [c for c in splits if c.startswith('split_indomain')]),
                                    ('leave-one-dataset-out', [c for c in splits if c.startswith('split_lodo_')]),
                                    ('single-source transfer', [c for c in splits if c.startswith('split_xfer_')])] if f]
    mf = res.groupby(['model', 'split_column']).test_macro_f1.agg(['mean', 'std']).reset_index()
    fig, axes = plt.subplots(len(FAMILIES), 1, figsize=(max(8, 1.3 * len(models)), 3.8 * len(FAMILIES)), squeeze=False)
    for ax, (fam, fsplits) in zip(axes[:, 0], FAMILIES):
        width = 0.8 / len(fsplits)
        for k, s in enumerate(fsplits):
            d = mf[mf.split_column == s].set_index('model').reindex(models)
            x = np.arange(len(models)) + (k - (len(fsplits) - 1) / 2) * width
            ax.bar(x, d['mean'] * 100, width * 0.92, yerr=d['std'].fillna(0) * 100, color=PALETTE[k % len(PALETTE)],
                   label=NAME[s], error_kw={'elinewidth': 1, 'capsize': 2, 'ecolor': '#555555'})
        ax.set_xticks(np.arange(len(models))); ax.set_xticklabels(models, rotation=20, ha='right')
        ax.set_ylabel('test macro-F1 (%)'); ax.set_ylim(0, 100)
        ax.grid(axis='y', alpha=0.2); ax.spines[['top', 'right']].set_visible(False)
        ax.legend(frameon=False, ncol=min(3, len(fsplits)), loc='upper center', bbox_to_anchor=(0.5, 1.22))
        ax.set_title(f'ViT baselines, {fam}: macro-F1 (mean ± std over seeds)', loc='left', pad=40)
    plt.tight_layout(); plt.savefig(cmp_dir / 'vit_baselines_macro_f1.png', dpi=200); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data-dir', default=str(HERE / 'data'), help='folder with manifest_master.csv, folds.json, images/ or images.zip')
    p.add_argument('--out-dir', default=str(HERE / 'results'), help='results/<model>/ is created here')
    sub = p.add_subparsers(dest='cmd', required=True)

    pp = sub.add_parser('prepare', help='unzip images.zip (or rebuild from raw datasets) and download pretrained weights')
    pp.add_argument('--raw-root', default='', help='folder holding the three raw Kaggle datasets (only if images.zip is not available)')
    pp.add_argument('--model', default='all', help='weights to download: all, or a comma list of models')
    pp.add_argument('--no-weights', action='store_true')
    pp.add_argument('--workers', type=int, default=4)

    pt = sub.add_parser('train', help='train + test one model')
    pt.add_argument('--model', required=True, help=f'one of {", ".join(MODELS)} (or 01-10, 10p)')
    pt.add_argument('--stages', default='default', help='"default" (model\'s own: 1, or 1,2,3 for cross models), or e.g. "1" / "2,3"')
    pt.add_argument('--splits', default='', help='explicit comma list of split columns (overrides --stages)')
    pt.add_argument('--seeds', default='', help='comma list of seeds (overrides the defaults)')
    pt.add_argument('--batch-size', type=int, default=0, help='0 = the notebooks\' batch size for this model')
    pt.add_argument('--workers', type=int, default=4, help='DataLoader workers (= ncpus of the job)')
    pt.add_argument('--hours', type=float, default=23.0, help='do not start a new run after this many hours (walltime guard)')
    pt.add_argument('--min-steps', type=int, default=0, help='minimum optimizer updates per training run: small training sets get '
                    'proportionally more epochs and patience (0 = original protocol)')
    pt.add_argument('--smoke', action='store_true', help='quick pipeline test: few images, 1 epoch, written to results/smoke/')

    pe = sub.add_parser('evaluate', help='re-test saved weights on the current test sets (no training)')
    pe.add_argument('--model', required=True, help=f'one of {", ".join(MODELS)} (jobs/eval_all.pbs loops over all of them)')
    pe.add_argument('--all', action='store_true', help='re-evaluate every finished run, not only those with a changed test set')
    pe.add_argument('--batch-size', type=int, default=0)
    pe.add_argument('--workers', type=int, default=4)

    sub.add_parser('compare', help='merge all models\' results (notebook 99)')
    sub.add_parser('status', help='progress of every model (safe on the login node)')
    a = p.parse_args()
    {'prepare': cmd_prepare, 'train': cmd_train, 'evaluate': cmd_evaluate, 'compare': cmd_compare, 'status': cmd_status}[a.cmd](a)


if __name__ == '__main__':
    main()
