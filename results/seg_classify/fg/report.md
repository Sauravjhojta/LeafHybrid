# Segment-then-classify reference (fg field masks)

Saved checkpoints re-tested with the background removed by the offline leaf masks (no training). Images without a usable mask are passed through unchanged. Macro-F1 %, mean over runs.

## Mask coverage of the test sets

| test_source | % test images with a mask |
|---|---|
| plantcity | 96.8 |
| plantdoc | 83.4 |
| plantvillage | 90.3 |

Sanity check: `orig` vs stored test macro-F1, max difference 0.12 pp.

## All test images

| model | kind | orig | black | blur | crop | runs |
|---|---|---|---|---|---|---|
| DeiT-S | LODO | 36.8 | 34.9 | 38.9 | 35.3 | 9 |
| DeiT-S | in-domain | 88.3 | 76.7 | 82.7 | 78.3 | 3 |
| DeiT-S | transfer | 31.8 | 30.6 | 32.4 | 30.1 | 18 |
| DeiT-S-BG | LODO | 41.2 | 40.0 | 42.4 | 40.3 | 9 |
| DeiT-S-BG | in-domain | 86.3 | 80.7 | 83.2 | 80.4 | 3 |
| DeiT-S-BG | transfer | 34.3 | 35.1 | 34.2 | 35.0 | 18 |
| DeiT-S-BGF | LODO | 43.8 | 41.9 | 43.8 | 42.4 | 9 |
| DeiT-S-BGF | in-domain | 85.9 | 84.4 | 86.5 | 84.0 | 3 |
| DeiT-S-BGF | transfer | 36.5 | 36.9 | 36.3 | 36.8 | 18 |

## Only test images that have a mask

| model | kind | orig | black | blur | crop | runs |
|---|---|---|---|---|---|---|
| DeiT-S | LODO | 36.9 | 33.9 | 39.6 | 34.6 | 9 |
| DeiT-S | in-domain | 88.5 | 73.8 | 82.5 | 75.7 | 3 |
| DeiT-S | transfer | 30.7 | 28.1 | 31.0 | 27.7 | 18 |
| DeiT-S-BG | LODO | 41.9 | 40.2 | 43.4 | 40.7 | 9 |
| DeiT-S-BG | in-domain | 86.7 | 79.0 | 83.0 | 78.9 | 3 |
| DeiT-S-BG | transfer | 33.5 | 33.7 | 33.1 | 33.6 | 18 |
| DeiT-S-BGF | LODO | 44.4 | 42.0 | 44.4 | 42.7 | 9 |
| DeiT-S-BGF | in-domain | 86.2 | 83.7 | 86.6 | 83.3 | 3 |
| DeiT-S-BGF | transfer | 35.5 | 35.4 | 35.3 | 35.4 | 18 |

## Paired change vs orig, cross-domain runs (LODO + transfer), all test images

| model | cond | delta_pp | wins | p_wilcoxon |
|---|---|---|---|---|
| DeiT-S | black | -1.49 | 10/27 | 0.1698 |
| DeiT-S | blur | 1.06 | 15/27 | 0.1414 |
| DeiT-S | crop | -1.63 | 11/27 | 0.1698 |
| DeiT-S-BG | black | 0.07 | 13/27 | 0.9717 |
| DeiT-S-BG | blur | 0.31 | 13/27 | 0.714 |
| DeiT-S-BG | crop | 0.12 | 13/27 | 0.8779 |
| DeiT-S-BGF | black | -0.33 | 13/27 | 0.679 |
| DeiT-S-BGF | blur | -0.09 | 14/27 | 0.9906 |
| DeiT-S-BGF | crop | -0.2 | 15/27 | 0.804 |

## Per test source (LODO only, all test images)

| model | test_source | orig | black | blur | crop |
|---|---|---|---|---|---|
| DeiT-S | plantcity | 38.3 | 33.3 | 41.2 | 33.3 |
| DeiT-S | plantdoc | 34.4 | 32.7 | 36.7 | 33.0 |
| DeiT-S | plantvillage | 37.7 | 38.7 | 38.9 | 39.8 |
| DeiT-S-BG | plantcity | 42.7 | 36.1 | 41.7 | 36.8 |
| DeiT-S-BG | plantdoc | 36.4 | 40.3 | 41.4 | 39.9 |
| DeiT-S-BG | plantvillage | 44.6 | 43.5 | 44.1 | 44.1 |
| DeiT-S-BGF | plantcity | 44.5 | 38.6 | 44.8 | 39.1 |
| DeiT-S-BGF | plantdoc | 38.4 | 41.3 | 40.2 | 41.0 |
| DeiT-S-BGF | plantvillage | 48.4 | 45.9 | 46.3 | 47.1 |
