# Segment-then-classify reference (v3 field masks)

Saved checkpoints re-tested with the background removed by the offline leaf masks (no training). Images without a usable mask are passed through unchanged. Macro-F1 %, mean over runs.

## Mask coverage of the test sets

| test_source | % test images with a mask |
|---|---|
| plantcity | 97.7 |
| plantdoc | 85.6 |
| plantvillage | 90.3 |

Sanity check: `orig` vs stored test macro-F1, max difference 0.12 pp.

## All test images

| model | kind | orig | black | blur | crop | runs |
|---|---|---|---|---|---|---|
| DeiT-S | LODO | 36.8 | 32.8 | 39.3 | 34.1 | 9 |
| DeiT-S | in-domain | 88.3 | 76.0 | 83.0 | 77.0 | 3 |
| DeiT-S | transfer | 31.8 | 29.5 | 32.4 | 28.9 | 18 |
| DeiT-S-BG | LODO | 41.2 | 39.4 | 42.3 | 40.3 | 9 |
| DeiT-S-BG | in-domain | 86.3 | 78.0 | 83.6 | 81.1 | 3 |
| DeiT-S-BG | transfer | 34.3 | 34.3 | 34.3 | 34.2 | 18 |
| DeiT-S-BGF | LODO | 43.8 | 41.5 | 44.5 | 42.8 | 9 |
| DeiT-S-BGF | in-domain | 85.9 | 84.7 | 86.4 | 84.6 | 3 |
| DeiT-S-BGF | transfer | 36.5 | 36.3 | 36.4 | 36.3 | 18 |

## Only test images that have a mask

| model | kind | orig | black | blur | crop | runs |
|---|---|---|---|---|---|---|
| DeiT-S | LODO | 37.2 | 32.1 | 39.4 | 33.9 | 9 |
| DeiT-S | in-domain | 87.7 | 71.8 | 82.1 | 72.9 | 3 |
| DeiT-S | transfer | 30.8 | 27.6 | 31.1 | 26.9 | 18 |
| DeiT-S-BG | LODO | 41.3 | 39.0 | 42.4 | 40.2 | 9 |
| DeiT-S-BG | in-domain | 86.0 | 75.8 | 83.1 | 78.9 | 3 |
| DeiT-S-BG | transfer | 33.5 | 32.8 | 33.2 | 32.8 | 18 |
| DeiT-S-BGF | LODO | 43.8 | 41.1 | 44.4 | 42.7 | 9 |
| DeiT-S-BGF | in-domain | 85.7 | 83.1 | 86.4 | 83.1 | 3 |
| DeiT-S-BGF | transfer | 35.6 | 34.8 | 35.3 | 34.8 | 18 |

## Paired change vs orig, cross-domain runs (LODO + transfer), all test images

| model | cond | delta_pp | wins | p_wilcoxon |
|---|---|---|---|---|
| DeiT-S | black | -2.87 | 12/27 | 0.0859 |
| DeiT-S | blur | 1.23 | 16/27 | 0.2021 |
| DeiT-S | crop | -2.86 | 12/27 | 0.1004 |
| DeiT-S-BG | black | -0.66 | 13/27 | 0.6964 |
| DeiT-S-BG | blur | 0.34 | 13/27 | 0.5781 |
| DeiT-S-BG | crop | -0.4 | 13/27 | 0.714 |
| DeiT-S-BGF | black | -0.82 | 13/27 | 0.5619 |
| DeiT-S-BGF | blur | 0.21 | 15/27 | 0.6446 |
| DeiT-S-BGF | crop | -0.43 | 14/27 | 0.804 |

## Per test source (LODO only, all test images)

| model | test_source | orig | black | blur | crop |
|---|---|---|---|---|---|
| DeiT-S | plantcity | 38.3 | 29.1 | 43.0 | 29.9 |
| DeiT-S | plantdoc | 34.4 | 30.7 | 36.0 | 32.7 |
| DeiT-S | plantvillage | 37.7 | 38.7 | 38.9 | 39.8 |
| DeiT-S-BG | plantcity | 42.7 | 32.9 | 41.7 | 35.3 |
| DeiT-S-BG | plantdoc | 36.4 | 41.7 | 41.1 | 41.5 |
| DeiT-S-BG | plantvillage | 44.6 | 43.5 | 44.1 | 44.1 |
| DeiT-S-BGF | plantcity | 44.5 | 36.2 | 46.0 | 37.7 |
| DeiT-S-BGF | plantdoc | 38.4 | 42.5 | 41.0 | 43.6 |
| DeiT-S-BGF | plantvillage | 48.4 | 45.9 | 46.3 | 47.1 |
