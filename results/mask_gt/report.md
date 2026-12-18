# Leaf masks vs hand-drawn masks

257 labelled images (2 skipped: no usable leaf or not labelled), 1 marked unsure.

coverage = % of images with a mask; IoU/dice over covered images; good = IoU >= 0.8, wrong = IoU < 0.5 (% of covered).

## Per source

| method   | source       |   n |   coverage |   iou_mean |   iou_median |   dice_mean |   good |   wrong |
|:---------|:-------------|----:|-----------:|-----------:|-------------:|------------:|-------:|--------:|
| dsal     | plantcity    | 102 |       89.2 |      0.839 |        0.941 |       0.899 |   70.3 |     7.7 |
| dsal     | plantdoc     |  99 |       91.9 |      0.616 |        0.666 |       0.706 |   41.8 |    39.6 |
| dsal     | plantvillage |  56 |       96.4 |      0.916 |        0.946 |       0.95  |   94.4 |     5.6 |
| dsal_fg  | plantcity    | 102 |       89.2 |      0.693 |        0.71  |       0.795 |   44   |    25.3 |
| dsal_fg  | plantdoc     |  99 |       91.9 |      0.68  |        0.746 |       0.776 |   39.6 |    27.5 |
| dsal_fg  | plantvillage |  56 |       96.4 |      0.92  |        0.948 |       0.954 |   94.4 |     3.7 |
| lab      | plantvillage |  56 |       80.4 |      0.907 |        0.924 |       0.948 |   95.6 |     2.2 |

## Per class (lab and dsal_fg)

| source       | label                          | method   |   n |   coverage |   iou_mean |   iou_median |   dice_mean |   good |   wrong |
|:-------------|:-------------------------------|:---------|----:|-----------:|-----------:|-------------:|------------:|-------:|--------:|
| plantcity    | Apple__black_spot              | dsal_fg  |   5 |      100   |      0.947 |        0.952 |       0.973 |  100   |     0   |
| plantcity    | Apple__brown_spot              | dsal_fg  |   5 |       80   |      0.95  |        0.948 |       0.974 |  100   |     0   |
| plantcity    | Apple__healthy                 | dsal_fg  |   5 |      100   |      0.934 |        0.928 |       0.966 |  100   |     0   |
| plantcity    | Corn__fungal_leaf              | dsal_fg  |   9 |       66.7 |      0.878 |        0.847 |       0.934 |  100   |     0   |
| plantcity    | Corn__gray_leaf_spot           | dsal_fg  |   9 |       77.8 |      0.858 |        0.97  |       0.916 |   71.4 |     0   |
| plantcity    | Corn__healthy                  | dsal_fg  |   9 |       44.4 |      0.839 |        0.972 |       0.892 |   75   |    25   |
| plantcity    | Corn__holcus_leaf_spot         | dsal_fg  |   5 |      100   |      0.893 |        0.966 |       0.94  |   80   |     0   |
| plantcity    | Tomato__bacterial_spot         | dsal_fg  |   5 |      100   |      0.657 |        0.585 |       0.775 |   40   |    20   |
| plantcity    | Tomato__early_blight           | dsal_fg  |   5 |      100   |      0.636 |        0.584 |       0.773 |   20   |     0   |
| plantcity    | Tomato__fusarium_wilt          | dsal_fg  |   5 |      100   |      0.564 |        0.501 |       0.696 |   20   |    40   |
| plantcity    | Tomato__healthy                | dsal_fg  |   5 |      100   |      0.494 |        0.455 |       0.655 |    0   |    60   |
| plantcity    | Tomato__late_blight            | dsal_fg  |   5 |      100   |      0.507 |        0.575 |       0.653 |    0   |    40   |
| plantcity    | Tomato__leaf_miner             | dsal_fg  |   5 |      100   |      0.518 |        0.468 |       0.67  |   20   |    80   |
| plantcity    | Tomato__leaf_mold              | dsal_fg  |   5 |      100   |      0.614 |        0.605 |       0.755 |    0   |    20   |
| plantcity    | Tomato__septoria_leaf_spot     | dsal_fg  |   5 |      100   |      0.695 |        0.663 |       0.813 |   20   |     0   |
| plantcity    | Tomato__spider_mites           | dsal_fg  |   5 |      100   |      0.733 |        0.712 |       0.837 |   40   |     0   |
| plantcity    | Tomato__verticillium_wilt      | dsal_fg  |   5 |      100   |      0.389 |        0.454 |       0.549 |    0   |    80   |
| plantcity    | Tomato__yellow_leaf_curl_virus | dsal_fg  |   5 |      100   |      0.35  |        0.392 |       0.51  |    0   |   100   |
| plantdoc     | Apple__cedar_apple_rust        | dsal_fg  |   6 |      100   |      0.689 |        0.771 |       0.781 |   50   |    33.3 |
| plantdoc     | Apple__healthy                 | dsal_fg  |   9 |       88.9 |      0.749 |        0.935 |       0.794 |   75   |    25   |
| plantdoc     | Apple__scab                    | dsal_fg  |   6 |      100   |      0.723 |        0.805 |       0.821 |   50   |    16.7 |
| plantdoc     | Corn__common_rust              | dsal_fg  |  10 |       80   |      0.754 |        0.947 |       0.793 |   75   |    25   |
| plantdoc     | Corn__gray_leaf_spot           | dsal_fg  |   6 |      100   |      0.979 |        0.98  |       0.989 |  100   |     0   |
| plantdoc     | Corn__northern_leaf_blight     | dsal_fg  |   6 |       83.3 |      0.715 |        0.75  |       0.809 |   40   |    40   |
| plantdoc     | Tomato__bacterial_spot         | dsal_fg  |   6 |      100   |      0.655 |        0.695 |       0.779 |   16.7 |    16.7 |
| plantdoc     | Tomato__early_blight           | dsal_fg  |   6 |       83.3 |      0.758 |        0.788 |       0.856 |   20   |     0   |
| plantdoc     | Tomato__healthy                | dsal_fg  |  10 |      100   |      0.781 |        0.818 |       0.87  |   50   |    10   |
| plantdoc     | Tomato__late_blight            | dsal_fg  |   6 |      100   |      0.515 |        0.523 |       0.675 |    0   |    50   |
| plantdoc     | Tomato__leaf_mold              | dsal_fg  |   6 |      100   |      0.592 |        0.671 |       0.721 |   16.7 |    33.3 |
| plantdoc     | Tomato__mosaic_virus           | dsal_fg  |   6 |      100   |      0.5   |        0.473 |       0.631 |   16.7 |    50   |
| plantdoc     | Tomato__septoria_leaf_spot     | dsal_fg  |   6 |       83.3 |      0.718 |        0.763 |       0.828 |   20   |     0   |
| plantdoc     | Tomato__yellow_leaf_curl_virus | dsal_fg  |  10 |       80   |      0.392 |        0.418 |       0.543 |    0   |    75   |
| plantvillage | Apple__black_rot               | dsal_fg  |   3 |      100   |      0.952 |        0.958 |       0.975 |  100   |     0   |
| plantvillage | Apple__black_rot               | lab      |   3 |      100   |      0.929 |        0.927 |       0.963 |  100   |     0   |
| plantvillage | Apple__cedar_apple_rust        | dsal_fg  |   2 |      100   |      0.973 |        0.973 |       0.986 |  100   |     0   |
| plantvillage | Apple__cedar_apple_rust        | lab      |   2 |      100   |      0.96  |        0.96  |       0.98  |  100   |     0   |
| plantvillage | Apple__healthy                 | dsal_fg  |   3 |      100   |      0.954 |        0.952 |       0.976 |  100   |     0   |
| plantvillage | Apple__healthy                 | lab      |   3 |      100   |      0.945 |        0.94  |       0.972 |  100   |     0   |
| plantvillage | Apple__scab                    | dsal_fg  |   3 |      100   |      0.963 |        0.959 |       0.981 |  100   |     0   |
| plantvillage | Apple__scab                    | lab      |   3 |      100   |      0.891 |        0.874 |       0.942 |  100   |     0   |
| plantvillage | Corn__common_rust              | dsal_fg  |   3 |      100   |      0.977 |        0.979 |       0.989 |  100   |     0   |
| plantvillage | Corn__common_rust              | lab      |   3 |       66.7 |      0.677 |        0.677 |       0.768 |   50   |    50   |
| plantvillage | Corn__gray_leaf_spot           | dsal_fg  |   3 |      100   |      0.956 |        0.974 |       0.977 |  100   |     0   |
| plantvillage | Corn__gray_leaf_spot           | lab      |   3 |       66.7 |      0.937 |        0.937 |       0.967 |  100   |     0   |
| plantvillage | Corn__healthy                  | dsal_fg  |   7 |       71.4 |      0.648 |        0.553 |       0.762 |   40   |    40   |
| plantvillage | Corn__healthy                  | lab      |   7 |        0   |    nan     |      nan     |     nan     |  nan   |   nan   |
| plantvillage | Corn__northern_leaf_blight     | dsal_fg  |   3 |      100   |      0.952 |        0.967 |       0.975 |  100   |     0   |
| plantvillage | Corn__northern_leaf_blight     | lab      |   3 |       66.7 |      0.978 |        0.978 |       0.989 |  100   |     0   |
| plantvillage | Tomato__bacterial_spot         | dsal_fg  |   3 |      100   |      0.95  |        0.952 |       0.974 |  100   |     0   |
| plantvillage | Tomato__bacterial_spot         | lab      |   3 |      100   |      0.931 |        0.924 |       0.964 |  100   |     0   |
| plantvillage | Tomato__early_blight           | dsal_fg  |   3 |      100   |      0.957 |        0.955 |       0.978 |  100   |     0   |
| plantvillage | Tomato__early_blight           | lab      |   3 |      100   |      0.915 |        0.913 |       0.955 |  100   |     0   |
| plantvillage | Tomato__healthy                | dsal_fg  |   3 |      100   |      0.947 |        0.951 |       0.973 |  100   |     0   |
| plantvillage | Tomato__healthy                | lab      |   3 |      100   |      0.938 |        0.943 |       0.968 |  100   |     0   |
| plantvillage | Tomato__late_blight            | dsal_fg  |   3 |      100   |      0.941 |        0.945 |       0.969 |  100   |     0   |
| plantvillage | Tomato__late_blight            | lab      |   3 |      100   |      0.909 |        0.928 |       0.952 |  100   |     0   |
| plantvillage | Tomato__leaf_mold              | dsal_fg  |   3 |      100   |      0.925 |        0.926 |       0.961 |  100   |     0   |
| plantvillage | Tomato__leaf_mold              | lab      |   3 |      100   |      0.915 |        0.919 |       0.956 |  100   |     0   |
| plantvillage | Tomato__mosaic_virus           | dsal_fg  |   3 |      100   |      0.919 |        0.929 |       0.958 |  100   |     0   |
| plantvillage | Tomato__mosaic_virus           | lab      |   3 |      100   |      0.911 |        0.91  |       0.954 |  100   |     0   |
| plantvillage | Tomato__septoria_leaf_spot     | dsal_fg  |   3 |      100   |      0.928 |        0.932 |       0.962 |  100   |     0   |
| plantvillage | Tomato__septoria_leaf_spot     | lab      |   3 |      100   |      0.902 |        0.896 |       0.949 |  100   |     0   |
| plantvillage | Tomato__spider_mites           | dsal_fg  |   3 |      100   |      0.935 |        0.943 |       0.967 |  100   |     0   |
| plantvillage | Tomato__spider_mites           | lab      |   3 |       66.7 |      0.804 |        0.804 |       0.89  |   50   |     0   |
| plantvillage | Tomato__target_spot            | dsal_fg  |   3 |      100   |      0.947 |        0.958 |       0.973 |  100   |     0   |
| plantvillage | Tomato__target_spot            | lab      |   3 |      100   |      0.925 |        0.923 |       0.961 |  100   |     0   |
| plantvillage | Tomato__yellow_leaf_curl_virus | dsal_fg  |   2 |      100   |      0.945 |        0.945 |       0.972 |  100   |     0   |
| plantvillage | Tomato__yellow_leaf_curl_virus | lab      |   2 |      100   |      0.893 |        0.893 |       0.943 |  100   |     0   |

## Do DSAL quality numbers predict IoU? (Spearman, dsal_fg, field + PV)

|           |   spearman_vs_iou |
|:----------|------------------:|
| dice      |              0.12 |
| green_gap |              0.32 |
| depth_gap |              0.56 |
| area      |              0.48 |
| fg_area   |              0.09 |
| n_near    |             -0.7  |
| n_cand    |             -0.63 |

- keep green_gap > 0: 91% kept, mean IoU 0.750, wrong 20.0%

- keep green_gap > 10: 80% kept, mean IoU 0.770, wrong 16.9%

- keep green_gap > 20: 74% kept, mean IoU 0.783, wrong 14.9%

- keep green_gap > 40: 53% kept, mean IoU 0.819, wrong 12.0%
