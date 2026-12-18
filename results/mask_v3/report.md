# Leaf masks v3 vs hand labels

256 labelled images, 6,378 candidates (17.6% good = >= 85% inside the hand mask). Candidate classifier out-of-fold ROC-AUC 0.958 (5 folds by image).

Threshold and gate chosen on 154 dev images: p >= 0.5, gate {'min_area': 0.02, 'min_conf': 0.7}. Scores below are on the other 102 test images only; old masks scored on the same images and resolution.

coverage = % of images given a mask; IoU/precision over covered images; good = IoU >= 0.8; wrong = IoU < 0.5.

## Test images

| method   | source       |   n |   coverage |   iou_mean |   iou_median |   precision |    good |   wrong |
|:---------|:-------------|----:|-----------:|-----------:|-------------:|------------:|--------:|--------:|
| dsal     | plantcity    |  37 |     89.189 |      0.819 |        0.941 |       0.917 |  69.697 |  12.121 |
| dsal     | plantdoc     |  43 |     93.023 |      0.626 |        0.636 |       0.878 |  42.5   |  37.5   |
| dsal     | plantvillage |  22 |     95.455 |      0.897 |        0.944 |       0.967 |  90.476 |   9.524 |
| dsal_fg  | plantcity    |  37 |     89.189 |      0.643 |        0.556 |       0.674 |  39.394 |  36.364 |
| dsal_fg  | plantdoc     |  43 |     93.023 |      0.684 |        0.704 |       0.736 |  37.5   |  22.5   |
| dsal_fg  | plantvillage |  22 |     95.455 |      0.904 |        0.944 |       0.967 |  90.476 |   4.762 |
| lab      | plantcity    |  37 |      0     |    nan     |      nan     |     nan     | nan     | nan     |
| lab      | plantdoc     |  43 |      0     |    nan     |      nan     |     nan     | nan     | nan     |
| lab      | plantvillage |  22 |     81.818 |      0.911 |        0.926 |       0.925 |  94.444 |   0     |
| v3       | plantcity    |  37 |    100     |      0.877 |        0.951 |       0.942 |  78.378 |   2.703 |
| v3       | plantdoc     |  43 |     86.047 |      0.788 |        0.827 |       0.893 |  59.459 |  16.216 |
| v3       | plantvillage |  22 |     95.455 |      0.951 |        0.949 |       0.967 | 100     |   0     |

## v3 per class (test)

| source       | label                          |   n |   coverage |   iou_mean |   wrong |
|:-------------|:-------------------------------|----:|-----------:|-----------:|--------:|
| plantcity    | Apple__black_spot              |   1 |    100     |      0.963 |   0     |
| plantcity    | Apple__brown_spot              |   2 |    100     |      0.952 |   0     |
| plantcity    | Apple__healthy                 |   2 |    100     |      0.953 |   0     |
| plantcity    | Corn__fungal_leaf              |   1 |    100     |      0.852 |   0     |
| plantcity    | Corn__gray_leaf_spot           |   4 |    100     |      0.975 |   0     |
| plantcity    | Corn__healthy                  |   5 |    100     |      0.928 |   0     |
| plantcity    | Corn__holcus_leaf_spot         |   1 |    100     |      0.966 |   0     |
| plantcity    | Tomato__early_blight           |   1 |    100     |      0.452 | 100     |
| plantcity    | Tomato__fusarium_wilt          |   3 |    100     |      0.762 |   0     |
| plantcity    | Tomato__healthy                |   2 |    100     |      0.832 |   0     |
| plantcity    | Tomato__late_blight            |   1 |    100     |      0.871 |   0     |
| plantcity    | Tomato__leaf_miner             |   2 |    100     |      0.961 |   0     |
| plantcity    | Tomato__leaf_mold              |   1 |    100     |      0.951 |   0     |
| plantcity    | Tomato__septoria_leaf_spot     |   2 |    100     |      0.946 |   0     |
| plantcity    | Tomato__spider_mites           |   3 |    100     |      0.834 |   0     |
| plantcity    | Tomato__verticillium_wilt      |   2 |    100     |      0.708 |   0     |
| plantcity    | Tomato__yellow_leaf_curl_virus |   4 |    100     |      0.843 |   0     |
| plantdoc     | Apple__cedar_apple_rust        |   4 |     75     |      0.862 |   0     |
| plantdoc     | Apple__healthy                 |   2 |    100     |      0.944 |   0     |
| plantdoc     | Apple__scab                    |   5 |    100     |      0.692 |  40     |
| plantdoc     | Corn__common_rust              |   4 |    100     |      0.892 |   0     |
| plantdoc     | Corn__gray_leaf_spot           |   3 |     66.667 |      0.981 |   0     |
| plantdoc     | Tomato__bacterial_spot         |   5 |    100     |      0.839 |   0     |
| plantdoc     | Tomato__early_blight           |   3 |     66.667 |      0.805 |   0     |
| plantdoc     | Tomato__healthy                |   5 |    100     |      0.798 |  20     |
| plantdoc     | Tomato__late_blight            |   2 |    100     |      0.532 |  50     |
| plantdoc     | Tomato__leaf_mold              |   1 |    100     |      0.827 |   0     |
| plantdoc     | Tomato__mosaic_virus           |   2 |     50     |      0.81  |   0     |
| plantdoc     | Tomato__septoria_leaf_spot     |   2 |    100     |      0.865 |   0     |
| plantdoc     | Tomato__yellow_leaf_curl_virus |   5 |     60     |      0.486 |  66.667 |
| plantvillage | Apple__black_rot               |   1 |    100     |      0.959 |   0     |
| plantvillage | Apple__cedar_apple_rust        |   1 |    100     |      0.975 |   0     |
| plantvillage | Apple__healthy                 |   2 |    100     |      0.955 |   0     |
| plantvillage | Apple__scab                    |   2 |    100     |      0.968 |   0     |
| plantvillage | Corn__gray_leaf_spot           |   1 |    100     |      0.979 |   0     |
| plantvillage | Corn__healthy                  |   3 |     66.667 |      0.985 |   0     |
| plantvillage | Corn__northern_leaf_blight     |   1 |    100     |      0.967 |   0     |
| plantvillage | Tomato__bacterial_spot         |   1 |    100     |      0.944 |   0     |
| plantvillage | Tomato__early_blight           |   1 |    100     |      0.949 |   0     |
| plantvillage | Tomato__healthy                |   1 |    100     |      0.935 |   0     |
| plantvillage | Tomato__late_blight            |   2 |    100     |      0.937 |   0     |
| plantvillage | Tomato__leaf_mold              |   1 |    100     |      0.904 |   0     |
| plantvillage | Tomato__septoria_leaf_spot     |   2 |    100     |      0.925 |   0     |
| plantvillage | Tomato__spider_mites           |   2 |    100     |      0.931 |   0     |
| plantvillage | Tomato__yellow_leaf_curl_virus |   1 |    100     |      0.957 |   0     |

## Threshold grid (dev)

|   thr |   min_conf |   coverage |   iou |   wrong |   obj |
|------:|-----------:|-----------:|------:|--------:|------:|
|   0.3 |        0   |      0.994 | 0.819 |   0.105 | 0.764 |
|   0.3 |        0.5 |      0.955 | 0.835 |   0.082 | 0.772 |
|   0.3 |        0.6 |      0.935 | 0.843 |   0.069 | 0.776 |
|   0.3 |        0.7 |      0.883 | 0.854 |   0.066 | 0.76  |
|   0.4 |        0   |      0.994 | 0.818 |   0.105 | 0.763 |
|   0.4 |        0.5 |      0.994 | 0.818 |   0.105 | 0.763 |
|   0.4 |        0.6 |      0.968 | 0.83  |   0.087 | 0.771 |
|   0.4 |        0.7 |      0.916 | 0.851 |   0.064 | 0.775 |
|   0.5 |        0   |      0.994 | 0.817 |   0.105 | 0.761 |
|   0.5 |        0.5 |      0.994 | 0.817 |   0.105 | 0.761 |
|   0.5 |        0.6 |      0.994 | 0.817 |   0.105 | 0.761 |
|   0.5 |        0.7 |      0.955 | 0.838 |   0.075 | 0.778 |
|   0.6 |        0   |      0.994 | 0.812 |   0.111 | 0.754 |
|   0.6 |        0.5 |      0.994 | 0.812 |   0.111 | 0.754 |
|   0.6 |        0.6 |      0.994 | 0.812 |   0.111 | 0.754 |
|   0.6 |        0.7 |      0.974 | 0.823 |   0.093 | 0.764 |
|   0.7 |        0   |      0.981 | 0.821 |   0.099 | 0.762 |
|   0.7 |        0.5 |      0.981 | 0.821 |   0.099 | 0.762 |
|   0.7 |        0.6 |      0.981 | 0.821 |   0.099 | 0.762 |
|   0.7 |        0.7 |      0.981 | 0.821 |   0.099 | 0.762 |

## Feature importance (permutation, ROC-AUC drop)

| feature      |   importance |
|:-------------|-------------:|
| depth_ring   |       0.0262 |
| n_cand       |       0.0178 |
| depth_rel    |       0.0127 |
| centre_dist  |       0.0098 |
| area         |       0.0044 |
| depth_std    |       0.0034 |
| owl_leaf_in  |       0.0027 |
| sharp_rel    |       0.0019 |
| owl_stem_in  |       0.0013 |
| val          |       0.0013 |
| exg          |       0.0011 |
| src_depth    |       0.001  |
| edge         |       0.001  |
| n_leaf_boxes |       0.0009 |
| sat          |       0.0008 |
| bbox_fill    |       0.0008 |
| n_outside    |       0.0008 |
| leafy        |       0.0007 |
| leafy_ring   |       0.0006 |
| rank_area    |       0.0006 |
| sam          |       0.0005 |
| exg_ring     |       0.0004 |
| n_inside     |       0.0004 |
| owl_leaf     |       0.0003 |
| border_frac  |       0.0003 |
| owl_fruit    |       0.0002 |
| owl_stem     |       0.0002 |
| owl_hand     |       0      |
| owl_fruit_in |       0      |
| src_rgb      |       0      |
| borders      |       0      |
| owl_hand_in  |       0      |
| src_box      |       0      |
| owl_text     |       0      |
| owl_text_in  |       0      |
