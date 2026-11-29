# Numbers behind the slides

Training: 13 flights, 8997 windows, 68 features. Test: 6 flights, 4431 windows.

## Cross-validation (mean over 5 grouped folds, as in train.py)

|  | maneuver_recall | maneuver_recall_only_foreground | precision | accuracy |
|---|---|---|---|---|
| LDA (svd) | 0.478 | 0.697 | 0.776 | 0.733 |
| LDA (lsqr, auto shrinkage) | 0.48 | 0.688 | 0.767 | 0.727 |
| Random Forest | 0.623 | 0.794 | 0.855 | 0.834 |

## Cross-validation, pooled out-of-fold predictions (as in the train_cv plots)

|  | maneuver_recall | maneuver_recall_only_foreground | precision | accuracy |
|---|---|---|---|---|
| LDA (svd) | 0.47 | 0.692 | 0.77 | 0.735 |
| LDA (lsqr, auto shrinkage) | 0.473 | 0.679 | 0.759 | 0.73 |
| Random Forest | 0.62 | 0.776 | 0.846 | 0.835 |

## Per-class maneuver recall, pooled out-of-fold (detected / total)

|  | LDA (svd) | LDA (lsqr, auto shrinkage) | Random Forest |
|---|---|---|---|
| no maneuver | 0.248 (39/157) | 0.268 (42/157) | 0.465 (73/157) |
| hover | 0.962 (25/26) | 0.962 (25/26) | 0.923 (24/26) |
| climb | 0.476 (10/21) | 0.333 (7/21) | 0.810 (17/21) |
| descent | 0.667 (14/21) | 0.619 (13/21) | 0.619 (13/21) |
| straight and level | 0.379 (11/29) | 0.414 (12/29) | 0.586 (17/29) |
| right turn | 0.905 (19/21) | 0.905 (19/21) | 0.810 (17/21) |
| left turn | 0.864 (19/22) | 0.864 (19/22) | 0.773 (17/22) |
| autorotation | 0.625 (10/16) | 0.688 (11/16) | 1.000 (16/16) |

## Per-class window recall, pooled out-of-fold

|  | LDA (svd) | LDA (lsqr, auto shrinkage) | Random Forest |
|---|---|---|---|
| no maneuver | 0.66 | 0.666 | 0.801 |
| hover | 0.985 | 0.991 | 0.944 |
| climb | 0.777 | 0.672 | 0.877 |
| descent | 0.786 | 0.793 | 0.854 |
| straight and level | 0.67 | 0.652 | 0.751 |
| right turn | 0.93 | 0.932 | 0.902 |
| left turn | 0.864 | 0.86 | 0.873 |
| autorotation | 0.792 | 0.789 | 0.977 |

## Confusion matrix, cross-validation: LDA (svd) (rows = true)

|  | no maneuver | hover | climb | descent | straight and level | right turn | left turn | autorotation |
|---|---|---|---|---|---|---|---|---|
| no maneuver | 3231 | 498 | 274 | 183 | 314 | 166 | 204 | 28 |
| hover | 10 | 670 | 0 | 0 | 0 | 0 | 0 | 0 |
| climb | 154 | 0 | 554 | 0 | 5 | 0 | 0 | 0 |
| descent | 55 | 0 | 0 | 578 | 88 | 0 | 0 | 14 |
| straight and level | 211 | 0 | 0 | 12 | 453 | 0 | 0 | 0 |
| right turn | 35 | 0 | 0 | 0 | 0 | 464 | 0 | 0 |
| left turn | 29 | 0 | 0 | 1 | 31 | 0 | 389 | 0 |
| autorotation | 2 | 0 | 0 | 68 | 1 | 0 | 1 | 274 |

## Confusion matrix, cross-validation: LDA (lsqr, auto shrinkage) (rows = true)

|  | no maneuver | hover | climb | descent | straight and level | right turn | left turn | autorotation |
|---|---|---|---|---|---|---|---|---|
| no maneuver | 3262 | 495 | 264 | 179 | 303 | 161 | 207 | 27 |
| hover | 6 | 674 | 0 | 0 | 0 | 0 | 0 | 0 |
| climb | 229 | 0 | 479 | 0 | 5 | 0 | 0 | 0 |
| descent | 58 | 0 | 0 | 583 | 79 | 0 | 0 | 15 |
| straight and level | 225 | 0 | 0 | 10 | 441 | 0 | 0 | 0 |
| right turn | 34 | 0 | 0 | 0 | 0 | 465 | 0 | 0 |
| left turn | 27 | 0 | 0 | 1 | 35 | 0 | 387 | 0 |
| autorotation | 2 | 0 | 0 | 70 | 1 | 0 | 0 | 273 |

## Confusion matrix, cross-validation: Random Forest (rows = true)

|  | no maneuver | hover | climb | descent | straight and level | right turn | left turn | autorotation |
|---|---|---|---|---|---|---|---|---|
| no maneuver | 3925 | 122 | 153 | 143 | 377 | 74 | 78 | 26 |
| hover | 38 | 642 | 0 | 0 | 0 | 0 | 0 | 0 |
| climb | 82 | 0 | 625 | 0 | 6 | 0 | 0 | 0 |
| descent | 68 | 0 | 0 | 628 | 23 | 0 | 0 | 16 |
| straight and level | 163 | 0 | 0 | 5 | 508 | 0 | 0 | 0 |
| right turn | 49 | 0 | 0 | 0 | 0 | 450 | 0 | 0 |
| left turn | 44 | 0 | 0 | 0 | 13 | 0 | 393 | 0 |
| autorotation | 6 | 0 | 0 | 2 | 0 | 0 | 0 | 338 |

## Test flights: Random Forest (evaluated once)

|  | maneuver_recall | maneuver_recall_only_foreground | precision | accuracy |
|---|---|---|---|---|
| 0 | 0.662 | 0.923 | 0.861 | 0.841 |

### Per-class maneuver recall on test (detected / total)

|  | detected | total | recall |
|---|---|---|---|
| no maneuver | 32.0 | 79.0 | 0.405 |
| hover | 13.0 | 13.0 | 1.0 |
| climb | 8.0 | 12.0 | 0.667 |
| descent | 10.0 | 10.0 | 1.0 |
| straight and level | 11.0 | 12.0 | 0.917 |
| right turn | 10.0 | 11.0 | 0.909 |
| left turn | 11.0 | 11.0 | 1.0 |
| autorotation | 9.0 | 9.0 | 1.0 |

### Per-class window recall on test

|  | window recall |
|---|---|
| no maneuver | 0.743 |
| hover | 0.965 |
| climb | 0.826 |
| descent | 0.98 |
| straight and level | 0.912 |
| right turn | 0.954 |
| left turn | 0.968 |
| autorotation | 0.971 |

### Confusion matrix on test (rows = true)

|  | no maneuver | hover | climb | descent | straight and level | right turn | left turn | autorotation |
|---|---|---|---|---|---|---|---|---|
| no maneuver | 1606 | 69 | 109 | 86 | 188 | 48 | 49 | 6 |
| hover | 13 | 359 | 0 | 0 | 0 | 0 | 0 | 0 |
| climb | 58 | 0 | 337 | 0 | 13 | 0 | 0 | 0 |
| descent | 3 | 0 | 0 | 341 | 0 | 0 | 0 | 4 |
| straight and level | 11 | 18 | 0 | 0 | 300 | 0 | 0 | 0 |
| right turn | 15 | 0 | 0 | 0 | 0 | 310 | 0 | 0 |
| left turn | 9 | 0 | 0 | 0 | 0 | 0 | 273 | 0 |
| autorotation | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 200 |

Misclassified test windows: 705; involving 'no maneuver' (true or predicted): 670 (95.0%).

### Test windows: signal medians by true / predicted class

|  | windows | median vertical speed [m/s] | median ground speed [m/s] | median on-ground share |
|---|---|---|---|---|
| true no maneuver, predicted no maneuver | 1606.0 | 0.01 | 19.06 | 0.0 |
| true no maneuver, predicted climb | 109.0 | 3.66 | 36.07 | 0.0 |
| true climb | 408.0 | 3.44 | 36.3 | 0.0 |
| true no maneuver, predicted descent | 86.0 | -3.61 | 40.23 | 0.0 |
| true descent | 348.0 | -4.18 | 38.19 | 0.0 |
| true no maneuver, predicted straight and level | 188.0 | 0.15 | 48.99 | 0.0 |
| true straight and level | 329.0 | -0.01 | 48.94 | 0.0 |
| true no maneuver, predicted hover | 69.0 | 0.0 | 0.42 | 0.0 |
| true hover | 372.0 | -0.0 | 0.26 | 0.0 |

### 'No maneuver' segments on test by length (approx. windows x stride)

|  | detected | segments | recall |
|---|---|---|---|
| < 30 s | 8.0 | 21.0 | 0.381 |
| 30-60 s | 8.0 | 30.0 | 0.267 |
| > 60 s | 16.0 | 28.0 | 0.571 |
