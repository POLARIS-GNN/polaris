# POLARIS vs POLARIS-U by degree and local homophily (Supp. Table S25)

Test nodes pooled over the 10 splits (Cora: 10 seeds on the public split); a node can be predicted in several splits. Accuracy in %; p: paired sign-flip permutation test with the split as the unit (exact).

## Texas (test nodes: mean degree 3.8, median 2)

By degree:

| bin | n | POLARIS | POLARIS-U | POLARIS - POLARIS-U | p (split permutation) |
|---|---|---|---|---|---|
| 1-2 | 251 | 83.7 | 81.3 | +2.4 | 0.258 |
| 3-4 | 76 | 86.8 | 65.8 | +21.1 | 0.008 |
| >=5 | 43 | 53.5 | 25.6 | +27.9 | 0.016 |

By local homophily (degree >= 1):

| bin | n | POLARIS | POLARIS-U | POLARIS - POLARIS-U | p (split permutation) |
|---|---|---|---|---|---|
| h_i=0 | 326 | 81.9 | 72.1 | +9.8 | 0.008 |
| 0<h_i<0.5 | 26 | 69.2 | 53.8 | +15.4 | 0.125 |
| h_i>=0.5 | 18 | 77.8 | 88.9 | -11.1 | 1.000 |

## Wisconsin (test nodes: mean degree 4.2, median 2)

By degree:

| bin | n | POLARIS | POLARIS-U | POLARIS - POLARIS-U | p (split permutation) |
|---|---|---|---|---|---|
| 1-2 | 265 | 87.9 | 81.1 | +6.8 | 0.008 |
| 3-4 | 144 | 83.3 | 78.5 | +4.9 | 0.375 |
| >=5 | 101 | 76.2 | 59.4 | +16.8 | 0.006 |

By local homophily (degree >= 1):

| bin | n | POLARIS | POLARIS-U | POLARIS - POLARIS-U | p (split permutation) |
|---|---|---|---|---|---|
| h_i=0 | 339 | 84.1 | 73.2 | +10.9 | 0.004 |
| 0<h_i<0.5 | 65 | 75.4 | 63.1 | +12.3 | 0.094 |
| h_i>=0.5 | 106 | 90.6 | 93.4 | -2.8 | 0.359 |

## Cornell (test nodes: mean degree 2.6, median 2)

By degree:

| bin | n | POLARIS | POLARIS-U | POLARIS - POLARIS-U | p (split permutation) |
|---|---|---|---|---|---|
| 1-2 | 252 | 80.2 | 69.0 | +11.1 | 0.012 |
| 3-4 | 71 | 78.9 | 56.3 | +22.5 | 0.008 |
| >=5 | 47 | 53.2 | 36.2 | +17.0 | 0.062 |

By local homophily (degree >= 1):

| bin | n | POLARIS | POLARIS-U | POLARIS - POLARIS-U | p (split permutation) |
|---|---|---|---|---|---|
| h_i=0 | 289 | 77.5 | 59.5 | +18.0 | 0.002 |
| 0<h_i<0.5 | 42 | 61.9 | 61.9 | +0.0 | 0.625 |
| h_i>=0.5 | 39 | 84.6 | 84.6 | +0.0 | 0.812 |

## Actor (test nodes: mean degree 7.2, median 4)

By degree:

| bin | n | POLARIS | POLARIS-U | POLARIS - POLARIS-U | p (split permutation) |
|---|---|---|---|---|---|
| 1-2 | 5702 | 34.6 | 33.7 | +0.9 | 0.186 |
| 3-4 | 2949 | 37.7 | 35.3 | +2.4 | 0.068 |
| >=5 | 6549 | 35.0 | 33.3 | +1.7 | 0.006 |

By local homophily (degree >= 1):

| bin | n | POLARIS | POLARIS-U | POLARIS - POLARIS-U | p (split permutation) |
|---|---|---|---|---|---|
| h_i=0 | 6196 | 33.1 | 30.4 | +2.7 | 0.008 |
| 0<h_i<0.5 | 6492 | 36.2 | 34.5 | +1.8 | 0.014 |
| h_i>=0.5 | 2512 | 38.8 | 40.8 | -2.0 | 0.119 |

## Cora (test nodes: mean degree 3.7, median 3)

By degree:

| bin | n | POLARIS | POLARIS-U | POLARIS - POLARIS-U | p (split permutation) |
|---|---|---|---|---|---|
| 1-2 | 4000 | 65.8 | 74.2 | -8.5 | 0.002 |
| 3-4 | 3480 | 71.4 | 83.4 | -12.0 | 0.002 |
| >=5 | 2520 | 74.8 | 83.2 | -8.5 | 0.004 |

By local homophily (degree >= 1):

| bin | n | POLARIS | POLARIS-U | POLARIS - POLARIS-U | p (split permutation) |
|---|---|---|---|---|---|
| h_i=0 | 600 | 31.2 | 28.2 | +3.0 | 0.047 |
| 0<h_i<0.5 | 580 | 40.7 | 41.4 | -0.7 | 0.723 |
| h_i>=0.5 | 8820 | 74.6 | 85.7 | -11.1 | 0.002 |

## Roman-empire (test nodes: mean degree 2.9, median 3)

By degree:

| bin | n | POLARIS | POLARIS-U | POLARIS - POLARIS-U | p (split permutation) |
|---|---|---|---|---|---|
| 1-2 | 23618 | 79.7 | 81.0 | -1.3 | 0.014 |
| 3-4 | 28877 | 70.3 | 72.5 | -2.1 | 0.002 |
| >=5 | 4165 | 43.8 | 45.7 | -1.9 | 0.070 |

By local homophily (degree >= 1):

| bin | n | POLARIS | POLARIS-U | POLARIS - POLARIS-U | p (split permutation) |
|---|---|---|---|---|---|
| h_i=0 | 50238 | 74.8 | 76.1 | -1.3 | 0.004 |
| 0<h_i<0.5 | 3966 | 49.2 | 53.8 | -4.6 | 0.002 |
| h_i>=0.5 | 2456 | 57.9 | 63.8 | -5.9 | 0.004 |

## Amazon-ratings (test nodes: mean degree 7.6, median 5)

By degree:

| bin | n | POLARIS | POLARIS-U | POLARIS - POLARIS-U | p (split permutation) |
|---|---|---|---|---|---|
| >=5 | 61230 | 40.8 | 42.0 | -1.1 | 0.002 |

By local homophily (degree >= 1):

| bin | n | POLARIS | POLARIS-U | POLARIS - POLARIS-U | p (split permutation) |
|---|---|---|---|---|---|
| h_i=0 | 9904 | 14.0 | 13.1 | +0.8 | 0.002 |
| 0<h_i<0.5 | 30266 | 35.4 | 36.1 | -0.7 | 0.002 |
| h_i>=0.5 | 21060 | 61.4 | 64.0 | -2.6 | 0.002 |

## Minesweeper (test nodes: mean degree 7.9, median 8)

By degree:

| bin | n | POLARIS | POLARIS-U | POLARIS - POLARIS-U | p (split permutation) |
|---|---|---|---|---|---|
| 3-4 | 14 | 100.0 | 100.0 | +0.0 | 1.000 |
| >=5 | 24986 | 82.4 | 81.1 | +1.4 | 0.002 |

By local homophily (degree >= 1):

| bin | n | POLARIS | POLARIS-U | POLARIS - POLARIS-U | p (split permutation) |
|---|---|---|---|---|---|
| h_i=0 | 867 | 27.5 | 9.0 | +18.5 | 0.004 |
| 0<h_i<0.5 | 4004 | 27.1 | 14.6 | +12.5 | 0.004 |
| h_i>=0.5 | 20129 | 95.8 | 97.4 | -1.6 | 0.014 |

