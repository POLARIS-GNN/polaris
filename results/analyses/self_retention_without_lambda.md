# Self-retention without lambda (lambda = 0, gate kept): learned vs uniform attention

Accuracy in % (10 splits; Cora: 10 seeds), paired Wilcoxon p over the splits.

| family | graph | full model | λ=0, learned | λ=0, uniform | learned − uniform (p) | self mass learned / uniform |
|---|---|---|---|---|---|---|
| S | Roman-empire | 72.1 | 68.7 | 70.1 | -1.5 (0.002) | 0.265 / 0.271 |
| S | Amazon-ratings | 40.7 | 36.8 | 36.8 | +0.0 (1.000) | 0.137 / 0.137 |
| S | Minesweeper | 82.4 | 81.8 | 82.8 | -0.9 (0.016) | 0.106 / 0.113 |
| S | Texas | 78.1 | 75.7 | 74.3 | +1.4 (0.617) | 0.552 / 0.524 |
| S | Wisconsin | 84.3 | 81.4 | 81.4 | +0.0 (0.766) | 0.524 / 0.480 |
| S | Cornell | 74.6 | 65.9 | 65.1 | +0.8 (1.000) | 0.528 / 0.504 |
| S | Actor | 35.4 | 35.3 | 35.1 | +0.3 (0.678) | 0.511 / 0.510 |
| S | Cora | 70.4 | 74.4 | 74.6 | -0.3 (0.576) | 0.275 / 0.275 |
| U | Roman-empire | 74.1 | 75.9 | 74.6 | +1.3 (0.002) | 0.257 / 0.271 |
| U | Amazon-ratings | 41.9 | 42.3 | 42.2 | +0.0 (0.768) | 0.137 / 0.137 |
| U | Minesweeper | 80.7 | 80.6 | 81.7 | -1.1 (0.021) | 0.108 / 0.113 |
| U | Texas | 69.2 | 65.9 | 67.0 | -1.1 (0.656) | 0.541 / 0.524 |
| U | Wisconsin | 76.7 | 73.9 | 78.4 | -4.5 (0.016) | 0.519 / 0.480 |
| U | Cornell | 62.2 | 60.3 | 61.4 | -1.1 (0.766) | 0.534 / 0.504 |
| U | Actor | 33.8 | 32.1 | 33.2 | -1.1 (0.027) | 0.514 / 0.510 |
| U | Cora | 79.9 | 79.2 | 79.0 | +0.2 (0.738) | 0.275 / 0.275 |
