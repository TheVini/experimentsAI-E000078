Test accuracy (%) of the ensemble (mean of member softmax outputs), mean +- std over 8 seeds; member = mean accuracy of one member; NLL in nats; bits in Mbit (counted weights; other parameters at 16 bits in brackets)

| Arm | Members | Ensemble acc. | Member acc. | NLL | Counted Mbit (other) | Train s / seed | Diverged members | Tuning best val / median val |
|---|---|---|---|---|---|---|---|---|
| dense | 1 | 85.97 +- 0.13 | 85.97 | 0.420 | 1.425 (0.053) | 34 | 0 | 85.51 / 84.69 |
| single | 1 | 90.31 +- 0.23 | 90.31 | 0.320 | 1.433 (0.168) | 187 | 0 | 90.23 / 88.80 |
| ens2 | 2 | 90.68 +- 0.18 | 89.25 | 0.277 | 1.416 (0.237) | 230 | 0 | 88.81 / 87.94 |
| ens4 | 4 | 90.14 +- 0.17 | 87.71 | 0.297 | 1.431 (0.336) | 323 | 0 | 87.02 / 85.20 |
| ens8 | 8 | 88.37 +- 0.09 | 85.01 | 0.360 | 1.430 (0.476) | 452 | 0 | 84.37 / 83.14 |

Confirmatory contrasts (Holm over 6)

| Contrast | Estimate [95% CI] (pp) | p (one-sided) | p (Holm) | Shown? |
|---|---|---|---|---|
| A_2: ens2 - dense > +0.5 | +4.71 [+4.53, +4.88] | 1.4e-16 | 8.403e-16 | yes |
| B_2: ens2 - single > -0.5 (non-inferior) | +0.37 [+0.14, +0.59] | 5.369e-07 | 1.611e-06 | yes |
| A_4: ens4 - dense > +0.5 | +4.17 [+4.00, +4.34] | 1.773e-16 | 8.863e-16 | yes |
| B_4: ens4 - single > -0.5 (non-inferior) | -0.17 [-0.39, +0.05] | 0.00306 | 0.006119 | yes |
| A_8: ens8 - dense > +0.5 | +2.40 [+2.28, +2.53] | 8.472e-14 | 3.389e-13 | yes |
| B_8: ens8 - single > -0.5 (non-inferior) | -1.94 [-2.13, -1.74] | 1 | 1 | no |

H1 (A_4 and B_4 both shown): **supported**

Exploratory (uncorrected, 95% CI, pp)

| Comparison | Estimate [95% CI] |
|---|---|
| single vs dense | +4.34 [+4.14, +4.55] |
| ens2 vs single | +0.37 [+0.14, +0.59] |
| ens2 vs dense | +4.71 [+4.53, +4.88] |
| ens2 gain over members | +1.43 [+1.27, +1.60] |
| ens4 vs single | -0.17 [-0.39, +0.05] |
| ens4 vs dense | +4.17 [+4.00, +4.34] |
| ens4 gain over members | +2.43 [+2.28, +2.59] |
| ens8 vs single | -1.94 [-2.13, -1.74] |
| ens8 vs dense | +2.40 [+2.28, +2.53] |
| ens8 gain over members | +3.36 [+3.28, +3.45] |
