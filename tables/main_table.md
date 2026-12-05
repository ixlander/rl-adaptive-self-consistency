| λ | Method | Accuracy | n̄ | J |
|---|---|---|---|---|
| 0.002 | Q-learning (votes+conf) | 0.677 ± 0.001 | 10.55 ± 0.38 | 0.656 ± 0.001 |
| 0.002 | Q-learning (votes only) | 0.679 ± 0.001 | 11.01 ± 0.43 | 0.657 ± 0.002 |
| 0.002 | Double Q-learning (votes+conf) | 0.662 ± 0.002 | 5.79 ± 0.15 | 0.650 ± 0.002 |
| 0.002 | DP-optimal (votes+conf, reference) | 0.680 | 9.16 | 0.661 |
| 0.002 | Fixed-k SC [k=10] | 0.664 | 10.00 | 0.644 |
| 0.002 | Ratio threshold [n_min=3, tau=0.7] | 0.677 | 9.28 | 0.659 |
| 0.002 | Adaptive-Consistency (Beta) [conf=0.9] | 0.679 | 9.27 | **0.661** |
| 0.002 | ESC [w=3] | 0.679 | 9.83 | 0.659 |
| 0.002 | Random stop [p=0.1] | 0.630 | 8.08 | 0.614 |
| 0.002 | Oracle (upper bound) | 0.743 | 1.85 | 0.740 |
| 0.005 | Q-learning (votes+conf) | 0.675 ± 0.002 | 8.93 ± 0.31 | 0.631 ± 0.002 |
| 0.005 | Q-learning (votes only) | 0.677 ± 0.002 | 8.67 ± 0.66 | 0.634 ± 0.001 |
| 0.005 | Double Q-learning (votes+conf) | 0.656 ± 0.003 | 5.14 ± 0.28 | 0.631 ± 0.003 |
| 0.005 | DP-optimal (votes+conf, reference) | 0.673 | 7.52 | 0.636 |
| 0.005 | Fixed-k SC [k=8] | 0.655 | 8.00 | 0.615 |
| 0.005 | Ratio threshold [n_min=3, tau=0.7] | 0.677 | 9.28 | 0.631 |
| 0.005 | Adaptive-Consistency (Beta) [conf=0.8] | 0.668 | 6.39 | **0.636** |
| 0.005 | ESC [w=2] | 0.666 | 6.64 | 0.632 |
| 0.005 | Random stop [p=0.1] | 0.630 | 8.08 | 0.589 |
| 0.005 | Oracle (upper bound) | 0.743 | 1.85 | 0.734 |
| 0.01 | Q-learning (votes+conf) | 0.667 ± 0.003 | 6.89 ± 0.33 | 0.598 ± 0.002 |
| 0.01 | Q-learning (votes only) | 0.663 ± 0.004 | 6.33 ± 0.22 | 0.600 ± 0.002 |
| 0.01 | Double Q-learning (votes+conf) | 0.646 ± 0.002 | 4.34 ± 0.10 | 0.602 ± 0.002 |
| 0.01 | DP-optimal (votes+conf, reference) | 0.662 | 5.72 | 0.605 |
| 0.01 | Fixed-k SC [k=5] | 0.627 | 5.00 | 0.577 |
| 0.01 | Ratio threshold [n_min=2, tau=0.6] | 0.660 | 6.74 | 0.592 |
| 0.01 | Adaptive-Consistency (Beta) [conf=0.8] | 0.668 | 6.39 | **0.604** |
| 0.01 | ESC [w=2] | 0.666 | 6.64 | 0.599 |
| 0.01 | Random stop [p=0.3] | 0.579 | 3.32 | 0.546 |
| 0.01 | Oracle (upper bound) | 0.743 | 1.85 | 0.725 |
| 0.02 | Q-learning (votes+conf) | 0.641 ± 0.006 | 4.18 ± 0.43 | 0.557 ± 0.004 |
| 0.02 | Q-learning (votes only) | 0.642 ± 0.002 | 4.11 ± 0.08 | **0.559 ± 0.003** |
| 0.02 | Double Q-learning (votes+conf) | 0.631 ± 0.002 | 3.58 ± 0.05 | 0.559 ± 0.002 |
| 0.02 | DP-optimal (votes+conf, reference) | 0.637 | 3.70 | 0.563 |
| 0.02 | Fixed-k SC [k=3] | 0.592 | 3.00 | 0.532 |
| 0.02 | Ratio threshold [n_min=2, tau=0.5] | 0.557 | 2.06 | 0.516 |
| 0.02 | Adaptive-Consistency (Beta) [conf=0.8] | 0.668 | 6.39 | 0.540 |
| 0.02 | ESC [w=2] | 0.666 | 6.64 | 0.533 |
| 0.02 | Random stop [p=0.3] | 0.579 | 3.32 | 0.512 |
| 0.02 | Oracle (upper bound) | 0.743 | 1.85 | 0.706 |
| 0.05 | Q-learning (votes+conf) | 0.568 ± 0.002 | 1.73 ± 0.03 | 0.481 ± 0.000 |
| 0.05 | Q-learning (votes only) | 0.531 ± 0.000 | 1.04 ± 0.00 | 0.479 ± 0.000 |
| 0.05 | Double Q-learning (votes+conf) | 0.568 ± 0.001 | 1.72 ± 0.03 | **0.481 ± 0.001** |
| 0.05 | DP-optimal (votes+conf, reference) | 0.568 | 1.75 | 0.481 |
| 0.05 | Fixed-k SC [k=1] | 0.515 | 1.00 | 0.465 |
| 0.05 | Ratio threshold [n_min=1, tau=0.5] | 0.532 | 1.09 | 0.477 |
| 0.05 | Adaptive-Consistency (Beta) [conf=0.5] | 0.531 | 1.04 | 0.479 |
| 0.05 | ESC [w=2] | 0.666 | 6.64 | 0.333 |
| 0.05 | Random stop [p=0.5] | 0.548 | 1.99 | 0.449 |
| 0.05 | Oracle (upper bound) | 0.743 | 1.85 | 0.651 |
