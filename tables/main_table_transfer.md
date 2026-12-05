| λ | Method | Accuracy | n̄ | J |
|---|---|---|---|---|
| 0.002 | Q-learning (votes+conf) | 0.834 ± 0.001 | 9.53 ± 0.55 | 0.815 ± 0.001 |
| 0.002 | Q-learning (votes only) | 0.836 ± 0.001 | 8.76 ± 0.57 | 0.818 ± 0.000 |
| 0.002 | Double Q-learning (votes+conf) | 0.821 ± 0.002 | 4.57 ± 0.14 | 0.812 ± 0.002 |
| 0.002 | DP-optimal (votes+conf, reference) | 0.832 | 7.78 | 0.816 |
| 0.002 | Fixed-k SC [k=10] | 0.826 | 10.00 | 0.805 |
| 0.002 | Ratio threshold [n_min=3, tau=0.7] | 0.835 | 6.42 | 0.822 |
| 0.002 | Adaptive-Consistency (Beta) [conf=0.9] | 0.837 | 6.68 | **0.823** |
| 0.002 | ESC [w=3] | 0.835 | 6.96 | 0.821 |
| 0.002 | Random stop [p=0.1] | 0.796 | 8.08 | 0.780 |
| 0.002 | Oracle (upper bound) | 0.886 | 1.59 | 0.883 |
| 0.005 | Q-learning (votes+conf) | 0.833 ± 0.002 | 7.13 ± 0.18 | 0.797 ± 0.002 |
| 0.005 | Q-learning (votes only) | 0.832 ± 0.005 | 6.31 ± 0.60 | 0.801 ± 0.002 |
| 0.005 | Double Q-learning (votes+conf) | 0.816 ± 0.003 | 4.08 ± 0.27 | 0.795 ± 0.003 |
| 0.005 | DP-optimal (votes+conf, reference) | 0.828 | 6.05 | 0.797 |
| 0.005 | Fixed-k SC [k=8] | 0.817 | 8.00 | 0.777 |
| 0.005 | Ratio threshold [n_min=3, tau=0.7] | 0.835 | 6.42 | 0.803 |
| 0.005 | Adaptive-Consistency (Beta) [conf=0.8] | 0.824 | 4.18 | **0.803** |
| 0.005 | ESC [w=2] | 0.818 | 4.16 | 0.797 |
| 0.005 | Random stop [p=0.1] | 0.796 | 8.08 | 0.755 |
| 0.005 | Oracle (upper bound) | 0.886 | 1.59 | 0.878 |
| 0.01 | Q-learning (votes+conf) | 0.826 ± 0.002 | 5.33 ± 0.34 | 0.772 ± 0.003 |
| 0.01 | Q-learning (votes only) | 0.820 ± 0.003 | 4.39 ± 0.13 | 0.776 ± 0.002 |
| 0.01 | Double Q-learning (votes+conf) | 0.807 ± 0.001 | 3.45 ± 0.14 | 0.772 ± 0.001 |
| 0.01 | DP-optimal (votes+conf, reference) | 0.821 | 4.58 | 0.775 |
| 0.01 | Fixed-k SC [k=5] | 0.797 | 5.00 | 0.747 |
| 0.01 | Ratio threshold [n_min=2, tau=0.6] | 0.817 | 4.07 | 0.776 |
| 0.01 | Adaptive-Consistency (Beta) [conf=0.8] | 0.824 | 4.18 | **0.782** |
| 0.01 | ESC [w=2] | 0.818 | 4.16 | 0.777 |
| 0.01 | Random stop [p=0.3] | 0.756 | 3.32 | 0.723 |
| 0.01 | Oracle (upper bound) | 0.886 | 1.59 | 0.870 |
| 0.02 | Q-learning (votes+conf) | 0.804 ± 0.006 | 3.33 ± 0.30 | 0.738 ± 0.002 |
| 0.02 | Q-learning (votes only) | 0.805 ± 0.001 | 3.29 ± 0.09 | 0.739 ± 0.002 |
| 0.02 | Double Q-learning (votes+conf) | 0.798 ± 0.002 | 2.94 ± 0.08 | 0.739 ± 0.001 |
| 0.02 | DP-optimal (votes+conf, reference) | 0.802 | 3.04 | 0.741 |
| 0.02 | Fixed-k SC [k=3] | 0.766 | 3.00 | 0.706 |
| 0.02 | Ratio threshold [n_min=2, tau=0.5] | 0.735 | 2.00 | 0.695 |
| 0.02 | Adaptive-Consistency (Beta) [conf=0.8] | 0.824 | 4.18 | **0.740** |
| 0.02 | ESC [w=2] | 0.818 | 4.16 | 0.735 |
| 0.02 | Random stop [p=0.3] | 0.756 | 3.32 | 0.689 |
| 0.02 | Oracle (upper bound) | 0.886 | 1.59 | 0.854 |
| 0.05 | Q-learning (votes+conf) | 0.754 ± 0.001 | 1.75 ± 0.02 | **0.667 ± 0.000** |
| 0.05 | Q-learning (votes only) | 0.706 ± 0.000 | 1.00 ± 0.00 | 0.655 ± 0.000 |
| 0.05 | Double Q-learning (votes+conf) | 0.753 ± 0.002 | 1.74 ± 0.02 | 0.666 ± 0.001 |
| 0.05 | DP-optimal (votes+conf, reference) | 0.755 | 1.76 | 0.667 |
| 0.05 | Fixed-k SC [k=1] | 0.706 | 1.00 | 0.655 |
| 0.05 | Ratio threshold [n_min=1, tau=0.5] | 0.706 | 1.00 | 0.655 |
| 0.05 | Adaptive-Consistency (Beta) [conf=0.5] | 0.706 | 1.00 | 0.655 |
| 0.05 | ESC [w=2] | 0.818 | 4.16 | 0.610 |
| 0.05 | Random stop [p=0.5] | 0.733 | 1.99 | 0.634 |
| 0.05 | Oracle (upper bound) | 0.886 | 1.59 | 0.806 |
