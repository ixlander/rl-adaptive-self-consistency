| method                         |   lambda | baseline                               |   J_rl |   J_baseline |   delta_J |   ci_lo |   ci_hi |   p_le_0 |
|:-------------------------------|---------:|:---------------------------------------|-------:|-------------:|----------:|--------:|--------:|---------:|
| Q-learning (votes+conf)        |    0.002 | Adaptive-Consistency (Beta) [conf=0.9] | 0.8147 |       0.8232 |   -0.0086 | -0.0108 | -0.0065 |   1      |
| Q-learning (votes+conf)        |    0.005 | Adaptive-Consistency (Beta) [conf=0.8] | 0.7974 |       0.8029 |   -0.0055 | -0.0091 | -0.0021 |   0.9975 |
| Q-learning (votes+conf)        |    0.01  | Adaptive-Consistency (Beta) [conf=0.8] | 0.7724 |       0.782  |   -0.0096 | -0.013  | -0.0063 |   1      |
| Q-learning (votes+conf)        |    0.02  | Fixed-k SC [k=3]                       | 0.7378 |       0.7061 |    0.0317 |  0.0253 |  0.0382 |   0      |
| Q-learning (votes+conf)        |    0.05  | Adaptive-Consistency (Beta) [conf=0.5] | 0.6667 |       0.6555 |    0.0112 |  0.0032 |  0.0195 |   0.0035 |
| Double Q-learning (votes+conf) |    0.002 | Adaptive-Consistency (Beta) [conf=0.9] | 0.812  |       0.8232 |   -0.0113 | -0.0168 | -0.0062 |   1      |
| Double Q-learning (votes+conf) |    0.005 | Adaptive-Consistency (Beta) [conf=0.8] | 0.7953 |       0.8029 |   -0.0076 | -0.0122 | -0.0034 |   0.9995 |
| Double Q-learning (votes+conf) |    0.01  | Adaptive-Consistency (Beta) [conf=0.8] | 0.7725 |       0.782  |   -0.0096 | -0.0147 | -0.0047 |   1      |
| Double Q-learning (votes+conf) |    0.02  | Fixed-k SC [k=3]                       | 0.7395 |       0.7061 |    0.0334 |  0.0279 |  0.0391 |   0      |
| Double Q-learning (votes+conf) |    0.05  | Adaptive-Consistency (Beta) [conf=0.5] | 0.6662 |       0.6555 |    0.0107 |  0.0028 |  0.0188 |   0.0055 |
