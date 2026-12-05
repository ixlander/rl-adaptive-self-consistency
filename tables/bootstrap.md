| method                         |   lambda | baseline                               |   J_rl |   J_baseline |   delta_J |   ci_lo |   ci_hi |   p_le_0 |
|:-------------------------------|---------:|:---------------------------------------|-------:|-------------:|----------:|--------:|--------:|---------:|
| Q-learning (votes+conf)        |    0.002 | Adaptive-Consistency (Beta) [conf=0.9] | 0.6563 |       0.6609 |   -0.0045 | -0.0067 | -0.0025 |   1      |
| Q-learning (votes+conf)        |    0.005 | Adaptive-Consistency (Beta) [conf=0.8] | 0.6308 |       0.636  |   -0.0052 | -0.0087 | -0.002  |   0.9995 |
| Q-learning (votes+conf)        |    0.01  | Adaptive-Consistency (Beta) [conf=0.8] | 0.5977 |       0.6041 |   -0.0064 | -0.0104 | -0.0027 |   1      |
| Q-learning (votes+conf)        |    0.02  | Fixed-k SC [k=3]                       | 0.5575 |       0.5315 |    0.026  |  0.0175 |  0.0342 |   0      |
| Q-learning (votes+conf)        |    0.05  | Adaptive-Consistency (Beta) [conf=0.5] | 0.4811 |       0.4789 |    0.0022 | -0.0048 |  0.0094 |   0.268  |
| Double Q-learning (votes+conf) |    0.002 | Adaptive-Consistency (Beta) [conf=0.9] | 0.6503 |       0.6609 |   -0.0106 | -0.0175 | -0.0039 |   0.9985 |
| Double Q-learning (votes+conf) |    0.005 | Adaptive-Consistency (Beta) [conf=0.8] | 0.6305 |       0.636  |   -0.0055 | -0.0114 | -0      |   0.975  |
| Double Q-learning (votes+conf) |    0.01  | Adaptive-Consistency (Beta) [conf=0.8] | 0.6025 |       0.6041 |   -0.0016 | -0.0092 |  0.0059 |   0.674  |
| Double Q-learning (votes+conf) |    0.02  | Fixed-k SC [k=3]                       | 0.5591 |       0.5315 |    0.0276 |  0.0198 |  0.035  |   0      |
| Double Q-learning (votes+conf) |    0.05  | Adaptive-Consistency (Beta) [conf=0.5] | 0.4814 |       0.4789 |    0.0025 | -0.0045 |  0.0097 |   0.253  |
