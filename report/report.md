---
title: "Learning When to Stop Sampling: Adaptive Self-Consistency for LLM Reasoning with Q-Learning"
author: "Maxim Abakarov (KBTU) — RL26, Endterm project (solo)"
date: "December 2026"
---

## Abstract

Self-consistency (SC) improves the reasoning accuracy of large language models by sampling several
solutions and returning the majority answer, but it spends the same number of samples on every
question. We cast the decision *"draw another sample or stop and answer"* as a finite-horizon
Markov decision process (optimal stopping) whose state contains the vote counts of the two leading
answers and a binned model confidence, and whose reward is correctness minus a per-sample cost λ.
A tabular Q-learning agent is trained on 25 600 cached samples of Qwen2.5-1.5B-Instruct on MATH
problems and evaluated on MATH-500 with 5 seeds. At λ = 0.002 it matches the accuracy of SC with
16 samples (0.677 vs 0.680) with **34% fewer samples**; at λ = 0.01 it keeps 92% of the SC@16 gain
with 57% fewer samples. It stays within 0.005 J of a dynamic-programming optimum, beats fixed-k SC
at every cost, and beats all tuned heuristics at λ = 0.02 (+0.026 J, 95% CI [0.018, 0.034]),
but trails a tuned Adaptive-Consistency rule by ≈0.005 J at small λ. We trace this gap to
maximization bias and show how Double Q-learning flips its sign.

## 1. Problem and motivation

LLMs are stochastic reasoners: sampling the same math question at temperature 0.7 gives different
chains of thought and different final answers. **Self-consistency** [Wang et al., 2022] samples N
solutions and returns the most frequent answer; it is a standard way to buy accuracy with
test-time compute. Its cost grows linearly in N, and N is the same for every question:

* on an **easy** question the first two or three samples already agree and the rest are wasted;
* on a **hard** question the answers are spread out and a fixed N may be too small;
* on a **hopeless** question the model is consistently wrong and more samples do not help.

Existing adaptive methods stop with **hand-designed rules**: Adaptive-Consistency
[Aggarwal et al., 2023] stops when a Beta posterior is confident that the leader beats the
runner-up; Early-Stopping SC (ESC) [Li et al., 2024] stops when a window of samples is unanimous;
newer work adds confidence signals or Bayesian criteria (CGES, ReASC, Optimal Bayesian Stopping,
CASE). These rules have hand-tuned thresholds and do not optimize the accuracy–cost trade-off
directly. We learn the stopping rule instead.

## 2. Why reinforcement learning

1. **Sequential decisions.** After every sample the agent decides again, and each SAMPLE changes
   the state (the votes). This is not one-shot classification and not a contextual bandit.
2. **Delayed reward.** Correctness is only known when the agent stops; the costs accumulate
   before that.
3. **Explicit trade-off.** The cost of a sample, λ, is part of the reward, so the agent maximizes
   exactly the reported objective `J = Accuracy − λ·n̄`.
4. **No supervision for "the right number of samples".** The policy is learned from interaction.
5. **Model-free.** Q-learning needs no transition model; the distribution of LLM answers is unknown
   a priori and changes with the model and domain. To check correctness we also solve the same MDP
   with dynamic programming on an *estimated* model (§4.3); Q-learning should approach it.

## 3. MDP formulation

For every problem q a pool of **K = 32** LLM answers is generated once. An episode is one problem
plus a uniformly random permutation of its pool; the first sample is drawn automatically.

| Element | Definition |
|---|---|
| State | `s = (n, c1, c2, b)`: samples drawn n ∈ {1..16}; votes for the leader c1 and the runner-up c2; confidence bin b ∈ {0,1,2} of the leader's mean token log-probability (tertiles fitted on train). Invalid answers raise n but do not vote. Leader ties: higher summed confidence, then earlier answer. |
| Actions | `a ∈ {STOP, SAMPLE}`; at n = N_max = 16 only STOP. |
| Reward | `r = −λ` for SAMPLE; `r = 1[leader = gold]` for STOP (0 if there is no valid answer). |
| Transition | SAMPLE reveals the next answer of the permutation (sampling without replacement from real cached outputs). |
| Termination | STOP, or n = 16. Discount γ = 1 (finite horizon, cost already in r). |
| Size | 17 × 17 × 17 × 3 = 14 739 indexed states; ≈1 400 reachable on train; ≈950 visited per run. |

The return is `G = 1[correct] − λ(n_stop − 1)`; we report `J = Accuracy − λ·n̄` (counting the first
sample), which differs from E[G] by the constant λ. The gold answer is used only for the reward:
the policy sees `s` only and can be applied to unlabeled questions. Invariants
`c1 ≥ c2 ≥ 0`, `c1 + c2 ≤ n ≤ 16` are enforced and property-tested.

## 4. Algorithms

### 4.1 Tabular Q-learning (main method)

Off-policy TD control [Sutton & Barto, §6.5]:

`Q(s,a) ← Q(s,a) + α_t(s,a) [ r + max_a' Q(s',a') − Q(s,a) ]`,  `Q(terminal,·) = 0`,

where the max at n = 16 is over STOP only. Settings (all in `configs/default.yaml`):

* step size `α_t(s,a) = N(s,a)^−0.7` (visit counts) — satisfies Robbins–Monro
  (`Σα = ∞`, `Σα² < ∞`);
* ε-greedy behaviour, ε decays linearly 1.0 → 0.05 over the first 60% of episodes;
* 10⁶ episodes per run, Q initialized at 0, greedy evaluation with ties broken toward STOP.

The episode budget and the step-size floor were chosen on the **val** split by the gap to the DP
optimum (`docs/DECISIONS.md`): the planned floor α ≥ 0.01 left Q-values with noise of order
√(α/2)·σ ≈ 0.035 — larger than the λ-sized differences Q(STOP) − Q(SAMPLE) that decide the
policy — and tripled the gap to DP (val gap 0.0106 → 0.0037).

**Implementation note.** In this MDP the sequence of states does not depend on the actions (the
agent only chooses *when* to stop). Training therefore walks precomputed, vectorized state
trajectories; the Gymnasium environment is kept as a step-by-step reference and the tests check
that both give identical states, rewards and majority@k.

### 4.2 SARSA and Double Q-learning

**SARSA** (on-policy) replaces the max with `Q(s', a')` for the ε-greedy next action (E8).
**Double Q-learning** [van Hasselt, 2010; Sutton & Barto §6.7] keeps two tables; a coin decides
which is updated, the updated table picks `argmax_a' Q_A(s',a')` and the other evaluates it. It
was **added after** the first results, to test the maximization-bias diagnosis of §7.3; its
budget (2·10⁶ episodes) was chosen on val. Q-learning remains the main, pre-registered method.

### 4.3 DP reference (model-based optimum on the same abstraction)

On the train pool we roll out "always SAMPLE to 16" on 200 permutations per problem, estimate
`P̂(s'|s)` and `p̂(s) = P(leader correct | s)` by counting, and solve by backward induction:
`V(s) = p̂(s)` at n = 16, otherwise `V(s) = max(p̂(s), −λ + Σ P̂(s'|s) V(s'))`. The greedy
DP policy is the optimum *for this state abstraction and this empirical model*.

## 5. Data

* **Generator:** Qwen2.5-1.5B-Instruct, system prompt "Please reason step by step, and put your
  final answer within \boxed{}.", temperature 0.7, top-p 0.95, max 2048 new tokens, K = 32
  samples per problem, vLLM 0.34.0 on 2× Tesla T4 (Kaggle, 3 h). The cache (4 MB) is committed
  with sha256 checks.
* **Splits:** train 800 / val 200 problems from the MATH *train* split (stratified by subject ×
  level, seed 42, dataset revisions pinned; 0 overlap with MATH-500); test = MATH-500;
  transfer = 500 GSM8K test problems.
* **Answers:** content of the last `\boxed{}`; equivalent answers are clustered per problem with
  math-verify (union-find), correctness via `math_verify.verify`. On GSM8K the model often ends with
  "The answer is N." instead of a box, so for GSM8K only we fall back to the last number in the
  text (lm-eval "flexible-extract"); this raised valid answers from 81.4% to 100%.
* **Pilot / gate.** 50 MATH-train problems × 8 samples: pass@1 0.52 and +12 pp from voting, but
  only 93.5% valid answers because 6% of generations were cut at 1024 tokens; raising the limit to
  2048 removed all truncations (estimated 99.5% valid).

| Split | Problems | Valid | pass@1 | maj@4 | maj@8 | maj@16 | 0% correct | 100% correct |
|---|---|---|---|---|---|---|---|---|
| train | 800 | 96.6% | 0.553 | 0.646 | 0.679 | 0.693 | 14% | 13% |
| val | 200 | 96.9% | 0.538 | 0.630 | 0.667 | 0.685 | 17% | 10% |
| test (MATH-500) | 500 | 96.4% | 0.515 | 0.614 | 0.655 | 0.682 | 12% | 9% |
| transfer (GSM8K) | 500 | 100% | 0.701 | 0.791 | 0.817 | 0.835 | 4% | 20% |

Voting adds +14–17 pp on MATH: there is real headroom for
an adaptive policy, and difficulty is well spread (test pass@1 by level 1→5: 0.82, 0.73, 0.64,
0.46, 0.23). Figure F7 shows the bimodal per-problem difficulty and the majority@k curves.

![F7](../figures/F7_data_stats.png)

## 6. Baselines and experimental setup

| ID | Baseline | Rule (stop when …) | Grid |
|---|---|---|---|
| B1 | Fixed-k SC | n ≥ k | k ∈ {1,2,3,4,5,6,8,10,12,16} |
| B2 | Ratio threshold | n ≥ n_min and c1/n ≥ τ | τ ∈ {0.5,…,1.0}, n_min ∈ {1,2,3} |
| B3 | Adaptive-Consistency (Beta) | `1 − I_0.5(c1+1, c2+1) ≥ C` | C ∈ {0.5,0.6,0.7,0.75,0.8,0.9,0.95,0.99} |
| B4 | ESC | all w answers of the last window agree | w ∈ {2,3,4,5} |
| B5 | Random stop | with probability p each step | p ∈ {0.1,0.3,0.5} |
| B6 | Oracle (not deployable) | first n at which the leader is correct, else n = 1 | — |

**Protocol.** For each λ ∈ {0.002, 0.005, 0.01, 0.02, 0.05}, every baseline family is tuned on
**train** by the same objective J; the Pareto plot additionally shows each family's full front.
The ASC grid was extended below 0.8 (`docs/DECISIONS.md`): with one vote `P(p1 > p2) = 0.75`, so
the original grid could never stop early, which would have handicapped ASC at large λ. RL is run
with **5 seeds** {0,…,4} (they control problem order, permutations and exploration). Every method
is evaluated on the **same 20 fixed permutations per test problem** (common random numbers).
We report mean ± std over seeds and a paired bootstrap over problems (2 000 resamples) for
`ΔJ = J_RL − J_best baseline`, where the best baseline is the family with the highest **train** J.
Test is used once, for the final numbers. Each Q-learning run takes ≈22 s on a laptop CPU; all
140 runs take ≈60 min.

## 7. Results

### 7.1 Main result: accuracy vs compute (F1, T1)

![F1](../figures/F1_pareto_test.png)

*F1 — Does the learned policy buy accuracy more cheaply than fixed or hand-designed rules?*
Each RL point is one λ (error bars: std over 5 seeds); lines are the Pareto fronts of each
baseline over its full grid. All adaptive methods lie well above fixed-k SC; RL, ASC, ESC and the
DP optimum are close to each other on this front. The oracle (0.743 at 1.85 samples) shows how
much is left for a stopping rule that could see correctness.

**T1 (MATH-500, test).** RL: mean ± std over 5 seeds; best deployable J per λ in bold
(full table with all methods: `tables/main_table.md`).

| λ | Method | Accuracy | n̄ | J |
|---|---|---|---|---|
| 0.002 | **Q-learning (votes+conf)** | 0.677 ± 0.001 | 10.55 ± 0.38 | 0.656 ± 0.001 |
| | Double Q-learning | 0.662 ± 0.002 | 5.79 ± 0.15 | 0.650 ± 0.002 |
| | Adaptive-Consistency [C=0.9] | 0.679 | 9.27 | **0.661** |
| | Fixed-k SC [k=10] | 0.664 | 10.00 | 0.644 |
| | DP optimum (reference) | 0.680 | 9.16 | 0.661 |
| 0.01 | **Q-learning (votes+conf)** | 0.667 ± 0.003 | 6.89 ± 0.33 | 0.598 ± 0.002 |
| | Double Q-learning | 0.646 ± 0.002 | 4.34 ± 0.10 | 0.602 ± 0.002 |
| | Adaptive-Consistency [C=0.8] | 0.668 | 6.39 | **0.604** |
| | Fixed-k SC [k=5] | 0.627 | 5.00 | 0.577 |
| | DP optimum (reference) | 0.662 | 5.72 | 0.605 |
| 0.02 | **Q-learning (votes+conf)** | 0.641 ± 0.006 | 4.18 ± 0.43 | 0.557 ± 0.004 |
| | Q-learning (votes only) | 0.642 ± 0.002 | 4.11 ± 0.08 | **0.559 ± 0.003** |
| | Adaptive-Consistency [C=0.8] | 0.668 | 6.39 | 0.540 |
| | Fixed-k SC [k=3] | 0.592 | 3.00 | 0.532 |
| | DP optimum (reference) | 0.637 | 3.70 | 0.563 |
| 0.05 | **Q-learning (votes+conf)** | 0.568 ± 0.002 | 1.73 ± 0.03 | **0.481 ± 0.000** |
| | Adaptive-Consistency [C=0.5] | 0.531 | 1.04 | 0.479 |
| | Fixed-k SC [k=1] | 0.515 | 1.00 | 0.465 |
| | DP optimum (reference) | 0.568 | 1.75 | 0.481 |

Reference points: SC@1 0.515, SC@4 0.615, SC@8 0.656, SC@16 0.680. Q-learning at λ = 0.002 reaches
0.677 with 10.6 samples (−34% vs SC@16); at λ = 0.01 it reaches 0.667 with 6.9 samples (−57%),
i.e. 92% of the SC@16 gain over SC@1.

**T2 — paired bootstrap, ΔJ = J_RL − J_best baseline (best chosen on train), 95% CI.**

| λ | Best baseline (train) | Q-learning ΔJ | Double Q ΔJ |
|---|---|---|---|
| 0.002 | ASC [C=0.9] | −0.0045 [−0.0067, −0.0025] | −0.0106 [−0.0175, −0.0039] |
| 0.005 | ASC [C=0.8] | −0.0052 [−0.0087, −0.0020] | −0.0055 [−0.0114, −0.0000] |
| 0.01 | ASC [C=0.8] | −0.0064 [−0.0104, −0.0027] | −0.0016 [−0.0092, +0.0059] |
| 0.02 | Fixed-k [k=3] | **+0.0260 [+0.0175, +0.0342]** | **+0.0276 [+0.0198, +0.0350]** |
| 0.05 | ASC [C=0.5] | +0.0022 [−0.0048, +0.0094] | +0.0025 [−0.0045, +0.0097] |

The honest summary: **Q-learning beats fixed-k SC everywhere, ties or beats every tuned heuristic
for λ ≥ 0.02, and loses to tuned Adaptive-Consistency by about half a point of J for λ ≤ 0.01**
(statistically significant). At λ = 0.02 RL beats not only the train-selected baseline but every
baseline on test (ASC 0.540, ESC 0.533): the discrete thresholds of the heuristics cannot express
the right stopping point, whereas the RL/DP policy can.

### 7.2 Learning curves (F2)

![F2](../figures/F2_learning_curves.png)

*F2 — Does training converge?* The ε-greedy return rises until exploration stops decaying (60% of
training) and then plateaus; the greedy val objective is flat-to-rising with a narrow seed band.
The val objective starts high because even an untrained table with ties → STOP stops at n = 1.

### 7.3 Correctness check against DP, and why Q-learning trails (E4)

| λ | J Q-learning | J Double Q | J DP | Gap Q | Gap Double Q | Policy agreement Q / Double Q |
|---|---|---|---|---|---|---|
| 0.002 | 0.656 | 0.650 | 0.661 | 0.005 | 0.011 | 0.73 / 0.74 |
| 0.005 | 0.631 | 0.631 | 0.636 | 0.005 | 0.005 | 0.76 / 0.77 |
| 0.01 | 0.598 | 0.602 | 0.605 | 0.007 | 0.002 | 0.77 / 0.81 |
| 0.02 | 0.557 | 0.559 | 0.563 | 0.006 | 0.004 | 0.76 / 0.89 |
| 0.05 | 0.481 | 0.481 | 0.481 | 0.000 | −0.001 | 0.86 / 0.94 |

(Agreement = visit-weighted share of frequently visited states where the greedy action equals the
DP action.) Q-learning gets within ≈0.005 J of the model-based optimum, which validates the
implementation, but it **always samples more than DP** (10.6 vs 9.2, 8.9 vs 7.5, 6.9 vs 5.7).
Two hypotheses were tested on **train only**:

* *Selection effect from a non-Markov abstraction* — rejected: for states reached under the learned
  policy, `P(correct | s) − p̂(s) ≈ −0.001`.
* *Maximization bias* — confirmed: on well-visited states, `Q(s,SAMPLE)` exceeds the Monte-Carlo
  value of "sample, then follow the learned policy" by **+0.007** (λ ≤ 0.01). The target
  `max_a' Q(s',a')` takes a maximum over noisy estimates; a bias of 0.007 is worth 1–3 samples
  when λ ≤ 0.005, so the agent over-samples exactly where the gap appears.

Double Q-learning removes the upward bias and flips it: it under-samples (n̄ 5.8 vs DP 9.2 at
λ = 0.002), the known downward bias of the double estimator. It matches DP more closely for
λ ≥ 0.01 (gap 0.002–0.004, agreement up to 0.94) and is no longer distinguishable from tuned ASC at
λ = 0.01, but it is worse at λ = 0.002. The average gap to DP is the same for both (≈0.0044):
the remaining error is estimation noise in a decision that hinges on value differences of
size λ.

SARSA (E8, `tables/sarsa_vs_q.md`) uses no max and lands in between: J = 0.657 / 0.634 / 0.602 /
0.558 / 0.480, n̄ = 8.8 / 7.8 / 6.0 / 4.0 / 1.6 — fewer samples than Q-learning and slightly higher J
at small λ, consistent with the diagnosis.

### 7.4 What the policy learned (F3)

![F3](../figures/F3_policy_b1.png)

*F3 — Where does the agent stop?* At fixed n and middle confidence, it stops when the leader is
clearly ahead (large c1, small c2) and samples when the vote is split. With more samples already
drawn, smaller margins suffice. Compared with DP, Q-learning paints a few extra SAMPLE cells
(e.g. n = 4, c1 = 3, c2 = 1) — the over-sampling of §7.3 made visible. Bins b = 0, 2 are in
`figures/F3_policy_b0.png` and `_b2.png`: higher confidence shifts the boundary toward STOP.

### 7.5 Ablation: does model confidence help? (F4, E3)

![F4](../figures/F4_ablation.png)

*F4 — Is the confidence bin worth its 3× larger state space?* No measurable benefit: votes-only
Q-learning reaches J = 0.657 / 0.634 / 0.600 / 0.559 / 0.479 vs 0.656 / 0.631 / 0.598 / 0.557 /
0.481 with confidence; the differences are within one seed std except at λ = 0.05, where the
confidence bin lets the policy draw a second sample on low-confidence first answers (n̄ 1.73 vs
1.04, accuracy 0.568 vs 0.531). With 32 samples per problem the vote counts already carry most of
the information, and a 3× larger table is learned more slowly.

### 7.6 Compute by difficulty (F5, E6)

![F5](../figures/F5_per_level.png)

*F5 — Does the policy spend more on harder problems?* Yes, for every adaptive method. At λ = 0.01
Q-learning uses 4.2 samples on level 1 and 9.5 on level 5 (ASC: 3.3 → 9.5). Q-learning
over-spends on easy problems compared with ASC (4.2 vs 3.3 at level 1, same accuracy 0.93).
Double Q is the only method that *caps* spending on the hardest level (5.7 samples), where extra
samples rarely help, at a cost of 2 pp accuracy there.

### 7.7 Transfer to GSM8K (F6, E5)

![F6](../figures/F6_pareto_transfer.png)

*F6 — Does a policy trained on MATH transfer to grade-school word problems without retraining?*
Largely yes: on GSM8K (pass@1 0.70) Q-learning stays within 0.003 J of the DP policy trained on
MATH and beats fixed-k at every λ (e.g. λ = 0.01: J 0.772 vs 0.747). The ranking against ASC is the
same as on MATH: ASC is better at small λ (λ = 0.01: 0.782), RL is better at λ = 0.05 (0.667 vs
0.655, ΔJ +0.011, CI [+0.003, +0.020]) and ahead of the train-selected baseline at λ = 0.02
(+0.032, CI [+0.025, +0.038]).

### 7.8 Sensitivity (F8, E7)

![F8](../figures/F8_sensitivity.png)

*F8 — Which training choices matter?* At λ = 0.01 (5 seeds each): a constant α = 0.1 is clearly
worse (J 0.579 vs 0.598), the planned floor α ≥ 0.01 is worse and noisier (0.593 ± 0.005),
3·10⁶ episodes help slightly (0.602), and the ε schedule barely matters (0.597–0.599). With
N_max = 8, J = 0.602: capping the horizon removes rarely useful long episodes, so at this λ a
smaller state space is easier to learn.

### 7.9 Bonus: cross-model transfer to Phi-4-mini (F9, T3, E10)

![F9](../figures/F9_cross_model_phi4mini.png)

*F9 — Did the policy learn general voting dynamics or Qwen-specific ones?* We generated MATH-500
x 32 samples with a second model from a **different family**, Phi-4-mini-instruct (3.8B; same
prompt and sampling; pilot gates passed: 98.8% valid, pass@1 0.662, +10 pp from voting; Qwen3-1.7B
failed the validity gate). Pass@1 on the full set is 0.648. Every Qwen2.5-trained artifact is applied
unchanged: Q-tables, DP tables, train-tuned baseline settings and the confidence edges.

| λ | Q-learning votes+conf (J) | Q-learning votes-only (J) | Double Q (J) | Best Qwen-tuned baseline (J) | ΔJ votes-only vs baseline [95% CI] |
|---|---|---|---|---|---|
| 0.002 | 0.751 ± 0.002 | 0.758 ± 0.001 | 0.754 ± 0.001 | ASC 0.762 | −0.004 [−0.005, −0.002] |
| 0.01 | 0.705 ± 0.004 | 0.717 ± 0.001 | 0.719 ± 0.001 | ASC 0.721 | −0.004 [−0.007, −0.001] |
| 0.02 | 0.684 ± 0.005 | 0.686 ± 0.001 | 0.686 ± 0.001 | Fixed-k 0.654 | **+0.033 [+0.025, +0.041]** |
| 0.05 | 0.600 ± 0.000 | 0.599 ± 0.000 | 0.600 ± 0.000 | ASC 0.599 | +0.000 |

The ranking from MATH-500/Qwen carries over: RL beats fixed-k everywhere, wins clearly at
λ = 0.02 and trails tuned ASC slightly at small λ. **The vote-count policy transfers better than
the one with model confidence**: Phi-4-mini is less confident token-by-token (mean log-prob
−0.208 vs −0.119), so with Qwen's tertile edges 87% of its states fall into the lowest confidence
bin (Qwen: 40%), and the votes+conf policy over-samples (11.9 vs 9.2 samples at λ = 0.002). Vote
counts are a model-agnostic signal; log-probability confidence would have to be re-calibrated
per model. Full table: `tables/cross_model_phi4mini.md`. (Answer clustering for this cache used
two opt-in guards against sympy stalls on long multivariate/trigonometric answers; 5 comparisons
timed out — see `docs/DECISIONS.md`.)

## 8. Discussion

**Where RL wins.** For mid-to-large costs (λ ≥ 0.02) the learned policy sits on the Pareto front
while the heuristics' discrete thresholds jump past the right stopping point (ASC at λ = 0.02 stops
at 6.4 samples; Fixed-k at 3). The policy is obtained for any λ by the same procedure, with no
rule to design — and it tracks the DP optimum.

**Where it loses, and why.** At small λ the stakes per decision are tiny (one sample costs
0.002–0.01 of accuracy), so value errors of a few thousandths change the policy. The Beta rule of
Adaptive-Consistency happens to be almost exactly the DP-optimal rule on this abstraction (its J is
within 0.001 of DP for λ ≤ 0.01), so a statistically noisy learner cannot beat it there. The gap is
explained (maximization bias, §7.3), not a bug: the DP reference, computed from the same data,
shows that the abstraction itself does not allow much more.

**What the policy learned.** "Stop when the leader is clearly ahead; the needed margin shrinks as
n grows; spend more on split votes." This is the shape of ASC's rule — RL rediscovered it from
reward alone and, unlike ASC, adjusts the margin to the cost λ.

## 9. Limitations and future work

* **Two generators, one task family.** Training used only Qwen2.5-1.5B-Instruct; transfer was
  checked on Phi-4-mini (§7.9), where the confidence feature did not transfer. All tasks are math
  with checkable answers.
* **Finite pool.** K = 32 cached samples per problem approximate unlimited sampling; sampling is
  without replacement.
* **State abstraction.** The state ignores the question text; "optimal" means optimal for
  `(n, c1, c2, b)`. The confidence bin added nothing measurable.
* **Hand-chosen cost.** λ is fixed by hand; the real cost depends on generation length (a
  token-level cost `−λ·tokens` is a natural extension).
* **Strong, tuned heuristics.** With equal tuning effort, Adaptive-Consistency is as good as the
  DP optimum at small λ; RL's advantage is limited to larger λ.
* **Labels for training.** Gold answers are needed to train the policy (not to apply it).
* **Test size.** 500 problems limit resolution: ΔJ of ~0.005 is detectable only with paired
  evaluation; the 95% CIs in T2 are ±0.003–0.008.
* **Post-hoc variant.** Double Q-learning was added after seeing the first results; its budget
  was chosen on val, but it should be read as an analysis of the gap, not as a pre-registered
  method.

**Possible improvements:** richer state with DQN (answer entropy, number of distinct answers,
length); token-level cost; cascades (sample a small vs a large model vs stop); a verifier or reward
model instead of gold labels; bias-corrected learners (e.g. weighted double Q) to remove the
residual bias in both directions.

## 10. Reproducibility

```
pip install -r requirements.txt && pip install -e . --no-deps
make test          # < 1 min
make reproduce     # experiments + figures + tables from the committed cache (~65 min CPU)
```

* The LLM cache (`data/cache/*.parquet`) is committed with sha256 hashes that are verified on every
  load (train `f92d4eed…`, val `ed17c35a…`, test `7f524b6d…`, transfer `2ebc1640…`). GPU generation
  is not bit-reproducible, which is why the cache is committed.
* All randomness comes from explicit `numpy` generators spawned from config seeds; no global RNG;
  `PYTHONHASHSEED=0`. A golden test reproduces a committed Q-table bit-for-bit, and a second full
  run reproduced every Q-learning number exactly. Outputs are written with LF line endings and
  timestamp-free PDFs, so a fresh-clone run can be compared file by file.
* **Verified:** a fresh `git clone` into a new virtual environment, `pip install -r
  requirements.txt` and `make reproduce` (64 min on a laptop CPU) produced `tables/` identical
  bit-for-bit to the committed ones, and every figure (PNG and PDF) byte-identical.
* Every result file stores the full config, seed, git commit, Python and package versions.
* Code quality: ruff, mypy (strict), 166 tests (unit, hypothesis property tests, convergence to
  DP, end-to-end smoke, golden reproducibility), GitHub Actions CI.

## 11. AI-use statement

AI assistants (Claude, Anthropic) were used for: brainstorming and scoping the project idea,
drafting the project plan, assisting with code implementation and debugging, and editing the
report text. All experimental design decisions were reviewed by the author; all code was read,
run, and verified by the author; all reported numbers are produced by the submitted code from the
saved results. The author takes full responsibility for the content.

## 12. Contribution statement

Solo project. Maxim Abakarov: problem formulation, data generation, environment, algorithms,
baselines, experiments, analysis, demo, report.

## References

1. X. Wang et al. Self-Consistency Improves Chain of Thought Reasoning in Language Models. 2022.
   arXiv:2203.11171.
2. P. Aggarwal, A. Madaan, Y. Yang, Mausam. Let's Sample Step by Step: Adaptive-Consistency for
   Efficient Reasoning and Coding with LLMs. EMNLP 2023. arXiv:2305.11860.
3. Y. Li et al. Escape Sky-high Cost: Early-stopping Self-Consistency for Multi-step Reasoning.
   ICLR 2024. arXiv:2401.10480.
4. C. Snell et al. Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model
   Parameters. 2024. arXiv:2408.03314.
5. E. Aghazadeh et al. CGES: Confidence-Guided Early Stopping for Efficient and Accurate
   Self-Consistency. NeurIPS 2025. arXiv:2511.02603.
6. Kim et al. Reliability-Aware Adaptive Self-Consistency for Efficient Sampling in LLM Reasoning
   (ReASC). Findings of ACL 2026. arXiv:2601.02970.
7. Huang, Ma, Zhou. Optimal Bayesian Stopping for Efficient Inference of Consistent LLM Answers.
   2026. arXiv:2602.05395.
8. Na et al. Confidence-Aware Self-Consistency with Adaptive Early Stopping (CASE). Findings of
   EMNLP 2026.
9. D. Hendrycks et al. Measuring Mathematical Problem Solving With the MATH Dataset. 2021.
   arXiv:2103.03874.
10. H. Lightman et al. Let's Verify Step by Step. 2023. arXiv:2305.20050 (MATH-500 split).
11. K. Cobbe et al. Training Verifiers to Solve Math Word Problems. 2021. arXiv:2110.14168.
12. H. van Hasselt. Double Q-learning. NeurIPS 2010.
13. R. Sutton, A. Barto. Reinforcement Learning: An Introduction, 2nd ed. MIT Press, 2018.
14. Hugging Face. Math-Verify. https://github.com/huggingface/Math-Verify
