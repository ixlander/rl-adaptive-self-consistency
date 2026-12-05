# Defense notes

Short answers to the questions most likely to come up. Numbers come from `tables/` and
`results/`; the report has the full picture.

## 1. Why RL and not a classifier or a contextual bandit?
- The decision is **sequential**: after every sample we decide again, and each SAMPLE changes
  the state (the votes). A classifier would make one decision from a fixed input; a contextual
  bandit has no state transitions.
- The reward is **delayed**: correctness is only known when we STOP; the per-sample cost
  accumulates along the way.
- There is **no label for "the right number of samples"** per question — the policy is learned
  from interaction with the (cached) environment.
- The trade-off between accuracy and cost is written into the reward through λ, so the agent
  optimizes exactly the objective we report: `J = Accuracy − λ·n̄`.

## 2. Isn't this just optimal stopping, solvable by DP?
Yes — and we use DP as a **reference**. DP needs the transition model `P(s' | s)`, which we only
have because we estimated it by counting on the train pool. In practice the model is unknown and
changes with the LLM, the prompt and the domain. Q-learning is **model-free**: it learns from
sampled episodes only, and on our state abstraction it gets close to the DP optimum
(E4: see `tables/dp_gap.md`). That agreement is our main correctness check.

## 3. Q-learning vs SARSA?
- Q-learning is **off-policy**: the target uses `max_a' Q(s', a')`, i.e. the greedy policy, while
  the behaviour policy is ε-greedy.
- SARSA is **on-policy**: the target uses `Q(s', a')` with `a'` drawn from the same ε-greedy
  policy, so it learns the value of the exploring policy. With ε decaying to 0.05 both converge to
  similar greedy policies here (E8, `tables/sarsa_vs_q.md`).

## 4. Why γ = 1?
The horizon is finite (at most N_max = 16 steps) and the cost of sampling is already in the
reward (−λ per SAMPLE). Discounting would add a second, arbitrary preference for stopping early.

## 5. How does λ shape the policy?
λ is the price of one more LLM call in units of accuracy. Each λ gives one point on the
accuracy-vs-compute Pareto plot (F1): small λ → sample more, higher accuracy; large λ → stop at
n = 1. With λ = 0.05 the agent essentially answers with one or two samples.

## 6. Convergence of tabular Q-learning
Converges with probability 1 to Q* if every (s, a) is visited infinitely often and the step
sizes satisfy Robbins–Monro: `Σ α_t = ∞`, `Σ α_t² < ∞`. Our `α = N(s,a)^−0.7` satisfies both
(0.5 < 0.7 ≤ 1). The plan's original floor `α ≥ 0.01` violates `Σ α² < ∞` and, on val, left a
3x larger gap to DP — chosen on val, documented in `docs/DECISIONS.md`, and shown in E7.

## 7. Exploration
ε-greedy with ε decaying linearly from 1.0 to 0.05 over the first 60% of episodes. Early on the
agent must try SAMPLE in many states to learn their value; later it mostly exploits. States with
large n are rare (you only reach them by sampling a lot), so they get fewer updates — the visit
counts N(s, a) are saved with every Q-table for analysis.

## 8. Is there data leakage?
- Train/val come from MATH **train**; test is **MATH-500** (from MATH test). We checked: 0
  overlapping problems (normalized text).
- Confidence tertiles, baseline hyperparameters and Q-learning hyperparameters are chosen on
  train/val only. Test is used once, for the final numbers.
- The gold answer is used only to compute the reward; the policy sees only `(n, c1, c2, b)`.

## 9. Why are the results reproducible if LLM generation is non-deterministic?
Generation was done once (Kaggle, 2x T4, vLLM) and the resulting cache is committed with sha256
hashes that are checked on every load. Everything after that is deterministic: explicit
`numpy.random.Generator`s spawned from fixed seeds, no global RNG, `PYTHONHASHSEED=0`. A golden
test checks that training reproduces a committed Q-table bit-for-bit.

## 10. What does the learned policy do? (F3)
Read the heat map at fixed n: STOP when the leader is clearly ahead (c1 high, c2 low), SAMPLE
when the vote is split. As n grows, the margin needed to stop shrinks (more samples already
paid for, less to gain). Higher confidence bin b → stops earlier with the same votes.

## 11. What if RL ≈ the tuned heuristic?
That is an honest outcome. Adaptive-Consistency and the ratio rule use the same vote counts, so
on this small state space they can be near-optimal. RL's value is that it reaches the
DP-optimal rule for any λ **without hand-designing** the rule or its threshold, and it can use
extra signals (the confidence bin) that the heuristics ignore. The paired bootstrap (T2) says
whether the difference is statistically meaningful.

## 12. Limitations
One generator model and one task family (math with checkable answers); a finite pool of 32
samples approximates infinite sampling (without replacement); the state abstraction drops the
question text, so "optimal" means optimal for this abstraction; λ is chosen by hand and the real
cost depends on generation length; gold answers are needed for training (not for use); test is
500 problems, so differences of ~1 pp are hard to resolve.

## 13. Basic definitions
- **Self-consistency**: sample several chain-of-thought solutions at temperature > 0, take the
  majority answer.
- **Majority vote**: answers are first clustered by mathematical equivalence (math-verify), then
  the largest cluster wins; ties → higher summed confidence → earlier answer.
- **Logprob confidence**: mean per-token log-probability of a sample; the state uses the
  leader's average, binned into tertiles fitted on train.
