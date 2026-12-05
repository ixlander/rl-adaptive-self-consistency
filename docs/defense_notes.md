# Defense notes

Short answers to the questions most likely to come up. Numbers come from `tables/` and
`results/`; the report has the full picture.

## Key numbers (memorize these)
- Data: Qwen2.5-1.5B-Instruct, 2000 problems x 32 samples; MATH-500 pass@1 0.515, SC@16 0.680
  (+16.5 pp from voting); oracle 0.743 at 1.85 samples.
- λ = 0.002: Q-learning 0.677 accuracy with 10.6 samples (SC@16: 0.680 with 16) -> 34% fewer.
- λ = 0.01: Q-learning 0.667 with 6.9 samples -> 92% of the SC@16 gain, 57% fewer samples.
- vs tuned Adaptive-Consistency: −0.005 J for λ ≤ 0.01 (significant); +0.026 J at λ = 0.02
  against the train-selected baseline (CI [0.018, 0.034]); tie at λ = 0.05.
- Gap to DP optimum: ≈0.005 J; Q(SAMPLE) overestimated by +0.007 (maximization bias).
- Double Q: under-samples instead; matches DP better at λ ≥ 0.01, worse at λ = 0.002.
- Confidence bin: no measurable gain (votes-only ≈ votes+conf).
- 5 seeds, std of J ≤ 0.004; 140 runs ≈ 60 min on a laptop CPU; 163 tests, 96% coverage.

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

## 11. Why does RL lose to Adaptive-Consistency at small λ?
- It is a real, significant effect (≈0.005 J, T2). ASC's Beta rule is almost exactly the DP-optimal
  rule on this state abstraction (its J is within 0.001 of DP for λ ≤ 0.01), so there is nothing
  left to win there — only to lose through estimation error.
- The error has a known cause: **maximization bias**. The target `max_a' Q(s',a')` takes the max
  over noisy estimates, so Q(SAMPLE) is overestimated (+0.007 measured against Monte-Carlo
  returns on train). When one sample costs only 0.002–0.01, that bias is worth 1–3 extra samples,
  and the agent over-samples (10.6 vs DP 9.2 samples at λ = 0.002).
- We checked the alternative (non-Markov state abstraction → selection effect): ruled out,
  difference ≈ −0.001.
- Double Q-learning removes the upward bias but introduces the known downward one: it
  under-samples. Average gap to DP is the same; it helps at λ = 0.01–0.02, hurts at λ = 0.002.
- Where heuristics' discrete thresholds cannot express the right stopping point (λ = 0.02),
  RL wins clearly (+0.026 J). RL's value: one procedure gives a near-optimal rule for any λ,
  with no hand-designed rule or threshold.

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
