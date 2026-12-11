# RL26 Endterm: submission package

**Project:** Learning When to Stop Sampling: Adaptive Self-Consistency for LLM Reasoning with Q-Learning
**Team:** solo, Maxim Abakarov (KBTU)
**Repository:** https://github.com/ixlander/rl-adaptive-self-consistency (branch `main`)
**Deadline:** Friday, December 11, 2026, 23:59

## Required items and where they are

| Requirement | Where |
|---|---|
| Source code | `src/sc_rl/` (package), `scripts/` (entry points), `demo/` |
| Clear running instructions | [`README.md`](README.md) → *Quickstart*; `Makefile` targets |
| Report: the problem and why RL is suitable | [`report/report.pdf`](report/report.pdf) §1–2 |
| Report: states, actions, rewards, transitions, termination | report §3 (MDP table) |
| Report: the selected RL algorithm | report §4 (tabular Q-learning; SARSA, Double Q-learning, DP reference) |
| Report: experimental setup and results | report §5–7 |
| Report: at least one meaningful baseline | report §6: fixed-k self-consistency, ratio threshold, Adaptive-Consistency, ESC, random stop, oracle, DP optimum; all tuned on train with the same objective |
| Report: limitations and possible improvements | report §9 |
| Figures | `figures/` (F1–F9, PNG + PDF) |
| Tables | `tables/` (main table T1, paired bootstrap T2, DP gap, SARSA vs Q, sensitivity, transfer, cross-model T3) |
| Saved results | `results/` (one JSON per run with config, seed, git commit and metrics; Q-tables as `.npz`) |
| README | [`README.md`](README.md) |
| AI-use statement | README → *AI-use statement*; report, *AI-use statement* |
| Each member's contribution | README → *Contribution*; report, *Contribution statement* (solo project) |
| Short recorded demonstration (backup) | Video link sent with the submission email; the same demo runs offline with `make demo` (see *Demo* below) |
| ≥ 3 seeds, preferably 5; average and variability | 5 seeds {0,1,2,3,4} for every RL configuration; tables report mean ± std over seeds and paired-bootstrap 95% CIs |
| Results reproducible from the submitted code | `make reproduce` (see below); verified on a fresh clone |

## How to check it (CPU only, no GPU, no internet needed after install)

```bash
git clone https://github.com/ixlander/rl-adaptive-self-consistency.git
cd rl-adaptive-self-consistency
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e . --no-deps
make test        # 163 fast tests, < 1 min (make test-all: 166)
make figures     # rebuild tables/ and figures/ from results/ (~1 min)
make reproduce   # recompute every experiment from the committed LLM cache (~65 min)
make demo        # interactive demo (Streamlit), offline; text version: make demo-cli
```

- The LLM generations (Qwen2.5-1.5B-Instruct, 2000 problems × 32 samples; Phi-4-mini on
  MATH-500 for the bonus) are committed in `data/cache/` with sha256 checks, because GPU
  generation is not bit-for-bit deterministic. Everything after the cache is deterministic.
- A fresh clone + new virtual environment + full re-run reproduced `tables/` bit-for-bit and all
  figures byte-for-byte (64 min on a laptop CPU). CI (GitHub Actions) runs lint, type checks and
  all tests on every push.
- All deviations from the original plan are logged with reasons in
  [`docs/DECISIONS.md`](docs/DECISIONS.md).

## Demo (for the live defense and the recorded backup)

`make demo` opens the app. Outline (~3 min):

1. **What it is (20 s).** The LLM answers the same question several times; after every answer
   the RL agent decides *sample again* or *stop and answer*; each extra sample costs λ.
2. **A medium problem (60 s).** Sidebar: *by level* → 3 or 4. Press **Step**: new samples appear
   with their extracted answers, the vote histogram grows, the state `(n, c1, c2, b)` and
   `Q(s, STOP)` vs `Q(s, SAMPLE)` are shown, until the agent says **STOP**.
3. **Comparison (30 s).** The table shows the agent, Fixed-k = 10 and Adaptive-Consistency on the
   same sample order: where each stopped, whether it was correct, calls saved vs SC@16.
4. **An easy problem (20 s).** *by id* → `test/algebra/109.json`: unanimous answers, early stop.
5. **Result (20 s).** `figures/F1_pareto_test.png`: same accuracy as 16 samples with 34% fewer.

## Main results (MATH-500, 5 seeds)

- Q-learning matches SC@16 accuracy (0.677 vs 0.680) with **34% fewer samples**; at λ = 0.01 it
  keeps 92% of the SC@16 gain with 57% fewer samples.
- Within ≈0.005 J of the DP optimum; better than fixed-k self-consistency at every cost; best of
  all methods at λ = 0.02 (+0.026 J, 95% CI [0.018, 0.034]); slightly behind tuned
  Adaptive-Consistency at small costs, explained by maximization bias (report §7.3).
- Transfers to GSM8K and to another LLM (Phi-4-mini) without retraining.
