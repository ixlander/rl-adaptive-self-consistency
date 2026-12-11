# Learning When to Stop Sampling: Adaptive Self-Consistency with Q-Learning

[![CI](https://github.com/ixlander/rl-adaptive-self-consistency/actions/workflows/ci.yml/badge.svg)](https://github.com/ixlander/rl-adaptive-self-consistency/actions/workflows/ci.yml)

**RL26 course project, Maxim Abakarov (KBTU), solo.**

Self-consistency improves LLM reasoning by sampling several chain-of-thought solutions and
returning the majority answer, but it spends the same number of samples on every question.
This project formulates *"draw another sample or stop and answer?"* as a Markov decision
process (optimal stopping), with state = vote counts and model confidence and reward = correctness
minus a per-sample cost λ, and learns the stopping policy with **tabular Q-learning** on real
cached generations of **Qwen2.5-1.5B-Instruct** for **MATH-500** (plus GSM8K for transfer).
It is compared with fixed-k self-consistency, Adaptive-Consistency (Aggarwal et al., 2023), ESC
(Li et al., 2024), a ratio threshold, a DP-optimal reference and an oracle.

<!-- RESULTS:BEGIN -->
![Accuracy vs compute on MATH-500](figures/F1_pareto_test.png)

**Main results (MATH-500, 5 seeds; full table: [`tables/main_table.md`](tables/main_table.md),
report: [`report/report.pdf`](report/report.pdf)).**

| λ (cost per sample) | Q-learning: accuracy / n̄ / J | Best tuned heuristic (J) | DP optimum (J) | SC@16 accuracy |
|---|---|---|---|---|
| 0.002 | 0.677 / 10.6 / 0.656 | Adaptive-Consistency 0.661 | 0.661 | 0.680 |
| 0.01 | 0.667 / 6.9 / 0.598 | Adaptive-Consistency 0.604 | 0.605 | 0.680 |
| 0.02 | 0.641 / 4.2 / **0.557** | Adaptive-Consistency 0.540 | 0.563 | 0.680 |
| 0.05 | 0.568 / 1.7 / **0.481** | Adaptive-Consistency 0.479 | 0.481 | 0.680 |

- Q-learning matches SC@16 accuracy (0.677 vs 0.680) with **34% fewer samples**, and keeps 92% of
  the SC@16 gain with 57% fewer samples at λ = 0.01.
- It stays within ≈0.005 J of a dynamic-programming optimum on the same state abstraction and
  beats fixed-k self-consistency at every cost.
- It beats all tuned heuristics at λ = 0.02 (+0.026 J, 95% CI [0.018, 0.034]) but trails tuned
  Adaptive-Consistency by ≈0.005 J for λ ≤ 0.01, traced to maximization bias; Double Q-learning
  flips the bias (see the report, §7.3).
- The policy transfers from MATH to GSM8K without retraining (same ranking against baselines).
- **Bonus, another LLM:** applied unchanged to Phi-4-mini-instruct (a different model family),
  the vote-count policy keeps its ranking (+0.033 J vs the best baseline at λ = 0.02); the
  log-prob confidence feature does not transfer between models (report §7.9, F9, T3).

**Submission package:** see [`SUBMISSION.md`](SUBMISSION.md) for where each required item is.
**Demo:** `make demo` runs the interactive demo offline; a recorded video was sent with the submission.
<!-- RESULTS:END -->

## Quickstart (CPU only, no GPU needed)

```bash
git clone https://github.com/ixlander/rl-adaptive-self-consistency.git
cd rl-adaptive-self-consistency
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e . --no-deps
make test                            # fast test suite (< 1 min)
make figures                         # tables + figures from the committed results (~1 min)
make reproduce                       # re-run ALL experiments from scratch + figures (~65 min CPU)
make demo                            # Streamlit demo (offline), or: make demo-cli
```

Python 3.12 (3.11+ works). All RL results are reproduced **bit-for-bit** from the committed
LLM cache: every random number comes from an explicit `numpy.random.Generator` seeded from
`configs/default.yaml`, and `PYTHONHASHSEED=0` is set by the Makefile. On Windows use Git Bash
for `make`, or run the commands in the Makefile directly.

**Verified:** a fresh clone + new venv + `make reproduce` (64 min on a laptop CPU) reproduced
`tables/` bit-for-bit and every figure byte-for-byte.

Development: `pip install -r requirements-dev.txt`, then `make check` (ruff, mypy strict,
all tests including slow ones) and `pre-commit install`.

## Regenerating the LLM cache (optional, GPU)

The cache in `data/cache/` (2000 problems x 32 samples, 4 MB) is committed because **LLM
generation on GPU is not bit-for-bit deterministic**; everything downstream of it is.

1. `python -m sc_rl.data.build_splits`: splits from pinned Hugging Face dataset revisions
   (already committed in `data/splits/` and `data/problems/`).
2. Generation (vLLM, Linux GPU). Easiest: import `notebooks/generate_cache_kaggle.ipynb` into
   Kaggle (GPU T4 x2, Internet on) and *Save & Run All*; it took 3 h on 2x T4. Locally:
   `pip install -r requirements-gen.txt vllm` and
   `python -m sc_rl.data.generate_cache --split train,val,test,transfer`.
3. `python -m sc_rl.data.build_cache --split <split>` for each split: answer extraction,
   clustering of equivalent answers (math-verify), parquet + `*_meta.json` with sha256.

## Repository layout

| Path | Contents |
|---|---|
| `configs/default.yaml` | every hyperparameter (λ grid, seeds, Q-learning schedules, baseline grids) |
| `src/sc_rl/data/` | splits, answer extraction, generation, cache building, sample pools |
| `src/sc_rl/env/` | `SelfConsistencyEnv` (Gymnasium) and the equivalent vectorized trajectories |
| `src/sc_rl/agents/` | Q-learning, SARSA, DP reference |
| `src/sc_rl/baselines/` | fixed-k, ratio threshold, Adaptive-Consistency, ESC, random, oracle |
| `src/sc_rl/eval/`, `experiments/`, `viz/` | evaluator, tuning, statistics, runners, figures |
| `scripts/` | `run_experiments.py`, `make_figures.py`, `run_pilot.py` |
| `results/`, `figures/`, `tables/` | saved results (JSON + Q-tables), figures (PNG/PDF), tables (CSV/MD) |
| `demo/` | Streamlit app and text CLI |
| `report/` | `report.pdf`; LaTeX source in `report/latex/` (`main.tex`, `references.bib`; build: `make report`) |
| `docs/DECISIONS.md` | every deviation from the original plan, with reasons |
| `tests/` | unit, property-based (hypothesis), convergence, smoke and reproducibility tests |

## Hardware / software

- Generation: Kaggle, 2x Tesla T4, vLLM 0.34.0, torch 2.14 (recorded in `data/cache/*_meta.json`).
- RL part: CPU only; versions pinned in `requirements.txt`, recorded in `results/env_info.txt`.

## AI-use statement

AI assistants (Claude, Anthropic) were used for: scoping the project idea, assisting with code
implementation, debugging, and editing the report text. All experimental design decisions were reviewed by the author; all code was read,
run, and verified by the author; all reported numbers are produced by the submitted code from
the saved results. The author takes full responsibility for the content.

## Contribution

Solo project. Maxim Abakarov: problem formulation, data generation, environment, algorithms,
baselines, experiments, analysis, demo, report.

## References

- Wang et al., 2022. Self-Consistency Improves Chain of Thought Reasoning in Language Models. arXiv:2203.11171
- Aggarwal et al., 2023. Let's Sample Step by Step: Adaptive-Consistency for Efficient Reasoning and Coding with LLMs. EMNLP 2023
- Li et al., 2024. Escape Sky-high Cost: Early-stopping Self-Consistency for Multi-step Reasoning. ICLR 2024
- Hendrycks et al., 2021. Measuring Mathematical Problem Solving With the MATH Dataset. arXiv:2103.03874
- Lightman et al., 2023. Let's Verify Step by Step (MATH-500 split). arXiv:2305.20050
- Cobbe et al., 2021. Training Verifiers to Solve Math Word Problems (GSM8K). arXiv:2110.14168
- Sutton & Barto, 2018. Reinforcement Learning: An Introduction, 2nd ed.
