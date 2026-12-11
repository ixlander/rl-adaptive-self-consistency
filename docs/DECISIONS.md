# Decision log

Deviations from the plan in `CLAUDE.md` and other non-obvious choices.
Format: date — decision — reason.

- **2026-12-04** — Repository root is the existing `rl-adaptive-self-consistency` repo (not a
  nested `rl-adaptive-sc/` folder). — The author created the GitHub repo up front.
- **2026-12-04** — `math-verify` is listed in `requirements.txt` (not only in
  `requirements-gen.txt`). — `extract.py` and its unit tests need it; it is a small pure-Python
  CPU package.
- **2026-12-04** — Pilot generation on the laptop uses the Hugging Face `transformers` backend
  instead of vLLM. — vLLM needs Linux; the laptop has no WSL2 Linux distro installed (only
  `docker-desktop`). `generate_cache.py` supports both backends (`--backend hf|vllm`); the full
  generation on Kaggle uses vLLM. The pilot only gates the model choice, so the backend does not
  affect the final cache.
- **2026-12-04** — Confidence-bin tertiles are fitted on the distribution of the *leader's mean
  confidence over visited states* (always-sample rollouts on the train pool), not on raw
  per-sample log-probs. — `b` is computed from the leader's mean, whose distribution is narrower
  than that of single samples; per-sample tertiles would put most states in the middle bin.
- **2026-12-04** — `StoppingPolicy.act` takes an `Observation` (MDP `State` + `last_answer`)
  instead of a bare `State`. — ESC's window rule needs the raw answer sequence, which is not part
  of the MDP state. RL agents and all other baselines only read `obs.state`.
- **2026-12-04** — Training walks precomputed trajectories instead of stepping the Gymnasium env.
  — The state sequence does not depend on actions (the agent only chooses when to stop), so this
  is exactly equivalent; tests check the vectorized path against the step-by-step env.
- **2026-12-04** — Each problem file additionally stores records under `data/problems/*.jsonl`
  (text, gold, level, subject) next to the id lists in `data/splits/*.json`. — Generation then
  needs no dataset download, and the demo can show problem statements offline.
- **2026-12-04** — The Kaggle notebook installs the current vLLM (no pin); the exact version is
  recorded in `data/cache/*_meta.json`. — T4 support differs between vLLM releases; a smoke test
  runs before the full generation. Generation is not bit-reproducible anyway; the cache is.
- **2026-12-04** — `generation.max_tokens` raised from 1024 to 2048 (`max_model_len` 2048 -> 2560)
  after the pilot. — Pilot (50 MATH-train problems x 8, `results/pilot/pilot_report.json`):
  valid-extraction rate 93.5% < 95% gate; 24 of 26 invalid samples were truncations at 1024
  tokens, concentrated on 11 hard problems (2 ended without `\boxed{}`). pass@1 = 0.520 and
  majority@8 - pass@1 = +12.0 pp passed. Decision by the author: raise the limit rather than
  loosen the parser. Expected generation cost +15-25% (only long answers get longer).
  Verified on the 11 affected problems (`results/pilot/pilot_2048_check.json`): truncation 0%,
  estimated pilot valid rate 99.5%, mean length 530 tokens (was 518) -> gate passed.
- **2026-12-05** — GSM8K (transfer split) answer extraction: last `\boxed{}`, else the **last
  number in the text** (lm-eval-harness "flexible-extract"). MATH splits stay strict (`\boxed{}`
  only). — On GSM8K the model ignores the `\boxed{}` instruction in ~18% of samples and ends with
  "The answer is 18."; strict extraction gave 81.4% valid / pass@1 0.590, the fallback gives
  100% valid / pass@1 0.701 (close to the reported Qwen2.5-1.5B-Instruct GSM8K accuracy). The
  transfer experiment should measure how the stopping policy carries over, not formatting
  failures. Decision by the author.
- **2026-12-05** — The full cache comes from the second Kaggle run (commit `b3b6e12`, vLLM 0.34.0,
  2x T4, `max_tokens=2048`, 2 h 59 min, both shards exit 0). The first run (same settings,
  earlier commit without progress logging) also completed and is not used.
- **2026-12-05** — Q-learning defaults changed on the **val** split (test untouched):
  `episodes` 3e5 -> 1e6 and `alpha_min` 0.01 -> 0 (pure `alpha = N(s,a)^-0.7`). — Criterion: gap
  `J(DP) - J(Q)` on val, mean over 5 λ x seeds {0,1}: 0.0106 (plan default), 0.0107 (1e6),
  0.0086 (3e6), 0.0100 (1e6, N^-0.6), 0.0041 (1e6, floor 0.002), 0.0059 (3e5, no floor),
  **0.0037 (1e6, no floor)**, 0.0030 (1e6, floor 0.0005). The 0.01 floor keeps the step size
  constant in frequently visited states, so Q-values keep a noise of order sqrt(α/2)·σ ≈ 0.035,
  larger than the λ-scale differences Q(STOP) − Q(SAMPLE) the policy is decided by; it also
  violates Robbins–Monro (Σα² < ∞), which the pure schedule satisfies. The plan's 0.01 floor is
  kept as a sensitivity variant (E7). Sensitivity episode grid updated to {1e5, 3e5, 3e6}.
- **2026-12-05** — Adaptive-Consistency grid extended from C ∈ {0.8, 0.9, 0.95, 0.99} to
  {0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.95, 0.99}. — With one vote P(p1 > p2) = 0.75 < 0.8, so the
  original grid could never stop before n = 4–6; at large λ the train-tuned ASC was stuck at
  n̄ ≈ 6.4 (e.g. train-tuned C = 0.8 for λ ∈ {0.005 … 0.05}), far worse than even fixed-k = 1.
  Equal tuning effort (CLAUDE.md §15.1) requires the baseline to be able to express early stops.
  Noticed while inspecting the first baseline run; the first run's RL results were discarded and
  everything was re-run with the final config.
- **2026-12-05** — **Double Q-learning added** as an extra method (not part of the original plan).
  — After the first full run, Q-learning trailed the DP optimum by ~0.005 J at small λ and always
  sampled more than DP. Diagnosis on **train** (no test data): visit-weighted
  `Q(s,SAMPLE) − MC value of (SAMPLE, then follow π)` ≈ +0.007 for λ ≤ 0.01 (maximization bias,
  Sutton & Barto §6.7); a selection effect from a non-Markov state abstraction was checked and
  ruled out (P(correct | s, reached under π) − p̂(s) ≈ −0.001). Double Q-learning was the
  textbook fix; its episode budget was chosen on **val** (gap to DP, seeds {0,1}): Q-learning 1e6
  0.0037; Double Q 1e6 0.0020; **Double Q 2e6 0.0010**. Double Q under-samples instead
  (n̄ − n̄_DP ≈ −3 at λ = 0.002), the known underestimation bias of the double estimator. The
  pre-registered Q-learning remains the main method; Double Q is reported as a separate row,
  clearly marked as added after the diagnosis. Decision by the author.
- **2026-12-05** — All experiments re-run from scratch once with the final config (single commit
  in the provenance of every result file).
- **2026-12-11 (bonus E10, branch `bonus-cross-model`)** — Second model: **Phi-4-mini-instruct**
  (Microsoft, 3.8B; a different model family). Both candidates were piloted on 50 MATH-500
  problems x 8 samples: Phi-4-mini valid 98.8%, pass@1 0.662, maj@8 0.760 (all gates passed);
  Qwen3-1.7B non-thinking valid 91.0% (9% truncated at 2048 tokens) -> failed the 95% gate.
  Qwen4 was only available as a 35B MoE, too large for a T4. Same prompt and sampling as the main
  cache, vLLM 0.34.0 on 2x T4, 3 h.
- **2026-12-11 (bonus E10)** — Answer clustering for the Phi-4-mini cache uses two **opt-in**
  guards (off by default, so the main caches are unaffected): `--symbolic-max-vars 2` (answers
  longer than 40 characters with more than 2 variables are compared as normalized strings only)
  and `--symbolic-timeout 10` (each symbolic comparison runs in a worker process that is killed
  after 10 s; such a pair counts as not equivalent; the count is stored in the cache meta). —
  Phi-4-mini often answers with long multivariate expressions (e.g. precalculus/1082) on which
  sympy did not terminate; the guarded comparisons affect only wrong answers' vote grouping
  in practice.
- **2026-12-11** — Git history rewritten to remove two personal files (a demo narration script and
  defense notes) that should not be part of the submission. Only commits from `14d281a` onwards
  changed; the generation commits recorded in the cache meta (`b3b6e12`, `df02a6d`) are
  unchanged. Commit hashes stored in result provenance map as follows:
  `74eefb1` -> `15373be` (all main experiment results), `940880c` -> `0184ae0` (bonus E10
  results), `3132ee5` -> `40ff398` (Kaggle generation of the Phi-4-mini cache). The content of
  every other file in those commits is identical.
