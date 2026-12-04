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
