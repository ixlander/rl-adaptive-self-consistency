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
