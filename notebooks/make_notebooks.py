"""Write the Kaggle / Colab generation notebooks (source of truth for their cells).

    python notebooks/make_notebooks.py
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = "https://github.com/ixlander/rl-adaptive-self-consistency.git"
HERE = Path(__file__).resolve().parent


def md(text: str) -> dict[str, object]:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text: str) -> dict[str, object]:
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": text.strip("\n").splitlines(True),
    }


def kaggle_cells() -> list[dict[str, object]]:
    return [
        md(
            """
# Generate the LLM sample cache on Kaggle (2x T4)

Generates `K = 32` samples per problem for the `train, val, test, transfer` splits with vLLM,
one process per GPU (shards 0/1). Output parts are written to `/kaggle/working/partial` and the
run is **resumable**: parts that exist are skipped.

**Settings:** Accelerator = *GPU T4 x2*, Internet = *on*.
Recommended: *Save Version -> Save & Run All (Commit)* so it runs in the background (12 h limit).

**Resuming after a time-out:** add the previous version's output as an input dataset and set
`RESUME_FROM` below to its `partial` folder; finished parts are copied and skipped.

When done, download `partial.zip` (Output tab) and on the laptop run:

```bash
unzip partial.zip -d data/cache/_partial
for s in train val test transfer; do python -m sc_rl.data.build_cache --split $s; done
```
"""
        ),
        code("!nvidia-smi"),
        code(
            f"""
import os, shutil, subprocess, sys
REPO = "{REPO}"
WORK = "/kaggle/working"
OUT = f"{{WORK}}/partial"
RESUME_FROM = None  # e.g. "/kaggle/input/<previous-version-output>/partial"
SPLITS = "train,val,test,transfer"

if not os.path.exists(f"{{WORK}}/repo"):
    subprocess.run(["git", "clone", "--depth", "1", REPO, f"{{WORK}}/repo"], check=True)
os.chdir(f"{{WORK}}/repo")
if RESUME_FROM and os.path.isdir(RESUME_FROM):
    shutil.copytree(RESUME_FROM, OUT, dirs_exist_ok=True)
print(subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout)
"""
        ),
        code(
            """
# vLLM brings its own torch build (~5 min). T4 needs float16 (set in configs/default.yaml).
!pip install -q vllm pyyaml
!pip install -q -e . --no-deps
!python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__)"
"""
        ),
        md("### Smoke test (2 problems x 4 samples) — must finish without errors"),
        code(
            """
!python -m sc_rl.data.generate_cache --split val --limit 2 --n 4 --batch-problems 2 \\
    --out-dir /kaggle/working/smoke
import gzip, json, glob
rec = [json.loads(l) for f in glob.glob("/kaggle/working/smoke/val/*.gz") for l in gzip.open(f, "rt")]
print(len(rec), rec[0]["num_tokens"], rec[0]["cumulative_logprob"], rec[0]["finish_reason"])
print(rec[0]["text"][-300:])
"""
        ),
        md("### Full generation: one process per GPU"),
        code(
            """
procs = []
for shard in (0, 1):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(shard))
    log = open(f"{WORK}/gen_shard{shard}.log", "w")
    procs.append(subprocess.Popen(
        [sys.executable, "-m", "sc_rl.data.generate_cache", "--split", SPLITS,
         "--shard", str(shard), "--num-shards", "2", "--out-dir", OUT],
        env=env, stdout=log, stderr=subprocess.STDOUT))
codes = [p.wait() for p in procs]
print("exit codes:", codes)
!tail -n 3 /kaggle/working/gen_shard0.log /kaggle/working/gen_shard1.log
"""
        ),
        code(
            """
import collections
counts = collections.Counter(p.split("/")[-2] for p in glob.glob(f"{OUT}/*/part-*.jsonl.gz"))
print(counts)  # expected parts per split: train 32, val 8, test 20, transfer 20
shutil.make_archive(f"{WORK}/partial", "zip", OUT)
print(os.path.getsize(f"{WORK}/partial.zip") / 1e6, "MB")
"""
        ),
    ]


def colab_cells() -> list[dict[str, object]]:
    cells = kaggle_cells()
    cells[0] = md(
        """
# Generate the LLM sample cache on Colab (single GPU)

Same as the Kaggle notebook but with one process. Mount Google Drive so that the resumable
`partial` folder survives disconnects.
"""
    )
    cells[2] = code(
        f"""
import os, shutil, subprocess, sys
from google.colab import drive
drive.mount("/content/drive")
REPO = "{REPO}"
WORK = "/content"
OUT = "/content/drive/MyDrive/rl_sc_partial"
SPLITS = "train,val,test,transfer"
if not os.path.exists(f"{{WORK}}/repo"):
    subprocess.run(["git", "clone", "--depth", "1", REPO, f"{{WORK}}/repo"], check=True)
os.chdir(f"{{WORK}}/repo")
"""
    )
    cells[5] = md("### Full generation")
    cells[6] = code(
        """
!python -m sc_rl.data.generate_cache --split $SPLITS --out-dir $OUT
"""
    )
    return cells


def write(path: Path, cells: list[dict[str, object]]) -> None:
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    write(HERE / "generate_cache_kaggle.ipynb", kaggle_cells())
    write(HERE / "generate_cache_colab.ipynb", colab_cells())
