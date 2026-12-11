"""Write the Kaggle / Colab generation notebooks (source of truth for their cells).

    python notebooks/make_notebooks.py
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = "https://github.com/ixlander/rl-adaptive-self-consistency.git"
HERE = Path(__file__).resolve().parent
#: Parts per split with batch_problems = 25: train 800, val 200, test 500, transfer 500.
EXPECTED_PARTS = {"train": 32, "val": 8, "test": 20, "transfer": 20}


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


INSTALL = code(
    """
# vLLM brings its own torch build (~5 min). T4 needs float16 (set in configs/default.yaml).
!pip install -q vllm pyyaml tqdm
!pip install -q -e . --no-deps
!python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__)"
"""
)


def gpu_check(min_gpus: int) -> dict[str, object]:
    return code(
        f"""
# Hard check: we must be on CUDA GPUs, not CPU/TPU. Stops the notebook otherwise.
import torch
assert torch.cuda.is_available(), "No CUDA GPU! Settings -> Accelerator -> GPU (not TPU/None)"
n_gpu = torch.cuda.device_count()
for i in range(n_gpu):
    p = torch.cuda.get_device_properties(i)
    print(f"GPU {{i}}: {{p.name}}, {{p.total_memory / 1e9:.1f}} GB, compute {{p.major}}.{{p.minor}}")
assert n_gpu >= {min_gpus}, f"expected >= {min_gpus} GPUs, found {{n_gpu}}"
"""
    )


SMOKE = code(
    """
# Smoke test (2 problems x 4 samples): must finish without errors, log must say "using GPU".
!python -m sc_rl.data.generate_cache --split val --limit 2 --n 4 --batch-problems 2 \\
    --out-dir /tmp/smoke 2>&1 | grep -E "using GPU|batch|Error|error" | head -20
import glob, gzip, json
rec = [json.loads(l) for f in glob.glob("/tmp/smoke/val/*.gz") for l in gzip.open(f, "rt")]
assert len(rec) == 8, f"smoke test produced {len(rec)} samples, expected 8"
print(rec[0]["num_tokens"], "tokens, logprob", round(rec[0]["cumulative_logprob"], 2),
      rec[0]["finish_reason"])
print(rec[0]["text"][-300:])
"""
)


def monitor(num_shards: int, expected: dict[str, int] | None = None) -> dict[str, object]:
    return code(
        f"""
# Progress as plain text lines (visible in interactive mode AND in the log of a
# "Save & Run All" commit, where tqdm widgets are not logged). Also mirrored to progress.txt.
import datetime, subprocess, time

EXPECTED = {json.dumps(expected or EXPECTED_PARTS)}
TOTAL = sum(EXPECTED.values())
EVERY = 300  # seconds between progress lines
def done_parts():
    return sum(len(glob.glob(f"{{OUT}}/{{s}}/part-*.jsonl.gz")) for s in EXPECTED)
def gpu_status():
    q = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return " | ".join(f"GPU{{i}} {{u.strip()}}% {{int(m) / 1024:.1f}}GB"
                      for i, u, m in (l.split(",") for l in q.strip().splitlines()))
def report(t0, start_parts):
    done = done_parts()
    el = time.time() - t0
    rate = (done - start_parts) / el if el > 0 else 0
    eta = datetime.timedelta(seconds=int((TOTAL - done) / rate)) if rate > 0 else "?"
    state = ",".join("running" if p.poll() is None else f"exit {{p.returncode}}" for p in procs)
    line = (f"[{{datetime.timedelta(seconds=int(el))}}] parts {{done}}/{{TOTAL}} "
            f"({{100 * done / TOTAL:.0f}}%) | ETA {{eta}} | {{gpu_status()}} | procs: {{state}}")
    print(line, flush=True)
    with open(f"{{WORK}}/progress.txt", "a") as fh:
        fh.write(line + "\\n")

t0, start_parts = time.time(), done_parts()
report(t0, start_parts)
while any(p.poll() is None for p in procs):
    for _ in range(EVERY // 10):
        if all(p.poll() is not None for p in procs):
            break
        time.sleep(10)
    report(t0, start_parts)
codes = [p.returncode for p in procs]
print("exit codes:", codes)
for shard in range({num_shards}):
    print(f"--- shard {{shard}} log tail ---")
    print("".join(open(f"{{WORK}}/gen_shard{{shard}}.log").readlines()[-5:]))
assert all(c == 0 for c in codes), "a generation process failed - see the log tail above"
"""
    )


def launch(num_shards: int, extra: str = "[]") -> dict[str, object]:
    return code(
        f"""
# One background process per GPU; each loads the model once and walks all splits.
procs = []
for shard in range({num_shards}):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(shard))
    log = open(f"{{WORK}}/gen_shard{{shard}}.log", "a")
    procs.append(subprocess.Popen(
        [sys.executable, "-m", "sc_rl.data.generate_cache", "--split", SPLITS,
         "--shard", str(shard), "--num-shards", "{num_shards}", "--out-dir", OUT] + {extra},
        env=env, stdout=log, stderr=subprocess.STDOUT))
time.sleep(5)
print([p.poll() for p in procs], "(None = running)", flush=True)
"""
    )


CHECK_AND_ZIP = code(
    """
import collections, shutil
counts = collections.Counter(p.split("/")[-2] for p in glob.glob(f"{OUT}/*/part-*.jsonl.gz"))
print(dict(counts), "expected", EXPECTED)
assert all(counts[s] == n for s, n in EXPECTED.items()), "some parts are missing - re-run to resume"
shutil.make_archive(f"{WORK}/partial", "zip", OUT)
print(os.path.getsize(f"{WORK}/partial.zip") / 1e6, "MB ->", f"{WORK}/partial.zip")
"""
)


def kaggle_cells() -> list[dict[str, object]]:
    return [
        md(
            """
# Generate the LLM sample cache on Kaggle (2x T4)

Generates `K = 32` samples per problem for the `train, val, test, transfer` splits with vLLM,
one process per GPU (shards 0/1). Output parts go to `/kaggle/working/partial`; the run is
**resumable**: parts that exist are skipped.

**Settings:** Accelerator = **GPU T4 x2** (not TPU), Internet = **on**.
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
import glob, os, shutil, subprocess, sys, time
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
print(subprocess.run(["git", "log", "-1", "--oneline"], capture_output=True, text=True).stdout)
"""
        ),
        INSTALL,
        gpu_check(2),
        md("### Smoke test"),
        SMOKE,
        md("### Full generation: one process per GPU, with a live progress bar"),
        launch(2),
        monitor(2),
        md("### Check completeness and zip for download"),
        CHECK_AND_ZIP,
    ]


#: Second-model candidates for bonus E10, in order of preference: (tag, model id, extra flags).
MODEL2_CANDIDATES = [
    ("phi4mini", "microsoft/Phi-4-mini-instruct", []),
    ("qwen3_1p7b", "Qwen/Qwen3-1.7B", ["--no-thinking"]),
]


def model2_cells() -> list[dict[str, object]]:
    """Bonus E10: pilot two candidate models in parallel, then generate MATH-500 for the first
    one that passes the gates of CLAUDE.md §5.5."""
    return [
        md(
            """
# Bonus E10 — second LLM on MATH-500 (Kaggle, 2x T4)

1. **Pilot** both candidates in parallel (one per GPU): 50 MATH-500 problems x 8 samples, same
   prompt and sampling as the main cache. Gates: valid >= 95%, pass@1 in [0.35, 0.75],
   majority@8 - pass@1 >= 3 pp.
2. The **first candidate that passes** (Phi-4-mini-instruct, then Qwen3-1.7B non-thinking) is
   used for the **full test generation** (500 x 32), split over both GPUs.
3. Download `model2.zip` from the Output tab and send it over.

**Settings:** GPU T4 x2, Internet on. Run with *Save Version -> Save & Run All*.
"""
        ),
        code("!nvidia-smi"),
        code(
            f"""
import glob, json, os, shutil, subprocess, sys, time
REPO = "{REPO}"
WORK = "/kaggle/working"
PILOT = f"{{WORK}}/pilot_model2"
OUT = f"{{WORK}}/partial_model2"
SPLITS = "test"
CANDIDATES = {json.dumps(MODEL2_CANDIDATES)}
if not os.path.exists(f"{{WORK}}/repo"):
    subprocess.run(["git", "clone", "--depth", "1", "-b", "bonus-cross-model", REPO,
                    f"{{WORK}}/repo"], check=True)
os.chdir(f"{{WORK}}/repo")
print(subprocess.run(["git", "log", "-1", "--oneline"], capture_output=True, text=True).stdout)
"""
        ),
        code(
            """
!pip install -q vllm pyyaml tqdm "math-verify[antlr4_13_2]==0.9.0"
!pip install -q -e . --no-deps
!python -c "import vllm, torch, math_verify; print('vllm', vllm.__version__, 'torch', torch.__version__)"
"""
        ),
        gpu_check(2),
        md("### Pilot: both candidates in parallel, one per GPU"),
        code(
            """
procs = []
for gpu, (tag, model, flags) in enumerate(CANDIDATES):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    log = open(f"{WORK}/pilot_{tag}.log", "w")
    procs.append(subprocess.Popen(
        [sys.executable, "-m", "sc_rl.data.generate_cache", "--split", "test_pilot",
         "--problems-dir", "results/pilot_model2", "--out-dir", f"{PILOT}/{tag}/raw",
         "--n", "8", "--batch-problems", "25", "--model", model] + flags,
        env=env, stdout=log, stderr=subprocess.STDOUT))
while any(p.poll() is None for p in procs):
    time.sleep(30)
    print(time.strftime("%H:%M:%S"), [p.poll() for p in procs], flush=True)
print("pilot generation exit codes:", [p.returncode for p in procs], flush=True)

CHOSEN = None
for gpu, (tag, model, flags) in enumerate(CANDIDATES):
    if procs[gpu].returncode != 0:
        print(f"--- {tag}: generation failed ---")
        print("".join(open(f"{WORK}/pilot_{tag}.log").readlines()[-15:]))
        continue
    subprocess.run([sys.executable, "scripts/run_pilot.py", "report", "--name", "test_pilot",
                    "--pilot-dir", f"{PILOT}/{tag}",
                    "--problems", "results/pilot_model2/test_pilot.jsonl"], check=True)
    rep = json.load(open(f"{PILOT}/{tag}/test_pilot_report.json"))
    print(tag, model, {k: rep[k] for k in ("valid_rate", "pass_at_1", "majority_at_8",
                                          "truncated_rate", "mean_num_tokens")},
          rep["gates"], flush=True)
    if CHOSEN is None and all(rep["gates"].values()):
        CHOSEN = (tag, model, flags)
print("CHOSEN:", CHOSEN, flush=True)
assert CHOSEN is not None, "no candidate passed the pilot gates - send the log to Claude"
json.dump({"tag": CHOSEN[0], "model": CHOSEN[1], "flags": CHOSEN[2]},
          open(f"{WORK}/chosen_model2.json", "w"))
"""
        ),
        md("### Full MATH-500 generation (500 x 32) for the chosen model, both GPUs"),
        launch(2, extra='["--model", CHOSEN[1]] + CHOSEN[2]'),
        monitor(2, {"test": 20}),
        md("### Check completeness and zip for download"),
        code(
            """
import collections
counts = collections.Counter(p.split("/")[-2] for p in glob.glob(f"{OUT}/*/part-*.jsonl.gz"))
print(dict(counts), "expected", EXPECTED)
assert all(counts[s] == n for s, n in EXPECTED.items()), "missing parts - re-run to resume"
bundle = f"{WORK}/model2_bundle"
shutil.copytree(OUT, f"{bundle}/partial_model2", dirs_exist_ok=True)
shutil.copytree(PILOT, f"{bundle}/pilot_model2", dirs_exist_ok=True)
shutil.copy(f"{WORK}/chosen_model2.json", bundle)
for f in glob.glob(f"{WORK}/*.log") + glob.glob(f"{WORK}/progress.txt"):
    shutil.copy(f, bundle)
shutil.make_archive(f"{WORK}/model2", "zip", bundle)
print(os.path.getsize(f"{WORK}/model2.zip") / 1e6, "MB ->", f"{WORK}/model2.zip")
"""
        ),
    ]


def colab_cells() -> list[dict[str, object]]:
    return [
        md(
            """
# Generate the LLM sample cache on Colab (single GPU)

Same as the Kaggle notebook with one process. Google Drive is mounted so the resumable
`partial` folder survives disconnects. Runtime -> Change runtime type -> **T4 GPU**.
"""
        ),
        code("!nvidia-smi"),
        code(
            f"""
import glob, os, shutil, subprocess, sys, time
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
        ),
        INSTALL,
        gpu_check(1),
        md("### Smoke test"),
        SMOKE,
        md("### Full generation with a live progress bar"),
        launch(1),
        monitor(1),
        md("### Check completeness and zip for download"),
        CHECK_AND_ZIP,
    ]


def write(path: Path, cells: list[dict[str, object]]) -> None:
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    write(HERE / "generate_cache_kaggle.ipynb", kaggle_cells())
    write(HERE / "generate_cache_colab.ipynb", colab_cells())
    write(HERE / "generate_cache_model2_kaggle.ipynb", model2_cells())
