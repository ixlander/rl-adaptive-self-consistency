"""Generate the LLM sample pools (GPU step). Resumable and shardable.

For every problem of a split, sample ``pool_size`` chain-of-thought solutions and store the
raw text, the number of generated tokens and the cumulative log-probability. Raw outputs go to
``{out_dir}/{split}/part-{batch:05d}.jsonl.gz``; a part that exists is never regenerated, so an
interrupted run (e.g. a Kaggle session limit) continues where it stopped. Answer extraction and
the parquet cache are built afterwards on CPU by :mod:`sc_rl.data.build_cache`.

Backends:

* ``vllm`` — fast, Linux only (Kaggle / Colab). Token log-probs come from vLLM (raw model
  log-probs of the sampled tokens).
* ``hf`` — ``transformers.generate``; works on Windows. Log-probs are recomputed with one
  teacher-forced forward pass (raw model log-probs of the sampled tokens), matching vLLM.

Kaggle with 2xT4 — one process per GPU::

    CUDA_VISIBLE_DEVICES=0 python -m sc_rl.data.generate_cache --split train \
        --shard 0 --num-shards 2 &
    CUDA_VISIBLE_DEVICES=1 python -m sc_rl.data.generate_cache --split train \
        --shard 1 --num-shards 2

This module deliberately avoids importing ``math_verify`` so that it runs in a minimal GPU
environment.
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import time
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from sc_rl.config import GenerationConfig, load_config
from sc_rl.data.problems import Problem, read_problems

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Sample:
    """One generated solution."""

    problem_id: str
    sample_idx: int
    text: str
    num_tokens: int
    cumulative_logprob: float
    finish_reason: str


class Generator(Protocol):
    def generate(self, problems: Sequence[Problem], n: int, seed: int) -> list[Sample]: ...


def problem_seed(base_seed: int, problem_id: str) -> int:
    """Stable per-problem seed (independent of batch boundaries and sharding)."""
    return (base_seed * 1_000_003 + zlib.crc32(problem_id.encode("utf-8"))) % (2**31 - 1)


def chat_messages(cfg: GenerationConfig, problem: Problem) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": cfg.system_prompt},
        {"role": "user", "content": problem.problem},
    ]


class VLLMGenerator:
    """vLLM backend (Linux)."""

    def __init__(
        self, cfg: GenerationConfig, template_kwargs: dict[str, Any] | None = None
    ) -> None:
        from vllm import LLM

        self.cfg = cfg
        self.template_kwargs = template_kwargs or {}
        self.llm = LLM(
            model=cfg.model,
            dtype=cfg.dtype,
            max_model_len=cfg.max_model_len,
            gpu_memory_utilization=cfg.gpu_memory_utilization,
            seed=cfg.seed,
        )
        self.tokenizer = self.llm.get_tokenizer()

    def generate(self, problems: Sequence[Problem], n: int, seed: int) -> list[Sample]:
        from vllm import SamplingParams

        prompts = [
            self.tokenizer.apply_chat_template(
                chat_messages(self.cfg, p),
                tokenize=False,
                add_generation_prompt=True,
                **self.template_kwargs,
            )
            for p in problems
        ]
        params = [
            SamplingParams(
                n=n,
                temperature=self.cfg.temperature,
                top_p=self.cfg.top_p,
                max_tokens=self.cfg.max_tokens,
                seed=problem_seed(seed, p.problem_id),
                logprobs=0,
            )
            for p in problems
        ]
        outputs = self.llm.generate(prompts, params, use_tqdm=False)
        samples: list[Sample] = []
        for p, out in zip(problems, outputs, strict=True):
            for i, comp in enumerate(out.outputs):
                cum = comp.cumulative_logprob
                if cum is None and comp.logprobs is not None:
                    cum = float(
                        sum(
                            lp[tok].logprob
                            for tok, lp in zip(comp.token_ids, comp.logprobs, strict=True)
                        )
                    )
                samples.append(
                    Sample(
                        problem_id=p.problem_id,
                        sample_idx=i,
                        text=comp.text,
                        num_tokens=len(comp.token_ids),
                        cumulative_logprob=float(cum) if cum is not None else float("nan"),
                        finish_reason=str(comp.finish_reason),
                    )
                )
        return samples


class HFGenerator:
    """``transformers`` backend (any OS). Slower; used for the local pilot."""

    def __init__(
        self,
        cfg: GenerationConfig,
        device: str = "cuda",
        template_kwargs: dict[str, Any] | None = None,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.cfg = cfg
        self.template_kwargs = template_kwargs or {}
        self.torch = torch
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model)
        self.tokenizer.padding_side = "left"
        dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16}.get(cfg.dtype, torch.float32)
        self.model = AutoModelForCausalLM.from_pretrained(cfg.model, torch_dtype=dtype).to(device)
        self.model.eval()

    def generate(self, problems: Sequence[Problem], n: int, seed: int) -> list[Sample]:
        torch = self.torch
        tok = self.tokenizer
        prompts = [
            tok.apply_chat_template(
                chat_messages(self.cfg, p),
                tokenize=False,
                add_generation_prompt=True,
                **self.template_kwargs,
            )
            for p in problems
        ]
        enc = tok(prompts, return_tensors="pt", padding=True).to(self.device)
        torch.manual_seed(problem_seed(seed, problems[0].problem_id))
        with torch.no_grad():
            seqs = self.model.generate(
                **enc,
                do_sample=True,
                temperature=self.cfg.temperature,
                top_p=self.cfg.top_p,
                top_k=0,
                max_new_tokens=self.cfg.max_tokens,
                num_return_sequences=n,
                pad_token_id=tok.pad_token_id,
            )
        prompt_len = enc["input_ids"].shape[1]
        attn = enc["attention_mask"].repeat_interleave(n, dim=0)
        eos_ids = set(self.model.generation_config.eos_token_id or [])
        if isinstance(self.model.generation_config.eos_token_id, int):
            eos_ids = {self.model.generation_config.eos_token_id}
        gen = seqs[:, prompt_len:]
        # Generated-token mask: up to and including the first EOS.
        is_eos = torch.zeros_like(gen, dtype=torch.bool)
        for e in eos_ids:
            is_eos |= gen == e
        after_eos = torch.cumsum(is_eos.int(), dim=1) - is_eos.int() > 0
        gen_mask = ~after_eos
        logprobs = self._token_logprobs(seqs, torch.cat([attn, gen_mask.long()], dim=1), prompt_len)
        samples: list[Sample] = []
        for row in range(seqs.shape[0]):
            p = problems[row // n]
            m = gen_mask[row]
            ids = gen[row][m]
            finished = bool(is_eos[row][m].any())
            text = tok.decode(ids, skip_special_tokens=True)
            samples.append(
                Sample(
                    problem_id=p.problem_id,
                    sample_idx=row % n,
                    text=text,
                    num_tokens=int(m.sum()),
                    cumulative_logprob=float(logprobs[row][m].sum()),
                    finish_reason="stop" if finished else "length",
                )
            )
        return samples

    def _token_logprobs(self, seqs: Any, mask: Any, prompt_len: int, chunk: int = 1) -> Any:
        torch = self.torch
        outs = []
        for s in range(0, seqs.shape[0], chunk):
            ids, am = seqs[s : s + chunk], mask[s : s + chunk]
            pos = (torch.cumsum(am, dim=1) - 1).clamp(min=0)  # left padding, as in generate()
            with torch.no_grad():
                logits = self.model(input_ids=ids, attention_mask=am, position_ids=pos).logits
            lp = torch.log_softmax(logits[:, prompt_len - 1 : -1].float(), dim=-1)
            outs.append(lp.gather(-1, ids[:, prompt_len:, None]).squeeze(-1))
            del logits, lp
        return torch.cat(outs, dim=0)


def part_path(out_dir: Path, split: str, batch: int) -> Path:
    return out_dir / split / f"part-{batch:05d}.jsonl.gz"


def write_part(path: Path, samples: Sequence[Sample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        for s in samples:
            fh.write(json.dumps(s.__dict__, ensure_ascii=False) + "\n")
    tmp.replace(path)


def read_parts(out_dir: Path, split: str) -> list[Sample]:
    samples: list[Sample] = []
    for path in sorted((out_dir / split).glob("part-*.jsonl.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            samples.extend(Sample(**json.loads(line)) for line in fh if line.strip())
    return samples


def generation_env(backend: str) -> dict[str, Any]:
    """Library versions and GPU of the generation machine (stored in the cache meta)."""
    import platform
    from importlib import metadata

    info: dict[str, Any] = {"backend": backend, "platform": platform.platform()}
    for pkg in ("vllm", "transformers", "torch"):
        try:
            info[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            info[pkg] = None
    try:
        import torch

        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:  # pragma: no cover
        info["gpu"] = None
    info["date_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return info


def run(
    problems: Sequence[Problem],
    generator: Generator,
    *,
    split: str,
    out_dir: Path,
    n: int,
    seed: int,
    batch_problems: int,
    shard: int = 0,
    num_shards: int = 1,
) -> int:
    """Generate all missing parts of this shard. Returns number of parts written."""
    from tqdm import tqdm

    n_batches = (len(problems) + batch_problems - 1) // batch_problems
    mine = [b for b in range(n_batches) if b % num_shards == shard]
    todo = [b for b in mine if not part_path(out_dir, split, b).exists()]
    written = 0
    bar = tqdm(
        total=len(mine),
        initial=len(mine) - len(todo),
        desc=f"{split} shard {shard}",
        unit="part",
        mininterval=10,
    )
    for b in todo:
        batch = problems[b * batch_problems : (b + 1) * batch_problems]
        t0 = time.time()
        samples = generator.generate(batch, n, seed)
        write_part(part_path(out_dir, split, b), samples)
        written += 1
        bar.update(1)
        log.info(
            "%s batch %d/%d: %d samples in %.0fs",
            split,
            b + 1,
            n_batches,
            len(samples),
            time.time() - t0,
        )
    bar.close()
    return written


def ensure_gpu() -> dict[str, Any]:
    """Fail fast if no CUDA GPU is visible (never silently generate on CPU)."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "No CUDA GPU visible to this process. On Kaggle set Accelerator = 'GPU T4 x2' "
            "(not TPU / None); locally check CUDA_VISIBLE_DEVICES and the torch build. "
            "Pass --allow-cpu only for debugging."
        )
    props = torch.cuda.get_device_properties(0)
    info = {
        "device": torch.cuda.get_device_name(0),
        "memory_gb": round(props.total_memory / 1e9, 1),
        "capability": f"{props.major}.{props.minor}",
        "visible_devices": torch.cuda.device_count(),
    }
    log.info("using GPU: %s", info)
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--split", required=True, help="split name(s), comma-separated")
    parser.add_argument("--problems-dir", default="data/problems")
    parser.add_argument("--out-dir", default="data/cache/_partial")
    parser.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None, help="first N problems only")
    parser.add_argument("--n", type=int, default=None, help="override pool_size")
    parser.add_argument("--batch-problems", type=int, default=None)
    parser.add_argument("--model", default=None, help="override generation.model")
    parser.add_argument("--allow-cpu", action="store_true", help="debug only: skip GPU check")
    parser.add_argument(
        "--no-thinking",
        action="store_true",
        help="pass enable_thinking=False to the chat template (Qwen3-style reasoning models)",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if not args.allow_cpu:
        ensure_gpu()
    cfg = load_config(args.config).generation
    if args.model:
        from dataclasses import replace

        cfg = replace(cfg, model=args.model)
    tkw: dict[str, Any] = {"enable_thinking": False} if args.no_thinking else {}
    gen: Generator = (
        VLLMGenerator(cfg, template_kwargs=tkw)
        if args.backend == "vllm"
        else HFGenerator(cfg, template_kwargs=tkw)
    )
    # The model is loaded once; splits (comma-separated) are processed in order.
    for split in args.split.split(","):
        problems = read_problems(Path(args.problems_dir) / f"{split}.jsonl")
        if args.limit:
            problems = problems[: args.limit]
        meta_path = Path(args.out_dir) / split / f"gen_meta-shard{args.shard}.json"
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        if not meta_path.exists():
            meta: dict[str, Any] = {
                "generation": cfg.__dict__,
                "chat_template_kwargs": tkw,
                "env": generation_env(args.backend),
                "n": args.n or cfg.pool_size,
            }
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8", newline="\n")
        run(
            problems,
            gen,
            split=split,
            out_dir=Path(args.out_dir),
            n=args.n or cfg.pool_size,
            seed=cfg.seed,
            batch_problems=args.batch_problems or cfg.batch_problems,
            shard=args.shard,
            num_shards=args.num_shards,
        )


if __name__ == "__main__":
    main()
