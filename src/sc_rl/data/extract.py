"""Answer extraction, correctness checking and clustering of equivalent answers.

Pipeline for one generated solution (report §Data):

1. take the content of the **last** ``\\boxed{...}`` (balanced braces); none -> invalid;
2. correctness: ``math_verify.verify(parse(gold), parse(pred))`` (GSM8K: numeric match first);
3. voting key: inside one problem, answers that are equivalent are merged with union-find;
   the cluster key is the normalized string of its earliest member (canonical representative).

``math_verify`` timeouts are disabled (they rely on ``signal.alarm``/multiprocessing, which is
platform dependent); instead, very long answers skip symbolic comparison entirely.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Literal

from math_verify import parse, verify

Domain = Literal["math", "gsm8k"]

#: Answers longer than this are compared only as normalized strings (guards sympy hangs).
MAX_SYMBOLIC_LEN = 200

_BOX_TOKENS = ("\\boxed", "\\fbox")

logging.getLogger("math_verify").setLevel(logging.ERROR)


def last_boxed(text: str | None) -> str | None:
    """Content of the last ``\\boxed{...}`` / ``\\fbox{...}`` in ``text`` (balanced braces).

    Also accepts the brace-less form ``\\boxed 5``. Returns ``None`` if there is no
    complete box or its content is empty.
    """
    if not text:
        return None
    start = max(text.rfind(tok) for tok in _BOX_TOKENS)
    while start >= 0:
        content = _box_content_at(text, start)
        if content is not None:
            return content
        # Unbalanced last box (e.g. truncated generation): try the previous one.
        start = max(text.rfind(tok, 0, start) for tok in _BOX_TOKENS)
    return None


def _box_content_at(text: str, start: int) -> str | None:
    tok = "\\boxed" if text.startswith("\\boxed", start) else "\\fbox"
    i = start + len(tok)
    if i < len(text) and text[i] == "{":
        depth = 0
        for j in range(i, len(text)):
            ch = text[j]
            if ch == "{" and (j == 0 or text[j - 1] != "\\"):
                depth += 1
            elif ch == "}" and (j == 0 or text[j - 1] != "\\"):
                depth -= 1
                if depth == 0:
                    content = text[i + 1 : j].strip()
                    return content or None
        return None
    if i < len(text) and text[i] == " ":
        m = re.match(r"\s+([^\s$]+)", text[i:])
        return m.group(1) if m else None
    return None


_NORM_SUBS: tuple[tuple[str, str], ...] = (
    (r"\\left|\\right", ""),
    (r"\\[,;:! ]", ""),
    (r"\\(d|t)frac", r"\\frac"),
    (r"\\text\{\s*\}", ""),
    (r"\s+", ""),
    (r"\.$", ""),
    (r"^\$+|\$+$", ""),
    (r"\.$", ""),
)


def normalize_str(ans: str) -> str:
    """Cheap canonical string form: drop spacing commands, ``\\left/\\right``, whitespace,
    surrounding ``$`` and a trailing period; ``\\dfrac``/``\\tfrac`` -> ``\\frac``."""
    s = ans
    for pat, rep in _NORM_SUBS:
        s = re.sub(pat, rep, s)
    return s


@lru_cache(maxsize=200_000)
def _parse_cached(ans: str) -> tuple[Any, ...]:
    if len(ans) > MAX_SYMBOLIC_LEN:
        return ()
    try:
        return tuple(parse(f"${ans}$", parsing_timeout=None))
    except Exception:  # pragma: no cover - math_verify swallows most errors itself
        return ()


#: Optional guard (off by default; see build_cache --symbolic-max-vars): answers longer than
#: 40 characters with more than this many distinct variables skip the symbolic comparison,
#: because sympy can stall on multivariate radical expressions.
SYMBOLIC_MAX_VARS: int | None = None

_ENV_RE = re.compile(r"\\(?:begin|end)\s*\{[^{}]*\}")
_TEXT_RE = re.compile(r"\\(?:text|mathrm|textbf|mbox|operatorname)\s*\{[^{}]*\}")
_CMD_RE = re.compile(r"\\[A-Za-z]+")


def num_variables(ans: str) -> int:
    """Distinct Latin letters outside LaTeX commands, environments and text blocks."""
    s = _CMD_RE.sub(" ", _TEXT_RE.sub(" ", _ENV_RE.sub(" ", ans)))
    return len(set(re.findall(r"[A-Za-z]", s)))


def _too_complex(ans: str) -> bool:
    if SYMBOLIC_MAX_VARS is None or len(ans) <= 40:
        return False
    return num_variables(ans) > SYMBOLIC_MAX_VARS


def _mv_verify_local(gold: str, pred: str) -> bool:
    pg, pp = _parse_cached(gold), _parse_cached(pred)
    if not pg or not pp:
        return False
    try:
        return bool(verify(list(pg), list(pp), timeout_seconds=None))
    except Exception:  # pragma: no cover
        return False


#: Optional wall-clock limit in seconds for one symbolic comparison (off by default; see
#: build_cache --symbolic-timeout). Portable: the comparison runs in a worker process that is
#: killed and restarted on timeout; a timed-out pair counts as "not equivalent".
SYMBOLIC_TIMEOUT: float | None = None
#: Number of comparisons that hit SYMBOLIC_TIMEOUT (recorded in the cache meta).
TIMEOUT_COUNT = 0
_worker: tuple[Any, Any] | None = None
_SLOW_ANSWERS: set[str] = set()


def _worker_loop(conn: Any) -> None:  # pragma: no cover - runs in a child process
    while True:
        msg = conn.recv()
        if msg is None:
            return
        conn.send(_mv_verify_local(*msg))


def _start_worker() -> tuple[Any, Any]:
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    proc = ctx.Process(target=_worker_loop, args=(child,), daemon=True)
    proc.start()
    return proc, parent


@lru_cache(maxsize=200_000)
def _mv_verify_timed(gold: str, pred: str) -> bool:
    global _worker, TIMEOUT_COUNT
    if _worker is None or not _worker[0].is_alive():
        _worker = _start_worker()
    proc, conn = _worker
    conn.send((gold, pred))
    if conn.poll(SYMBOLIC_TIMEOUT):
        return bool(conn.recv())
    proc.kill()
    proc.join()
    _worker = None
    TIMEOUT_COUNT += 1
    # The longer answer is almost always the expensive one: compare it as a string from now on,
    # so each pathological answer costs at most one timeout.
    _SLOW_ANSWERS.add(max(gold, pred, key=len))
    logging.getLogger(__name__).warning("symbolic comparison timed out: %r vs %r", gold, pred)
    return False


def _mv_verify(gold: str, pred: str) -> bool:
    if _too_complex(gold) or _too_complex(pred):
        return False
    if SYMBOLIC_TIMEOUT is not None:
        if gold in _SLOW_ANSWERS or pred in _SLOW_ANSWERS:
            return False
        return _mv_verify_timed(gold, pred)
    return _mv_verify_local(gold, pred)


_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def numeric_value(ans: str) -> float | None:
    """Parse a plain number from an answer (GSM8K style), ignoring ``$``, commas, ``%``,
    ``\\text{...}`` units and a trailing period. Returns ``None`` if ambiguous."""
    s = re.sub(r"\\text\{[^}]*\}", "", ans)
    s = re.sub(r"\\[$%]|[$%]|\\!|,|\s", "", s)
    s = s.rstrip(".")
    m = re.fullmatch(r"\\frac\{(-?\d+)\}\{(\d+)\}", s)
    if m and int(m.group(2)) != 0:
        return int(m.group(1)) / int(m.group(2))
    if _NUM_RE.fullmatch(s):
        return float(s)
    return None


def _numeric_equal(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-6 * max(1.0, abs(a), abs(b))


def is_correct(gold: str, pred: str | None, domain: Domain = "math") -> bool:
    """Whether ``pred`` (extracted boxed content) matches ``gold``."""
    if pred is None:
        return False
    if normalize_str(gold) == normalize_str(pred):
        return True
    if domain == "gsm8k":
        g, p = numeric_value(gold), numeric_value(pred)
        if g is not None and p is not None:
            return _numeric_equal(g, p)
    return _mv_verify(gold, pred)


def answers_equivalent(a: str, b: str, domain: Domain = "math") -> bool:
    """Symmetric equivalence used for vote clustering."""
    if normalize_str(a) == normalize_str(b):
        return True
    if domain == "gsm8k":
        x, y = numeric_value(a), numeric_value(b)
        if x is not None and y is not None:
            return _numeric_equal(x, y)
    return _mv_verify(a, b) or _mv_verify(b, a)


@dataclass
class _UnionFind:
    parent: list[int] = field(default_factory=list)

    def add(self) -> int:
        self.parent.append(len(self.parent))
        return len(self.parent) - 1

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, i: int, j: int) -> None:
        ri, rj = self.find(i), self.find(j)
        if ri != rj:
            # Keep the smaller index (earlier first appearance) as root -> deterministic.
            lo, hi = min(ri, rj), max(ri, rj)
            self.parent[hi] = lo


def cluster_answers(answers: Sequence[str | None], domain: Domain = "math") -> list[str | None]:
    """Map each answer to the key of its equivalence cluster (``None`` stays ``None``).

    Answers are first grouped by :func:`normalize_str`; groups are then merged with
    union-find over pairwise :func:`answers_equivalent`. The key of a cluster is the
    normalized string of its member that appears first in ``answers``. Deterministic:
    depends only on the order of ``answers``.
    """
    group_of_norm: dict[str, int] = {}
    group_norms: list[str] = []
    group_raws: list[str] = []
    uf = _UnionFind()
    for ans in answers:
        if ans is None:
            continue
        norm = normalize_str(ans)
        if norm not in group_of_norm:
            group_of_norm[norm] = uf.add()
            group_norms.append(norm)
            group_raws.append(ans)
    n = len(group_norms)
    for i in range(n):
        for j in range(i + 1, n):
            if uf.find(i) != uf.find(j) and answers_equivalent(
                group_raws[i], group_raws[j], domain
            ):
                uf.union(i, j)
    out: list[str | None] = []
    for ans in answers:
        if ans is None:
            out.append(None)
        else:
            root = uf.find(group_of_norm[normalize_str(ans)])
            out.append(group_norms[root])
    return out


_LAST_NUMBER_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def last_number(text: str | None) -> str | None:
    """Last number in ``text`` (``1,234`` and decimals kept), or ``None``."""
    if not text:
        return None
    found = _LAST_NUMBER_RE.findall(text)
    return found[-1] if found else None


def extract_answer(text: str | None, domain: Domain = "math") -> str | None:
    """Final answer of a generated solution.

    MATH: content of the last ``\\boxed{}`` (strict). GSM8K: the same, falling back to the last
    number in the text when there is no box — the standard "flexible-extract" rule for GSM8K,
    because the model often ends word problems with "The answer is 18." (docs/DECISIONS.md).
    """
    boxed = last_boxed(text)
    if boxed is not None or domain != "gsm8k":
        return boxed
    return last_number(text)


def gsm8k_gold(answer_field: str) -> str:
    """Gold answer of a GSM8K item: the number after ``####``."""
    if "####" not in answer_field:
        raise ValueError("GSM8K answer field has no '####' marker")
    return answer_field.split("####")[-1].strip().replace(",", "")
