from __future__ import annotations

import pytest

from sc_rl.data.extract import (
    answers_equivalent,
    cluster_answers,
    gsm8k_gold,
    is_correct,
    last_boxed,
    normalize_str,
    numeric_value,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (r"so the answer is \boxed{5}.", "5"),
        (r"\boxed{\frac{1}{2}}", r"\frac{1}{2}"),
        (r"\boxed{\dfrac{\sqrt{3}}{2}}", r"\dfrac{\sqrt{3}}{2}"),
        (r"\boxed{-7}", "-7"),
        (r"\boxed{0.25}", "0.25"),
        (r"\boxed{\text{Monday}}", r"\text{Monday}"),
        (r"\boxed{\{1, 2\}}", r"\{1, 2\}"),
        (r"\boxed{(-\infty, 2]}", r"(-\infty, 2]"),
        (r"\boxed{x^{2}+\frac{1}{x^{3}}}", r"x^{2}+\frac{1}{x^{3}}"),
        (r"first \boxed{1} then \boxed{2}", "2"),
        (r"$\boxed 7$", "7"),
        (r"\fbox{12}", "12"),
        ("no box here, answer 5", None),
        (r"\boxed{}", None),
        (r"\boxed{3} and truncated \boxed{\frac{1}{", "3"),
        ("", None),
        (None, None),
    ],
)
def test_last_boxed(text: str | None, expected: str | None) -> None:
    assert last_boxed(text) == expected


def test_normalize_str() -> None:
    assert normalize_str(r"\left( 1, 2 \right)") == "(1,2)"
    assert normalize_str(r"\dfrac{1}{2}") == normalize_str(r"\frac{1}{2}")
    assert normalize_str("$5$.") == "5"


@pytest.mark.parametrize(
    ("gold", "pred", "expected"),
    [
        (r"\frac{1}{2}", "0.5", True),
        (r"\frac{1}{2}", r"\dfrac{1}{2}", True),
        (r"\frac{1}{2}", "1/2", True),
        ("-3", "-3.0", True),
        ("-3", "3", False),
        (r"2\sqrt{3}", r"\sqrt{12}", True),
        (r"\text{(C)}", "C", True),
        (r"\text{Monday}", "Monday", True),
        ("3, 5", "5, 3", True),
        ("(1,2)", "(2,1)", False),
        ("[1,2)", "[1,2]", False),
        (r"90^\circ", "90", True),
        ("1,000", "1000", True),
        ("4", None, False),
        ("4", "5", False),
    ],
)
def test_is_correct_math(gold: str, pred: str | None, expected: bool) -> None:
    assert is_correct(gold, pred, "math") is expected


@pytest.mark.parametrize(
    ("ans", "value"),
    [
        ("18", 18.0),
        (r"\$18", 18.0),
        ("1,234", 1234.0),
        ("-2.5", -2.5),
        (r"18 \text{ dollars}", 18.0),
        (r"25\%", 25.0),
        (r"\frac{3}{4}", 0.75),
        ("x+1", None),
    ],
)
def test_numeric_value(ans: str, value: float | None) -> None:
    assert numeric_value(ans) == value


def test_is_correct_gsm8k() -> None:
    assert is_correct("18", r"\$18.00", "gsm8k")
    assert is_correct("1234", "1,234", "gsm8k")
    assert not is_correct("18", "19", "gsm8k")


def test_gsm8k_gold() -> None:
    assert gsm8k_gold("blah <<3*6=18>>\n#### 1,800") == "1800"
    with pytest.raises(ValueError):
        gsm8k_gold("no marker")


def test_answers_equivalent_symmetric() -> None:
    assert answers_equivalent("0.5", r"\frac12")
    assert answers_equivalent(r"\frac12", "0.5")
    assert not answers_equivalent("2", "3")


def test_cluster_equivalent_forms() -> None:
    keys = cluster_answers(["1/2", None, "0.5", r"\frac{1}{2}", "3", r"\dfrac12", "3.0"])
    assert keys[1] is None
    assert keys[0] == keys[2] == keys[3] == keys[5] == "1/2"
    assert keys[4] == keys[6] == "3"
    assert keys[0] != keys[4]


def test_cluster_deterministic_representative() -> None:
    a = cluster_answers(["0.5", "1/2"])
    b = cluster_answers(["1/2", "0.5"])
    assert a == ["0.5", "0.5"]
    assert b == ["1/2", "1/2"]


def test_cluster_gsm8k_numeric() -> None:
    keys = cluster_answers(["18", r"\$18", "18.0", "20"], "gsm8k")
    assert keys == ["18", "18", "18", "20"]


def test_cluster_all_invalid() -> None:
    assert cluster_answers([None, None]) == [None, None]


@pytest.mark.parametrize(
    ("text", "domain", "expected"),
    [
        (r"so \boxed{18}", "gsm8k", "18"),
        ("She makes 9 * $2 = $18 every day. The answer is 18.", "gsm8k", "18"),
        ("Total: 1,234 apples.", "gsm8k", "1,234"),
        ("It costs -3.5 dollars", "gsm8k", "-3.5"),
        ("no numbers at all", "gsm8k", None),
        ("The answer is 18.", "math", None),  # MATH stays strict: \boxed only
        (r"x = 3 and \boxed{4}", "math", "4"),
    ],
)
def test_extract_answer(text: str, domain: str, expected: str | None) -> None:
    from sc_rl.data.extract import extract_answer

    assert extract_answer(text, domain) == expected  # type: ignore[arg-type]


def test_symbolic_guard_off_by_default_and_skips_multivariate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sc_rl.data import extract

    heavy = r"\frac{2(a^2 - (b - c)^2)}{bc \sqrt{1 - 4(a^2 - b^2 + 2bc - c^2)^2}}"
    assert extract.num_variables(heavy) == 3
    assert extract.num_variables(r"\begin{pmatrix} 1 \\ 2 \end{pmatrix}") == 0
    assert extract.num_variables(r"\text{Evelyn}") == 0
    assert extract.SYMBOLIC_MAX_VARS is None  # default: behaviour of the main cache unchanged
    assert not extract._too_complex(heavy)
    monkeypatch.setattr(extract, "SYMBOLIC_MAX_VARS", 2)
    assert extract._too_complex(heavy)
    assert not extract._too_complex("1/2")
    # identical strings still match through the normalized fast path
    assert extract.answers_equivalent(heavy, heavy)
    assert not extract.answers_equivalent(heavy, heavy.replace("4(", "5("))


def test_symbolic_timeout_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    from sc_rl.data import extract

    monkeypatch.setattr(extract, "SYMBOLIC_TIMEOUT", 30.0)
    extract._mv_verify_timed.cache_clear()
    assert extract.answers_equivalent("0.5", r"\frac{1}{2}")  # goes through the worker
    assert not extract.answers_equivalent("2", "3")
    monkeypatch.setattr(extract, "SYMBOLIC_TIMEOUT", 1e-9)  # forces a timeout + restart
    before = extract.TIMEOUT_COUNT
    assert not extract._mv_verify_timed("x^2 + 2x", "2x + x^2")
    assert before + 1 == extract.TIMEOUT_COUNT
    monkeypatch.setattr(extract, "SYMBOLIC_TIMEOUT", 30.0)
    assert extract._mv_verify_timed("0.25", r"\frac14")  # worker restarted cleanly
