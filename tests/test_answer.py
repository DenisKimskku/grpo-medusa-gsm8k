import pytest

from grpo_medusa.common.answer import extract_answer, find_numbers, format_number, gold_answer, is_correct

CASES = [
    # text, value, rule
    ("Total is 18.\n#### 18", 18, "hash"),
    ("#### 1,234", 1234, "hash"),
    ("#### $3.50", 3.5, "hash"),
    ("#### 18.", 18, "hash"),
    ("#### -7", -7, "hash"),
    ("first #### 3 then\n#### 5 apples (not 9)", 5, "hash"),
    ("The answer is \\boxed{42}.", 42, "boxed"),
    ("\\boxed{\\frac{10}{2} = 5}", 5, "boxed"),
    ("So she earns 10 dollars, 2 more than 8", 8, "last"),
    ("range 3-5 gives 5", 5, "last"),
    ("items 3,5 and 12,000", 12000, "last"),
    ("no digits here", None, None),
    ("####", None, None),
    ("<think>\n2+2=4\n</think>\n\n#### 4", 4, "hash"),
    ("<think>\n2+2=4 and then 5", None, None),                  # reasoning never closed -> no answer
    ("<think>a</think> x <think>b</think>\nfinal 9", 9, "last"),
    ("</think>\n\n#### 12", 12, "hash"),
]


@pytest.mark.parametrize("text,value,rule", CASES)
def test_extract(text, value, rule):
    p = extract_answer(text)
    assert p.rule == rule
    assert p.value == (None if value is None else float(value))
    assert p.strict == (rule == "hash")


def test_numbers_and_gold():
    assert find_numbers("a 1,000,000 b 2.5 c -3 d 7-2") == [1000000.0, 2.5, -3.0, 7.0, 2.0]
    assert gold_answer("12/60 = 0.2\n#### 1,080") == 1080.0
    assert is_correct(10.00001, 10) and not is_correct(10.1, 10) and not is_correct(None, 10)
    assert format_number(18.0) == "18" and format_number(0.5) == "0.5" and format_number(None) is None
