"""CPU tests of the evaluation command (p2/eval/run_eval.py) and of the paired comparison (p2/eval/compare.py)."""
import sys

import numpy as np
import pytest

from p2.common.modelio import load_tokenizer
from p2.common.prompt import decode_completion, special_ids
from p2.common.results import read_results, write_results
from p2.common.tiny import make_tiny_model
from p2.eval import compare
from p2.eval.run_eval import accuracy_by_cap, evaluate


@pytest.fixture(scope="module")
def tok():
    return load_tokenizer()


def problem(i, gold):
    return dict(id=f"gsm8k-train-{i:04d}", index=i, question=f"What is {gold} plus zero?", reference=f"#### {gold}",
                gold=float(gold))


def test_accuracy_by_cap_cuts_tokens_and_parses_again(tok):
    sp = special_ids(tok)
    encode = lambda text: tok(text, add_special_tokens=False).input_ids
    thinking = encode("<think>\nfive plus five is ten\n</think>")
    assert thinking[0] == sp.think_open and thinking[-1] == sp.think_close
    right = thinking + encode("\n\n#### 10") + [sp.im_end]
    wrong = encode("<think>\nno idea\n</think>\n\n#### 7") + [sp.im_end]
    never_closed = encode("<think>\n" + "so 10 and then " * 20)
    problems = [problem(0, 10), problem(1, 10), problem(2, 10)]
    caps = [len(thinking) - 1, len(thinking) + 1, len(right) - 2, len(right) - 1, len(right), 4096]
    by_cap = accuracy_by_cap(tok, problems, [right, wrong, never_closed], caps)
    assert list(by_cap) == [str(c) for c in caps]
    assert by_cap[str(len(thinking) - 1)] == 0.0         # cut inside <think>: no answer
    assert by_cap[str(len(thinking) + 1)] == 0.0         # think closed, but the answer has not started
    assert by_cap[str(len(right) - 2)] == 0.0            # "#### 1": the digits "1", "0" are separate tokens
    assert by_cap[str(len(right) - 1)] == by_cap[str(len(right))] == by_cap["4096"] == pytest.approx(1 / 3)


def test_evaluate_on_tiny_model(tok, tmp_path):
    model = make_tiny_model()
    problems = [problem(i, g) for i, g in enumerate([3, 12, 40])]
    rows, extra, stats = evaluate(model, tok, problems, thinking=True, max_new=16, batch_size=2, caps=[8, 16, 32])
    assert [r["id"] for r in rows] == [p["id"] for p in problems]
    for r in rows:
        assert {"gold", "answer", "correct", "strict", "rule", "n_tokens", "n_think_tokens", "finished", "response",
                "tokens"} <= set(r)
        assert len(r["tokens"]) == r["n_tokens"] <= 16
        assert decode_completion(tok, r["tokens"]) == r["response"]
    assert set(extra["by_cap"]) == {"8", "16"}            # caps above max_new would describe a run that never happened
    assert extra["by_cap"]["16"] == sum(r["correct"] for r in rows) / len(rows)
    assert set(extra) == {"by_cap", "mean_think_tokens", "unclosed_think_rate", "strict_format_rate"}
    assert stats["n_tokens"] == sum(r["n_tokens"] for r in rows)

    sampled = [evaluate(model, tok, problems, True, 16, 2, temperature=1.0, seed=5)[0] for _ in range(2)]
    assert [r["tokens"] for r in sampled[0]] == [r["tokens"] for r in sampled[1]] != [r["tokens"] for r in rows]

    path = str(tmp_path / "result.json")
    summary = write_results(path, dict(system="tiny"), rows, extra)
    stored = read_results(path)
    assert stored["summary"] == summary and "by_cap" in summary and "accuracy" in summary
    assert stored["results"][0]["tokens"] == rows[0]["tokens"] and stored["meta"]["system"] == "tiny"


def test_paired_bootstrap_ci():
    same = np.array([True, False] * 50)
    assert list(compare.paired_bootstrap_ci(same, same)) == [0.0, 0.0]
    a = np.array([True] * 50 + [False] * 30 + [True] * 10 + [False] * 10)      # A right on 60
    b = np.array([True] * 50 + [True] * 30 + [False] * 10 + [False] * 10)      # B right on 80: +30 / -10
    low, high = compare.paired_bootstrap_ci(a, b, n_boot=2000)
    assert 0.05 < low < 0.2 < high < 0.35                                      # observed difference 0.20, clearly > 0
    assert list(compare.paired_bootstrap_ci(b, a, n_boot=2000)) == [-high, -low]


def test_compare_command(tmp_path, monkeypatch, capsys):
    def rows(correct):
        return [dict(id=f"gsm8k-train-{i:04d}", correct=c, strict=c, answer="1", n_tokens=5, finished=True)
                for i, c in enumerate(correct)]

    path_a, path_b = str(tmp_path / "a.json"), str(tmp_path / "b.json")
    write_results(path_a, {}, rows([True, True, False, False, False]))
    write_results(path_b, {}, rows([True, False, True, True, False])[::-1])     # same problems, other order
    monkeypatch.setattr(sys, "argv", ["compare", path_a, path_b])
    compare.main()
    out = capsys.readouterr().out
    assert "accuracy 0.4000  (2/5)" in out and "accuracy 0.6000  (3/5)" in out and "B - A  +0.2000" in out
    assert "both right 1 | only A right 1 | only B right 2 | both wrong 1" in out
