"""CPU tests of the evaluation command (grpo_medusa/eval/run_eval.py) and of the paired comparison (grpo_medusa/eval/compare.py)."""
import sys

import numpy as np
import pytest

from grpo_medusa.common.modelio import load_tokenizer
from grpo_medusa.common.prompt import decode_completion, special_ids
from grpo_medusa.common.results import read_results, write_results
from grpo_medusa.common.tiny import make_tiny_model
from grpo_medusa.eval import compare
from grpo_medusa.eval.run_eval import accuracy_by_cap, build_parser, evaluate, run_settings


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


def test_run_settings_follow_the_protocol_line_and_name_what_overrides_it():
    """What a result file calls a protocol run: no overrides. Options that change the line are named."""
    import yaml
    from grpo_medusa.common.constants import REPO_ROOT
    from grpo_medusa.common.rule import GREEDY, DecodingRule
    config = yaml.safe_load((REPO_ROOT / "configs" / "eval_protocol.yaml").read_text())

    def settings(protocol, *options):
        args = build_parser().parse_args(["--model", "base", "--subset", "val", "--out", "x.json", "--protocol",
                                          protocol, *options])
        return run_settings(args, config[protocol])

    assert settings("main") == (True, 4096, "float32", GREEDY, None, [])
    assert settings("fallback") == (False, 1024, "float32", GREEDY, None, [])
    assert settings("main", "--batch-size", "20")[-1] == [] and settings("main", "--batch-size", "8")[-1] == ["batch_size"]
    # the sampled line: its rule, its time slices, one run per seed; none of this is an override
    assert settings("sampled") == (True, 8192, "float32", DecodingRule(0.6, 20, 0.95, 17), 256, [])
    assert settings("sampled", "--seed", "19") == (True, 8192, "float32", DecodingRule(0.6, 20, 0.95, 19), 256, [])
    assert settings("sampled", "--quantum", "256")[-1] == [] and settings("sampled", "--quantum", "128")[-2:] == (128, ["quantum"])
    # the validation screening of the GRPO runs: the main line with everything overridden, the same rule text
    screen = settings("main", "--lora", "c.pt", "--dtype", "bfloat16", "--quantum", "256", "--max-new", "8192",
                      "--temperature", "0.6", "--top-k", "20", "--top-p", "0.95", "--seed", "17")
    assert screen[:5] == (True, 8192, "bfloat16", DecodingRule(0.6, 20, 0.95, 17), 256)
    assert sorted(screen[5]) == ["dtype", "lora", "max_new", "quantum", "temperature"]
    assert screen[3].describe() == settings("sampled")[3].describe() == "sample T=0.6 top_k=20 top_p=0.95 seed=17"
    assert settings("main", "--temperature", "0.7")[3:] == (DecodingRule(0.7, 0, 1.0, 0), None, ["temperature"])
    assert settings("sampled", "--thinking", "0", "--max-new", "100")[-1] == ["thinking", "max_new"]


@pytest.fixture
def command(tmp_path, monkeypatch):
    """`python -m grpo_medusa.eval.run_eval` on the tiny model without a GPU: the CUDA bookkeeping of main() is replaced, the
    protocol file is a small one with a greedy line and a sampled line. Returns a function that runs the command and
    returns the result file."""
    import types

    import torch

    from grpo_medusa.eval import run_eval
    model = make_tiny_model()
    problems = [problem(i, g) for i, g in enumerate([3, 12, 40, 7])]
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "eval_protocol.yaml").write_text(
        "main: {thinking: true, decoding: greedy, max_new_tokens: 12, dtype: float32, batch_size: 2}\n"
        "sampled: {thinking: true, decoding: sample, temperature: 1.0, top_k: 20, top_p: 0.95, seeds: [5, 6],\n"
        "          max_new_tokens: 10, dtype: float32, quantum: 4}\n"
        "cap_sensitivity: [4, 8, 16]\n")
    from grpo_medusa.common import data, protocol
    monkeypatch.setattr(protocol, "PROTOCOL_FILE", tmp_path / "configs" / "eval_protocol.yaml")
    monkeypatch.setattr(run_eval, "load_model", lambda path, dtype: model)
    monkeypatch.setattr(data, "get_problems", lambda subset, limit=None: problems[:limit] if limit else problems)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda fraction: None)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: types.SimpleNamespace(total_memory=8 * 2 ** 30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: "none")

    def call(name, *options):
        out = str(tmp_path / f"{name}.json")
        monkeypatch.setattr(sys, "argv", ["run_eval", "--model", "tiny", "--subset", "val", "--out", out, *options])
        run_eval.main()
        return read_results(out)
    return call


def test_command_under_a_greedy_and_a_sampled_protocol_line(command, tok):
    from grpo_medusa.common.rule import DecodingRule
    greedy = command("greedy", "--protocol", "main")
    meta = greedy["meta"]
    assert (meta["decoding"], meta["random_streams"], meta["overrides"], meta["quantum"]) == ("greedy", None, [], None)
    assert (meta["max_new_tokens"], meta["batch_size"], meta["protocol"]) == (12, 2, "main")
    assert set(greedy["summary"]["by_cap"]) == {"4", "8"}

    first = command("s5", "--protocol", "sampled")                        # the line's rule, its first seed, its slices
    meta = first["meta"]
    assert meta["decoding"] == DecodingRule(1.0, 20, 0.95, 5).describe() == "sample T=1.0 top_k=20 top_p=0.95 seed=5"
    assert (meta["random_streams"], meta["overrides"], meta["quantum"], meta["max_new_tokens"]) == ("per problem", [], 4, 10)
    assert all(r["n_tokens"] <= 10 for r in first["results"])
    again, other = command("s5b", "--protocol", "sampled", "--seed", "5"), command("s6", "--protocol", "sampled", "--seed", "6")
    tokens = lambda result: [r["tokens"] for r in result["results"]]      # noqa: E731
    assert tokens(again) == tokens(first) != tokens(other) and other["meta"]["overrides"] == []
    assert other["meta"]["decoding"].endswith("seed=6")
    # a run of fewer problems or without time slices gives the same answers: one random stream per problem
    part = command("part", "--protocol", "sampled", "--limit", "2")
    assert tokens(part) == tokens(first)[:2]
    # the same rule given as options on the greedy line (the validation screening of the GRPO runs): same tokens up
    # to the cap, and the run is marked as not a protocol run
    screen = command("screen", "--protocol", "main", "--temperature", "1.0", "--top-k", "20", "--top-p", "0.95",
                     "--seed", "5", "--quantum", "4", "--max-new", "10")
    assert tokens(screen) == tokens(first) and screen["meta"]["decoding"] == first["meta"]["decoding"]
    assert sorted(screen["meta"]["overrides"]) == ["max_new", "quantum", "temperature"]
