"""The decoding rule shared by AR evaluation and speculative decoding (grpo_medusa/common/rule.py)."""
import argparse

import pytest
import torch

from decoding_helpers import SAMPLED, ar_decode, prompts, tiny_backbone
from grpo_medusa.common import fastgen
from grpo_medusa.common.modelio import load_tokenizer
from grpo_medusa.common.prompt import special_ids
from grpo_medusa.common.rule import GREEDY, DecodingRule, add_rule_arguments, protocol_rule, rule_from_args


def test_description_is_the_text_of_result_files():
    assert GREEDY.describe() == "greedy" and GREEDY.greedy
    rule = DecodingRule(0.6, 20, 0.95, 17)
    assert rule.describe() == "sample T=0.6 top_k=20 top_p=0.95 seed=17" and not rule.greedy
    assert DecodingRule(1, 0, 1, 0).describe() == "sample T=1.0 top_k=0 top_p=1.0 seed=0"     # ints are normalised
    with pytest.raises(AssertionError, match="temperature"):
        DecodingRule(0.0)


def test_rule_from_the_command_line():
    ap = argparse.ArgumentParser()
    add_rule_arguments(ap)
    assert rule_from_args(ap.parse_args([])) == GREEDY
    assert rule_from_args(ap.parse_args(["--top-k", "20"])) == GREEDY          # no temperature: greedy
    args = ap.parse_args(["--temperature", "0.6", "--top-k", "20", "--top-p", "0.95", "--seed", "17"])
    assert rule_from_args(args) == DecodingRule(0.6, 20, 0.95, 17)
    assert rule_from_args(ap.parse_args(["--temperature", "0.6"])) == DecodingRule(0.6, 0, 1.0, 0)   # seed default


def test_description_is_parsed_back():
    for rule in (GREEDY, DecodingRule(0.6, 20, 0.95, 17), DecodingRule(1, 0, 1, 0), DecodingRule(0.02, 5, 0.5, 123)):
        assert DecodingRule.parse(rule.describe()) == rule
    with pytest.raises(AssertionError, match="not a decoding rule"):
        DecodingRule.parse("sample T=0.6")


def test_rule_of_a_protocol_entry():
    """configs/eval_protocol.yaml: greedy entries, and a sampled entry whose seed comes from --seed."""
    ap = argparse.ArgumentParser()
    add_rule_arguments(ap)
    greedy = dict(thinking=True, decoding="greedy", max_new_tokens=4096)
    sampled = dict(thinking=True, decoding="sample", temperature=0.6, top_k=20, top_p=0.95, seeds=[17, 18, 19])
    assert protocol_rule(greedy) == protocol_rule(dict(thinking=True)) == GREEDY
    assert protocol_rule(sampled) == DecodingRule(0.6, 20, 0.95, 17)            # default: the first reported seed
    assert protocol_rule(sampled, 0) == DecodingRule(0.6, 20, 0.95, 0)          # seed 0 is a seed, not "no seed"
    assert protocol_rule(dict(decoding="sample", temperature=0.5, seeds=[3])) == DecodingRule(0.5, 0, 1.0, 3)
    assert rule_from_args(ap.parse_args([]), greedy) == GREEDY
    assert rule_from_args(ap.parse_args([]), sampled) == DecodingRule(0.6, 20, 0.95, 17)
    assert rule_from_args(ap.parse_args(["--seed", "19"]), sampled) == DecodingRule(0.6, 20, 0.95, 19)
    assert rule_from_args(ap.parse_args(["--seed", "0"]), sampled) == DecodingRule(0.6, 20, 0.95, 0)
    # --temperature replaces the protocol's rule as a whole (an experiment, not a protocol run)
    assert rule_from_args(ap.parse_args(["--temperature", "1.0", "--seed", "5"]), sampled) == DecodingRule(1.0, 0, 1.0, 5)
    assert rule_from_args(ap.parse_args(["--temperature", "0.6", "--top-k", "20"]), greedy) == DecodingRule(0.6, 20, 1.0, 0)
    with pytest.raises(AssertionError, match="greedy or sample"):
        protocol_rule(dict(decoding="beam"))


def test_the_protocol_file_states_its_rules():
    """Every line of the shipped protocol has a rule; the sampled line samples with the seeds it lists."""
    import yaml
    from grpo_medusa.common.constants import REPO_ROOT
    config = yaml.safe_load((REPO_ROOT / "configs" / "eval_protocol.yaml").read_text())
    assert protocol_rule(config["main"]) == protocol_rule(config["fallback"]) == GREEDY
    line = config["sampled"]
    assert [protocol_rule(line, s).describe() for s in line["seeds"]] == [
        f"sample T=0.6 top_k=20 top_p=0.95 seed={s}" for s in (17, 18, 19)]
    assert line["thinking"] and line["dtype"] == "float32" and line["max_new_tokens"] in config["cap_sensitivity"]


def test_greedy_pick_is_the_argmax():
    logits = torch.randn(5, 300, generator=torch.Generator().manual_seed(0))
    assert GREEDY.pick(logits).tolist() == logits.argmax(-1).tolist()
    assert GREEDY.uniforms([1, 2, 3], 10) is None and GREEDY.generate_args() == dict(greedy=True)


def test_sampled_pick_inverts_the_truncated_distribution():
    logits = torch.log(torch.tensor([[0.1, 0.5, 0.04, 0.3, 0.06]])).repeat(7, 1)
    u = torch.tensor([0.0, 0.3, 0.62, 0.63, 0.85, 0.93, 0.999], dtype=torch.float64)
    # no truncation: tokens by decreasing probability 1, 3, 0, 4, 2 with cumulative mass 0.5, 0.8, 0.9, 0.96, 1
    assert DecodingRule(1.0).pick(logits, u).tolist() == [1, 1, 3, 3, 0, 4, 2]
    # top-3: tokens 1, 3, 0, renormalised 5/9, 3/9, 1/9; the nucleus (0.8) keeps the first two, whose mass 8/9 is
    # the new total: token 1 for u < 5/8, token 3 above
    assert DecodingRule(1.0, top_k=3, top_p=0.8).pick(logits, u).tolist() == [1, 1, 1, 3, 3, 3, 3]
    # a low temperature sharpens the distribution (p^4): cumulative mass 0.884, 0.9984, 0.9998, ...
    assert DecodingRule(0.25).pick(logits, u).tolist() == [1, 1, 1, 1, 1, 3, 0]


def test_uniform_numbers_depend_on_seed_prompt_and_position_only():
    a = SAMPLED.uniforms([5, 6, 7], 64)
    assert a.dtype == torch.float64 and a.shape == (64,) and 0 <= a.min() and a.max() < 1
    assert torch.equal(SAMPLED.uniforms([5, 6, 7], 64), a)
    assert torch.equal(SAMPLED.uniforms([5, 6, 7], 16), a[:16])                # a shorter run reads the same numbers
    assert not torch.equal(SAMPLED.uniforms([5, 6, 8], 64), a)
    assert not torch.equal(DecodingRule(0.02, 20, 0.95, seed=8).uniforms([5, 6, 7], 64), a)


def test_reference_loop_equals_the_evaluation_sampler():
    """The rule, applied token by token, gives what fastgen.generate (the sampler of grpo_medusa.eval.run_eval) gives with
    per-prompt random streams: speculative decoding verifies against the same rule."""
    model, ids, n = tiny_backbone().eval(), special_ids(load_tokenizer()), 24
    batch = prompts(3)
    tokens = fastgen.generate(model, batch, n, batch_size=2, stop_ids=(), pad_id=ids.pad_id, lean=False,
                              **SAMPLED.generate_args())[0]
    reference = [ar_decode(model, p, n, rule=SAMPLED)[0] for p in batch]
    assert tokens == reference
    assert reference != [ar_decode(model, p, n)[0] for p in batch]             # and it is not the greedy output
