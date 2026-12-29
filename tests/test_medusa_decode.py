"""Speculative decoder on a tiny random backbone (CPU, float32): tree verification, cache commit, equality with AR
decoding (greedy, and under a sampled decoding rule) for every kind of head and policy, and the call / acceptance
accounting."""
import math

import pytest
import torch

from decoding_helpers import (POLICIES, SAMPLED, ScriptedHeads, ar_decode, greedy_ar, prompts, random_heads, sometimes,
                              tiny_backbone)
from grpo_medusa.medusa import decode
from grpo_medusa.medusa.decode import commit, speculative_decode, tree_forward
from grpo_medusa.medusa.metrics import rho
from grpo_medusa.medusa.policy import PolicyConfig, Tree

N = 32                                                       # length of the reference continuation


class ConstantHeads:
    """Every head proposes the same token with probability ~1."""
    n_heads = 2

    def __init__(self, token: int):
        self.token = token

    def head_logits(self, k, h, prev_tokens):
        logits = torch.zeros(len(h), 151936)
        logits[:, self.token] = 30.0
        return logits


@pytest.fixture(scope="module")
def setup():
    model, prompt = tiny_backbone(), prompts()[0]
    tokens, hidden = greedy_ar(model, prompt, N)
    assert len(set(tokens)) > N // 2                         # a varied sequence, not one repeated token
    assert greedy_ar(model, prompt, 7)[0] == tokens[:7]      # a smaller cap gives a prefix of the same output
    heads = {
        "oracle": ScriptedHeads(tokens, hidden, n_heads=3),
        "oracle_rank2": ScriptedHeads(tokens, hidden, n_heads=3, rank=2),         # right, but only as second candidate
        "oracle_rank3": ScriptedHeads(tokens, hidden, n_heads=3, rank=3),
        "depth1_only": ScriptedHeads(tokens, hidden, n_heads=3, right=lambda k, j: k == 1),
        "never": ScriptedHeads(tokens, hidden, n_heads=3, right=lambda k, j: False),
        "mixed": ScriptedHeads(tokens, hidden, n_heads=3, right=sometimes()),
        "mixed_rank2": ScriptedHeads(tokens, hidden, n_heads=3, rank=2, right=sometimes()),
        "random_medusa": random_heads(model, "medusa"),
        "random_hydra": random_heads(model, "hydra"),
    }
    return model, prompt, tokens, heads


def path_to(tree: Tree, i: int) -> list:
    return path_to(tree, tree.parent[i]) + [i] if i >= 0 else []


def kv_of(cache) -> list:
    return [t for layer in cache.layers for t in (layer.keys, layer.values)]


def check_log(tokens, rounds, calls, cfg, max_new):
    """Identities that hold for every run, whatever the heads do."""
    assert calls == 1 + len(rounds)                          # prefill + one call per round, none after the last token
    emitted = 1                                              # tokens emitted before the round (the prefill gives one)
    for r in rounds:
        assert 0 <= r["K"] <= r["gamma"] <= min(cfg.max_depth, max_new - emitted)    # never proposes beyond the cap
        assert r["nodes"] == sum(r["per_depth"]) <= cfg.node_budget and len(r["per_depth"]) == r["gamma"]
        assert 1 <= r["leaves"] <= max(r["nodes"], 1) and len(r["q"]) == r["gamma"]
        assert all(0 <= b <= a + 1e-5 for a, b in zip([1.0] + r["q"], r["q"]))      # a_j cannot grow with the depth
        assert r["K"] < r["gamma"] or not r["ended_early"]
        emitted += r["K"] + 1                                # K accepted tokens + the bonus token
    assert len(tokens) in (emitted, emitted - 1)             # the last round may end without a bonus token


@torch.no_grad()
def test_tree_forward_equals_a_plain_forward_on_every_path(setup):
    model, prompt, G, _ = setup
    prefix = prompt + G[:6]
    past = model.model(input_ids=torch.tensor([prefix]), use_cache=True).past_key_values
    # base token, three children (the first is the true continuation), two grandchildren under every child
    tree = Tree([G[6], G[7], 5, 9, G[8], 17, 23, 29, 31, 37], [-1, 0, 0, 0, 1, 1, 2, 2, 3, 3],
                [0, 1, 1, 1, 2, 2, 2, 2, 2, 2], [])
    logits = model.lm_head(tree_forward(model, past, tree))
    assert past.get_seq_length() == len(prefix) + 10
    for i in range(10):
        plain = model(input_ids=torch.tensor([prefix + [tree.tokens[j] for j in path_to(tree, i)]])).logits[0, -1]
        assert torch.allclose(logits[i], plain, atol=1e-4), i
    # the check has teeth: siblings (same position, different token or different ancestors) get different logits
    assert (logits[4] - logits[6]).abs().max() > 1e-2 and (logits[1] - logits[2]).abs().max() > 1e-2
    assert logits[0].argmax() == G[7] and logits[1].argmax() == G[8] and logits[4].argmax() == G[9]


@torch.no_grad()
def test_commit_leaves_the_cache_of_the_committed_sequence(setup):
    model, prompt, G, _ = setup
    committed = prompt + G[:6]
    past = model.model(input_ids=torch.tensor([committed]), use_cache=True).past_key_values
    shape = ([-1, 0, 0, 0, 1, 1, 2, 2, 3, 3], [0, 1, 1, 1, 2, 2, 2, 2, 2, 2], [])
    # three rounds on the same cache: a branch whose nodes are not adjacent, only the base token, the first branch
    for accepted, tokens in [([0, 3, 9], [50, 51, 52, 53, 54, 55, 56, 57, 58, 59]),
                             ([0], [60, 61, 62, 63, 64, 65, 66, 67, 68, 69]),
                             ([0, 1, 4], [70, 71, 72, 73, 74, 75, 76, 77, 78, 79])]:
        prefix_len = past.get_seq_length()
        tree_forward(model, past, Tree(tokens, *shape))
        commit(past, prefix_len, accepted)
        committed = committed + [tokens[i] for i in accepted]
        fresh = model.model(input_ids=torch.tensor([committed]), use_cache=True).past_key_values
        assert past.get_seq_length() == len(committed)
        for ours, plain in zip(kv_of(past), kv_of(fresh)):
            assert ours.shape == plain.shape and torch.allclose(ours, plain, atol=1e-4)


@pytest.mark.parametrize("kind, policy", [("mixed", "adaptive"), ("mixed_rank2", "gated_tree"),
                                          ("random_hydra", "budget")])
def test_cache_after_every_round_of_the_decoder(setup, monkeypatch, kind, policy):
    model, prompt, G, heads = setup
    lengths = []

    def checked_commit(past, prefix_len, path):
        commit(past, prefix_len, path)
        lengths.append(past.get_seq_length())
        # the output is the AR greedy output, so the cache must be the one of prompt + the first greedy tokens
        fresh = model.model(input_ids=torch.tensor([(prompt + G)[:lengths[-1]]]), use_cache=True).past_key_values
        for ours, plain in zip(kv_of(past), kv_of(fresh)):
            assert ours.shape == plain.shape and torch.allclose(ours, plain, atol=1e-4)

    monkeypatch.setattr(decode, "commit", checked_commit)
    tokens, rounds, calls = speculative_decode(model, heads[kind], prompt, N, POLICIES[policy], ())
    # after round r the cache holds the prompt, the base tokens and the accepted tokens of rounds 1..r
    expected, total = [], len(prompt)
    for r in rounds:
        total += 1 + r["K"]
        expected.append(total)
    assert tokens == G and lengths == expected


@pytest.mark.parametrize("policy", list(POLICIES))
@pytest.mark.parametrize("kind", ["oracle", "oracle_rank3", "depth1_only", "never", "mixed", "mixed_rank2",
                                  "random_medusa", "random_hydra"])
def test_output_equals_ar_greedy(setup, kind, policy):
    model, prompt, G, heads = setup
    tokens, rounds, calls = speculative_decode(model, heads[kind], prompt, N, POLICIES[policy], ())
    assert tokens == G
    check_log(tokens, rounds, calls, POLICIES[policy], N)
    if kind == "never":                                      # no head is ever right: one call per token, like AR
        assert calls == N and rho(rounds) == 0.0 and all(r["K"] == 0 for r in rounds)


@pytest.fixture(scope="module")
def sampled_setup(setup):
    """The same backbone and prompt under the sampled rule: its AR output and heads that know that output."""
    model, prompt, G, _ = setup
    tokens, hidden = ar_decode(model, prompt, N, rule=SAMPLED)
    different = sum(a != b for a, b in zip(tokens, G))
    assert different >= N // 4 and len(set(tokens)) > N // 2 # really sampled, and varied
    own = [int(model.lm_head(h).argmax()) for h in hidden]   # the most likely token at every sampled position ...
    assert 3 <= sum(a == b for a, b in zip(tokens, own)) <= N - 3     # ... is drawn at some positions, not at others
    heads = {
        "oracle": ScriptedHeads(tokens, hidden, n_heads=3),
        "oracle_rank3": ScriptedHeads(tokens, hidden, n_heads=3, rank=3),
        "never": ScriptedHeads(tokens, hidden, n_heads=3, right=lambda k, j: False),
        "mixed": ScriptedHeads(tokens, hidden, n_heads=3, right=sometimes()),
        "random_hydra": random_heads(model, "hydra"),
    }
    return model, prompt, tokens, heads


@pytest.mark.parametrize("policy", list(POLICIES))
@pytest.mark.parametrize("kind", ["oracle", "oracle_rank3", "never", "mixed", "random_hydra"])
def test_output_equals_ar_under_a_sampled_rule(sampled_setup, kind, policy):
    """Verification against the sampled rule: the output is the sampled AR output, token for token, whatever the
    heads propose, and heads that know the sampled continuation are accepted like greedy oracles."""
    model, prompt, S, heads = sampled_setup
    tokens, rounds, calls = speculative_decode(model, heads[kind], prompt, N, POLICIES[policy], (), SAMPLED)
    assert tokens == S
    check_log(tokens, rounds, calls, POLICIES[policy], N)
    if kind == "never":
        assert calls == N and rho(rounds) == 0.0
    if kind == "oracle" and policy in ("chain2", "chain3"):
        assert rho(rounds) == 1.0 and calls < N / 2


@pytest.mark.parametrize("max_new", [1, 2, 3, 5, 16])
def test_token_cap_and_stop_token_under_a_sampled_rule(sampled_setup, max_new):
    model, prompt, S, heads = sampled_setup
    for kind in ("oracle", "mixed"):
        tokens, rounds, calls = speculative_decode(model, heads[kind], prompt, max_new, POLICIES["chain3"], (), SAMPLED)
        assert tokens == S[:max_new]                         # the random numbers of a position do not depend on the cap
        check_log(tokens, rounds, calls, POLICIES["chain3"], max_new)
    stop = S[9]
    first = S.index(stop)                                    # the output ends where the stop token is first drawn
    tokens, _, _ = speculative_decode(model, heads["oracle"], prompt, N, POLICIES["wide"], {stop}, SAMPLED)
    assert tokens == S[:first + 1] == ar_decode(model, prompt, N, {stop}, SAMPLED)[0]


def test_a_greedy_decoder_does_not_reproduce_the_sampled_output(sampled_setup):
    model, prompt, S, heads = sampled_setup
    assert speculative_decode(model, heads["oracle"], prompt, N, POLICIES["chain2"], ())[0] != S


@pytest.mark.parametrize("max_new", [1, 2, 3, 4, 5, 7, 16])
@pytest.mark.parametrize("policy", list(POLICIES))
def test_token_cap_cuts_the_output_like_ar_greedy(setup, policy, max_new):
    model, prompt, G, heads = setup
    for kind in ("oracle", "mixed"):                         # with the oracle the cap falls inside accepted paths
        tokens, rounds, calls = speculative_decode(model, heads[kind], prompt, max_new, POLICIES[policy], ())
        assert tokens == G[:max_new]                         # = AR greedy with this cap (checked in the fixture)
        check_log(tokens, rounds, calls, POLICIES[policy], max_new)


def test_cap_inside_an_accepted_path(setup):
    model, prompt, G, heads = setup
    # 5 tokens with a chain of depth 2: base | 2 accepted + bonus | then only ONE more token is allowed
    tokens, rounds, calls = speculative_decode(model, heads["oracle"], prompt, 5, POLICIES["chain2"], ())
    assert tokens == G[:5] and calls == 3
    assert [(r["gamma"], r["K"]) for r in rounds] == [(2, 2), (1, 1)]     # depth capped by the remaining budget


@pytest.mark.parametrize("stop_at, last_round", [(9, (2, 2)),    # stop token arrives as a base (bonus) token
                                                 (8, (2, 2)),    # ... as an accepted token of head 2
                                                 (7, (1, 1))])   # ... of head 1: nothing is proposed below it
def test_stop_token_ends_the_output(setup, stop_at, last_round):
    model, prompt, G, heads = setup
    stop = G[stop_at]
    assert G.index(stop) == stop_at                          # its first occurrence
    tokens, rounds, calls = speculative_decode(model, heads["oracle"], prompt, N, POLICIES["chain2"], {stop})
    assert tokens == G[:stop_at + 1] == greedy_ar(model, prompt, N, {stop})[0]
    assert calls == 4 and (rounds[-1]["gamma"], rounds[-1]["K"]) == last_round
    # independent reference: Hugging Face generate with the same stop token
    out = model.generate(torch.tensor([prompt]), do_sample=False, max_new_tokens=N, eos_token_id=stop, pad_token_id=0)
    assert out[0, len(prompt):].tolist() == tokens
    for policy in POLICIES.values():
        for kind in ("oracle_rank3", "mixed", "mixed_rank2"):
            assert speculative_decode(model, heads[kind], prompt, N, policy, {stop})[0] == tokens


def test_first_token_is_a_stop_token(setup):
    model, prompt, G, heads = setup
    assert speculative_decode(model, heads["oracle"], prompt, N, POLICIES["chain2"], {G[0]}) == ([G[0]], [], 1)


def test_rejected_stop_token_does_not_end_the_output(setup):
    model, prompt, G, _ = setup
    stop = next(t for t in range(1000) if t not in G)        # a stop token the backbone never produces here
    tokens, rounds, calls = speculative_decode(model, ConstantHeads(stop), prompt, N, POLICIES["chain2"], {stop})
    assert tokens == G and calls == N
    assert all((r["gamma"], r["K"], r["nodes"]) == (1, 0, 1) for r in rounds)     # nothing proposed below the stop


@pytest.mark.parametrize("policy, depth", [("chain2", 2), ("chain3", 3)])
def test_oracle_chain_accepts_everything(setup, policy, depth):
    model, prompt, G, heads = setup
    for max_new in (N, 17, 6):
        tokens, rounds, calls = speculative_decode(model, heads["oracle"], prompt, max_new, POLICIES[policy], ())
        assert all(r["K"] == r["gamma"] for r in rounds) and rho(rounds) == 1.0
        assert all(r["gamma"] == depth for r in rounds[:-1])
        assert calls == 1 + math.ceil((max_new - 1) / (depth + 1))        # depth + 1 tokens per round after token 1


def test_rejection_rounds_keep_their_gamma(setup):
    model, prompt, G, heads = setup
    tokens, rounds, calls = speculative_decode(model, heads["never"], prompt, N, POLICIES["chain2"], ())
    assert calls == len(tokens) == N and rho(rounds) == 0.0
    assert [(r["gamma"], r["K"]) for r in rounds] == [(2, 0)] * (N - 2) + [(1, 0)]     # last round: one token left


def test_depth1_only_heads(setup):
    model, prompt, G, heads = setup
    tokens, rounds, calls = speculative_decode(model, heads["depth1_only"], prompt, N, POLICIES["chain2"], ())
    assert all(r["K"] == 1 for r in rounds) and calls == 1 + math.ceil((N - 1) / 2)
    assert rho(rounds) == pytest.approx(len(rounds) / sum(r["gamma"] for r in rounds))


def test_rounds_without_proposal_are_calls_but_add_nothing_to_gamma(setup):
    model, prompt, G, heads = setup
    gated = PolicyConfig(2, [1, 1], min_accept=[0.5, 0.5])
    tokens, rounds, calls = speculative_decode(model, heads["oracle"], prompt, N, gated, ())
    silent = [r for r in rounds if r["gamma"] == 0]
    assert tokens == G and 0 < len(silent) < len(rounds) and calls == 1 + len(rounds)
    assert all(r == dict(gamma=0, K=0, nodes=0, leaves=1, per_depth=[], q=[], ended_early=False) for r in silent)
    assert all(r["q"][-1] >= 0.5 for r in rounds if r["gamma"])          # every proposed depth passed the gate
    assert rho(rounds) == 1.0                                # the oracle is right whenever it does propose
    assert calls > speculative_decode(model, heads["oracle"], prompt, N, POLICIES["chain2"], ())[2]
    closed = PolicyConfig(2, [1, 1], min_accept=[2.0, 2.0])  # a gate that never opens: plain AR decoding
    tokens, rounds, calls = speculative_decode(model, heads["oracle"], prompt, N, closed, ())
    assert tokens == G and calls == N and all(r["gamma"] == 0 for r in rounds) and rho(rounds) == 0.0


def test_wide_tree_finds_what_a_chain_misses(setup):
    model, prompt, G, heads = setup
    chain = speculative_decode(model, heads["oracle_rank3"], prompt, N, POLICIES["chain2"], ())
    wide = speculative_decode(model, heads["oracle_rank3"], prompt, N, POLICIES["wide"], ())
    assert rho(chain[1]) == 0.0 and chain[2] == N            # the true token is never the first candidate
    assert rho(wide[1]) == 1.0 and wide[2] == 1 + math.ceil((N - 1) / 3)
    assert all(r["gamma"] == 2 and r["nodes"] == 12 and r["leaves"] == 9 for r in wide[1][:-1])    # 3 + 3 * 3 nodes
    # three levels: every head is asked once per path and must be given the tokens of exactly that path
    for kind, c_max, nodes in (("oracle_rank3", [3, 3, 3], 3 + 9 + 27), ("oracle_rank2", [3, 2, 2], 3 + 6 + 12)):
        deep = speculative_decode(model, heads[kind], prompt, N, PolicyConfig(3, c_max), ())
        assert deep[0] == G and rho(deep[1]) == 1.0 and deep[2] == 1 + math.ceil((N - 1) / 4)
        assert all(r["nodes"] == nodes for r in deep[1][:-1])
