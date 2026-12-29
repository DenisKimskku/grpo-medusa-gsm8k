"""The decode command: result file, round log, shards, resuming, agreement with AR, and the checks that stop a run
that could not be trusted (other backbone, other problem list, unusable AR file, wrong arguments)."""
import glob
import gzip
import json
import sys
from pathlib import Path

import pytest
import torch

from decoding_helpers import (QUESTIONS, SAMPLED, ScriptedHeads, ar_decode, greedy_ar, prompts, random_heads, sometimes,
                              tiny_backbone)
from grpo_medusa.common.modelio import load_tokenizer, weights_fingerprint
from grpo_medusa.common.prompt import decode_completion, special_ids
from grpo_medusa.common.results import read_results, score_completion, write_results
from grpo_medusa.common.rule import DecodingRule
from grpo_medusa.medusa import decode
from grpo_medusa.medusa.heads import save_heads
from grpo_medusa.medusa.policy import PolicyConfig

N = 20
CFG = PolicyConfig(2, [2, 2])
META = dict(system="medusa", model="tiny", policy="wide")


@pytest.fixture(scope="module")
def setup():
    model, tok = tiny_backbone(), load_tokenizer()
    problems = [dict(id=f"toy-{i}", index=i, question=q, gold=987654.0 + i) for i, q in enumerate(QUESTIONS)]
    reference = [greedy_ar(model, p, N, special_ids(tok).stop_ids) for p in prompts(3)]
    heads = ScriptedHeads([t for tokens, _ in reference for t in tokens], torch.cat([h for _, h in reference]),
                          right=sometimes())
    return model, tok, heads, problems, [tokens for tokens, _ in reference]


def run(setup, out, cfg=CFG, n_problems=3, **kwargs):
    model, tok, heads, problems, _ = setup
    return decode.run(model, tok, heads, cfg, problems[:n_problems], str(out), kwargs.pop("meta", META), True, N,
                      **kwargs)


def ar_file(setup, path, token_lists, n_problems=3, **meta):
    """An AR result file in the layout of grpo_medusa.eval.run_eval."""
    model, tok, heads, problems, _ = setup
    ids = special_ids(tok)
    rows = [dict(score_completion(p, t, False, decode_completion(tok, t), ids.think_close), tokens=t)
            for p, t in zip(problems[:n_problems], token_lists)]
    write_results(str(path), dict(system="ar", **meta), rows)
    return str(path)


def test_shards_resume_and_result_files(setup, tmp_path, monkeypatch):
    model, tok, heads, problems, reference = setup
    out = tmp_path / "run" / "val.json"
    assert run(setup, out, shard=(0, 2)) is None             # problems 0 and 2 decoded, 1 belongs to the other shard
    assert not out.exists() and len(glob.glob(str(out) + ".part*")) == 1
    summary = run(setup, out, shard=(1, 2))                  # the last shard to finish writes the result file

    result = read_results(str(out))
    rows = result["results"]
    assert [r["id"] for r in rows] == ["toy-0", "toy-1", "toy-2"] and result["meta"]["policy"] == "wide"
    assert [r["tokens"] for r in rows] == reference          # identical to AR greedy decoding
    with gzip.open(str(out) + ".rounds.jsonl.gz", "rt") as f:
        logs = [json.loads(line) for line in f]
    assert [x["id"] for x in logs] == ["toy-0", "toy-1", "toy-2"]
    for r, log, tokens in zip(rows, logs, reference):
        rounds = log["rounds"]
        assert r["n_tokens"] == len(tokens) == N and r["finished"] is False and r["correct"] is False
        assert r["response"] == decode_completion(tok, tokens)
        assert (r["rounds"], r["target_calls"]) == (len(rounds), 1 + len(rounds))
        assert r["accepted"] == sum(x["K"] for x in rounds) and r["proposed"] == sum(x["gamma"] for x in rounds)
        assert r["nodes"] == sum(x["nodes"] for x in rounds) and "round_log" not in r and r["seconds"] > 0

    assert summary == result["summary"] and summary["n"] == 3 and summary["mean_tokens"] == N
    assert (summary["accepted"], summary["proposed"]) == (sum(r["accepted"] for r in rows),
                                                          sum(r["proposed"] for r in rows))
    assert 0.0 < summary["rho"] == summary["accepted"] / summary["proposed"] < 1.0
    assert len(summary["rho_j"]) == 2 and summary["rounds"] == sum(r["rounds"] for r in rows)
    assert summary["N_Medusa"] == sum(r["target_calls"] for r in rows) < summary["T_Medusa"] == 3 * N
    assert (summary["N_AR"], summary["T_AR"], summary["ar_results"]) == (3 * N, 3 * N, None)
    assert summary["S_calls"] == pytest.approx(3 * N / summary["N_Medusa"]) and summary["S_calls"] > 1.0
    assert summary["mean_nodes_per_round"] == pytest.approx(sum(r["nodes"] for r in rows) / summary["rounds"])

    # starting again decodes nothing, whatever the shard layout: every problem is found in the part files
    monkeypatch.setattr(decode, "speculative_decode", lambda *a, **k: pytest.fail("decoded again"))
    assert run(setup, out)["rho"] == summary["rho"]
    monkeypatch.undo()

    # a run that was killed while writing its last line: only that problem is decoded again
    part = str(out) + ".part0of2.jsonl"
    with open(part) as f:
        text = f.read().rstrip("\n")
    with open(part, "w") as f:
        f.write(text[:-40])
    decoded = []
    original = decode.speculative_decode
    monkeypatch.setattr(decode, "speculative_decode", lambda *a, **k: decoded.append(1) or original(*a, **k))
    again = run(setup, out, shard=(0, 2))
    assert len(decoded) == 1 and {k: v for k, v in again.items() if k != "decode_seconds"} == {
        k: v for k, v in summary.items() if k != "decode_seconds"}

    # part files of a run with other settings are refused instead of being mixed into this one
    with pytest.raises(SystemExit):
        run(setup, out, meta=dict(META, policy="chain"))


def test_agreement_with_the_ar_run(setup, tmp_path):
    model, tok, heads, problems, reference = setup
    ar_tokens = [list(t) for t in reference]
    ar_tokens[1] = ar_tokens[1][:5] + [7] + ar_tokens[1][6:] + [8, 9]        # problem 1: differs from position 5 on
    summary = run(setup, tmp_path / "medusa.json", ar_results=ar_file(setup, tmp_path / "ar.json", ar_tokens))
    assert summary["ar_differing_problems"] == 1
    assert summary["ar_differences"] == [dict(id="toy-1", first_difference=5, n_tokens_ar=N + 2, n_tokens_medusa=N)]
    assert (summary["N_AR"], summary["T_AR"], summary["T_Medusa"]) == (3 * N + 2, 3 * N + 2, 3 * N)
    assert summary["S_calls"] == pytest.approx(1.0 / (summary["N_Medusa"] / (3 * N)))    # AR: one call per token


def test_an_unusable_ar_file_stops_the_run_before_decoding(setup, tmp_path, monkeypatch):
    reference = setup[4]
    monkeypatch.setattr(decode, "speculative_decode", lambda *a, **k: pytest.fail("decoding was started"))
    short = ar_file(setup, tmp_path / "short.json", reference, n_problems=2)             # problem toy-2 is not in it
    with pytest.raises(SystemExit, match="1 of 3 problems are missing"):
        run(setup, tmp_path / "a.json", ar_results=short)
    meta = dict(META, model_fingerprint="abc", thinking=True, max_new_tokens=N, decoding="greedy")
    for other in (dict(model_fingerprint="xyz"), dict(thinking=False), dict(max_new_tokens=N + 1),
                  dict(decoding="sample T=0.6 seed=0")):                     # not the same backbone / settings
        file = ar_file(setup, tmp_path / "other.json", reference, **other)
        with pytest.raises(SystemExit, match=f"settings that differ: ..{next(iter(other))}"):
            run(setup, tmp_path / "b.json", meta=meta, ar_results=file)
    assert glob.glob(str(tmp_path / "*.part*")) == []                                    # nothing was started
    monkeypatch.undo()
    same = ar_file(setup, tmp_path / "same.json", reference, model_fingerprint="abc", thinking=True,
                   dtype="float32")
    assert run(setup, tmp_path / "c.json", meta=meta, ar_results=same)["ar_differing_problems"] == 0


def test_another_problem_list_cannot_touch_a_finished_run(setup, tmp_path):
    out = tmp_path / "val.json"
    summary = run(setup, out)
    meta = read_results(str(out))["meta"]
    assert meta["n"] == 3 and len(meta["problem_ids_sha1"]) == 40 and summary["n"] == 3
    with pytest.raises(SystemExit, match="other settings"):                  # e.g. the same command with --limit 2
        run(setup, out, n_problems=2)
    assert len(read_results(str(out))["results"]) == 3                       # the full result is still there
    assert run(setup, out)["rho"] == summary["rho"]                          # and the full run still resumes


def test_warning_when_a_required_head_never_takes_part(setup, tmp_path, capsys):
    run(setup, tmp_path / "both.json")
    assert "WARNING" not in capsys.readouterr().out
    summary = run(setup, tmp_path / "gated.json", cfg=PolicyConfig(2, [2, 2], min_accept=[0.0, 2.0]))
    assert summary["rounds_using_depth"][1] == 0 and summary["rounds_using_depth"][0] > 0
    assert capsys.readouterr().out.strip() == ("WARNING: head 2 never participated: the assignment requires both "
                                               "required heads to participate")
    run(setup, tmp_path / "one.json", cfg=PolicyConfig(1, [2]))              # a policy that stops at depth 1
    assert "WARNING: head 2 never participated" in capsys.readouterr().out


def test_heads_must_belong_to_the_backbone(tmp_path):
    record = dict(caches=[dict(fingerprint="abc"), dict(fingerprint="abc")])           # written by grpo_medusa.medusa.train
    (tmp_path / "train_metrics.json").write_text(json.dumps(record))
    decode.check_heads_backbone(str(tmp_path), "abc")                        # trained on this backbone: fine
    with pytest.raises(SystemExit, match="trained on another backbone"):
        decode.check_heads_backbone(str(tmp_path), "xyz")
    with pytest.raises(SystemExit, match="train_metrics.json is missing"):
        decode.check_heads_backbone(str(tmp_path / "nowhere"), "abc")


@pytest.fixture
def command(setup, tmp_path, monkeypatch):
    """Everything `python -m grpo_medusa.medusa.decode` needs, on the tiny model: a protocol file, a heads folder as written
    by grpo_medusa.medusa.train, a policy file. Returns a function that runs the command with extra arguments."""
    model, tok, _, problems, _ = setup
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "eval_protocol.yaml").write_text(
        "toy: {thinking: true, decoding: greedy, max_new_tokens: 12, dtype: float32, batch_size: 20}\n"
        f"toys: {{thinking: true, decoding: sample, temperature: {SAMPLED.temperature}, top_k: {SAMPLED.top_k}, "
        f"top_p: {SAMPLED.top_p}, seeds: [{SAMPLED.seed}, 8], max_new_tokens: 10, dtype: float32, quantum: 4}}\n")
    heads_dir = tmp_path / "heads"
    save_heads(random_heads(model, "hydra"), str(heads_dir))
    record = dict(caches=[dict(fingerprint=weights_fingerprint(model))])
    (heads_dir / "train_metrics.json").write_text(json.dumps(record))
    (tmp_path / "policy.yaml").write_text("max_depth: 2\nc_max: [2, 2]\n")
    from grpo_medusa.common import data, protocol
    monkeypatch.setattr(protocol, "PROTOCOL_FILE", tmp_path / "configs" / "eval_protocol.yaml")
    monkeypatch.setattr(decode, "load_model", lambda path, dtype, device: model)
    monkeypatch.setattr(data, "get_problems", lambda subset, limit=None: problems[:limit] if limit else problems)

    def call(*extra, subset=("--subset", "val"), protocol="toy"):
        monkeypatch.setattr(sys, "argv", ["decode", "--model", "tiny", "--heads", str(heads_dir), "--policy",
                                          str(tmp_path / "policy.yaml"), "--protocol", protocol, "--out",
                                          str(tmp_path / "out.json"), *subset, *extra])
        decode.main()
    return call


def test_command_end_to_end(command, setup, tmp_path, capsys):
    command("--limit", "2")
    result = read_results(str(tmp_path / "out.json"))
    meta = result["meta"]
    assert meta["batch_size"] == 1                           # not the AR batch size of the protocol (20)
    assert (meta["n"], meta["subset"], meta["protocol"], meta["max_new_tokens"]) == (2, "val", "toy", 12)
    assert meta["model_fingerprint"] == weights_fingerprint(setup[0]) and len(meta["head_parameters"]) == 3
    assert meta["policy"]["c_max"] == [2, 2] and [r["n_tokens"] for r in result["results"]] == [12, 12]
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["T_Medusa"] == 24
    assert meta["decoding"] == "greedy" and "random_streams" not in meta
    for r, prompt in zip(result["results"], prompts(2)):     # the command's output is the AR greedy output
        assert r["tokens"] == greedy_ar(setup[0], prompt, 12)[0]


def test_command_with_a_sampled_rule_and_another_token_limit(command, setup, tmp_path):
    command("--limit", "2", "--max-new", "10", "--temperature", str(SAMPLED.temperature), "--top-k",
            str(SAMPLED.top_k), "--top-p", str(SAMPLED.top_p), "--seed", str(SAMPLED.seed))
    result = read_results(str(tmp_path / "out.json"))
    meta = result["meta"]                                    # stated as grpo_medusa.eval.run_eval states a sampled run
    assert (meta["decoding"], meta["random_streams"], meta["max_new_tokens"]) == (SAMPLED.describe(), "per problem", 10)
    for r, prompt in zip(result["results"], prompts(2)):     # the command's output is the sampled AR output
        assert r["tokens"] == ar_decode(setup[0], prompt, 10, rule=SAMPLED)[0] != greedy_ar(setup[0], prompt, 10)[0]


def test_command_under_a_sampled_protocol(command, setup, tmp_path):
    """A protocol line with `decoding: sample`: the rule comes from the line, the seed from --seed (default: its
    first seed). The meta block states the run, not the line (no seed list, no AR time slices)."""
    command("--limit", "2", protocol="toys")
    first = read_results(str(tmp_path / "out.json"))
    meta = first["meta"]
    assert (meta["decoding"], meta["random_streams"], meta["max_new_tokens"]) == (SAMPLED.describe(), "per problem", 10)
    assert meta["protocol"] == "toys" and meta["batch_size"] == 1 and not {"seeds", "quantum", "temperature"} & set(meta)
    for r, prompt in zip(first["results"], prompts(2)):
        assert r["tokens"] == ar_decode(setup[0], prompt, 10, rule=SAMPLED)[0]
    with pytest.raises(SystemExit, match="other settings"):  # another seed is another run: no mixing of part files
        command("--limit", "2", "--seed", "8", protocol="toys")
    for path in glob.glob(str(tmp_path / "out.json*")):
        Path(path).unlink()
    command("--limit", "2", "--seed", "8", protocol="toys")
    other = read_results(str(tmp_path / "out.json"))
    rule = DecodingRule(SAMPLED.temperature, SAMPLED.top_k, SAMPLED.top_p, 8)
    assert other["meta"]["decoding"] == rule.describe()
    for r, prompt in zip(other["results"], prompts(2)):
        assert r["tokens"] == ar_decode(setup[0], prompt, 10, rule=rule)[0]
    assert [r["tokens"] for r in other["results"]] != [r["tokens"] for r in first["results"]]


def test_command_refuses_heads_of_another_backbone(command, tmp_path):
    (tmp_path / "heads" / "train_metrics.json").write_text(json.dumps(dict(caches=[dict(fingerprint="other")])))
    with pytest.raises(SystemExit, match="trained on another backbone"):
        command()
    assert not (tmp_path / "out.json").exists()


@pytest.mark.parametrize("arguments, subset", [
    (("--limit", "0"), ("--subset", "val")),                 # 0 used to mean "all problems"
    ((), ()),                                                # neither --subset nor --indices-file
    ((), ("--subset", "val", "--indices-file", "x.json")),   # both
    ((), ("--subset", "test"))])                             # the test split without --final
def test_command_rejects_wrong_arguments(command, arguments, subset, tmp_path):
    with pytest.raises(SystemExit) as error:
        command(*arguments, subset=subset)
    assert error.value.code == 2 and not (tmp_path / "out.json").exists()
