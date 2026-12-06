"""The decode command below its argument parsing: result file, round log, shards, resuming, agreement with AR."""
import glob
import gzip
import json

import pytest
import torch

from decoding_helpers import QUESTIONS, ScriptedHeads, greedy_ar, prompts, sometimes, tiny_backbone
from p2.common.modelio import load_tokenizer
from p2.common.prompt import decode_completion, special_ids
from p2.common.results import read_results, score_completion, write_results
from p2.medusa import decode
from p2.medusa.policy import PolicyConfig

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


def run(setup, out, **kwargs):
    model, tok, heads, problems, _ = setup
    return decode.run(model, tok, heads, CFG, problems, str(out), kwargs.pop("meta", META), True, N, **kwargs)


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
    ids = special_ids(tok)
    ar_tokens = [list(t) for t in reference]
    ar_tokens[1] = ar_tokens[1][:5] + [7] + ar_tokens[1][6:] + [8, 9]        # problem 1: differs from position 5 on
    rows = [dict(score_completion(p, t, False, decode_completion(tok, t), ids.think_close), tokens=t)
            for p, t in zip(problems, ar_tokens)]
    write_results(str(tmp_path / "ar.json"), dict(system="ar"), rows)
    summary = run(setup, tmp_path / "medusa.json", ar_results=str(tmp_path / "ar.json"))
    assert summary["ar_differing_problems"] == 1
    assert summary["ar_differences"] == [dict(id="toy-1", first_difference=5, n_tokens_ar=N + 2, n_tokens_medusa=N)]
    assert (summary["N_AR"], summary["T_AR"], summary["T_Medusa"]) == (3 * N + 2, 3 * N + 2, 3 * N)
    assert summary["S_calls"] == pytest.approx(1.0 / (summary["N_Medusa"] / (3 * N)))    # AR: one call per token
