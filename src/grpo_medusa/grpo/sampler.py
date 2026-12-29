"""Which training problems to roll out next.

GRPO learns only from groups whose G completions do not all get the same reward (an all-equal group has zero
advantage). If one completion of a problem is solved with probability p, its group is mixed with probability
1 - p^G - (1 - p)^G: near 0 for problems the model always or never solves, near 1 in between. We estimate p for
every problem from its own rollouts and sample problems in proportion to that probability, so that rollouts are
spent where they produce a gradient.
"""
import json

import numpy as np


def mixed_group_probability(p, group_size: int):
    """P(G independent completions are neither all solved nor all failed), each being solved with probability p."""
    return 1.0 - p ** group_size - (1.0 - p) ** group_size


class ProblemSampler:
    """mode "mixed": weight = mixed-group probability + floor;  mode "uniform": every problem equally likely (ablation).
    rephrased: optional {problem index: [{"question", "gold"}, ...]}; a picked problem is shown in one of these
    wordings with probability p_rephrased (its statistics are still those of the original problem).
    backward: optional second pool of the same form (grpo_medusa.data.metamath, backward questions: another unknown, another
    gold answer); with probability p_backward a picked problem is replaced by one of its backward questions. The
    pick says which pool it came from ("pool"); the trainer does not count backward groups in the problem's
    statistics, which describe the forward question."""

    def __init__(self, problems: list, group_size: int, mode: str = "mixed", prior=(1.0, 1.0), decay: float = 0.9,
                 floor: float = 0.05, rephrased: dict = None, p_rephrased: float = 0.0, backward: dict = None,
                 p_backward: float = 0.0):
        assert mode in ("mixed", "uniform"), mode
        self.problems, self.group_size, self.mode = problems, group_size, mode
        self.prior, self.decay, self.floor = prior, decay, floor
        self.rephrased = {int(k): v for k, v in (rephrased or {}).items()}
        self.p_rephrased = p_rephrased
        self.backward = {int(k): v for k, v in (backward or {}).items()}
        self.p_backward = p_backward
        assert p_rephrased + p_backward <= 1.0
        self.seen = np.zeros(len(problems))         # exponentially decayed number of rollouts of each problem ...
        self.solved = np.zeros(len(problems))       # ... and how many of them were solved (reward > 0)

    def load_outcomes(self, path: str) -> None:
        """Start from earlier outcomes: a JSON file {problem index: [n_seen, n_solved]}."""
        with open(path) as f:
            outcomes = json.load(f)
        for pos, problem in enumerate(self.problems):
            self.seen[pos], self.solved[pos] = outcomes.get(str(problem["index"]), (0.0, 0.0))

    def p_hat(self):
        """Posterior mean of the solve probability under a Beta(a, b) prior: (solved + a) / (seen + a + b).
        With no data this is a / (a + b); the prior also keeps the estimate away from exactly 0 or 1."""
        a, b = self.prior
        return (self.solved + a) / (self.seen + a + b)

    def weights(self):
        if self.mode == "uniform":
            return np.ones(len(self.problems))
        # The floor keeps every problem in play: an estimate that is wrong (or outdated, since the policy changes)
        # can only be corrected by visiting the problem again.
        return mixed_group_probability(self.p_hat(), self.group_size) + self.floor

    def sample(self, n: int, rng: np.random.Generator) -> list:
        """n different problems (sampling without replacement), each as a dict with the question text to use."""
        w = self.weights()
        picks = []
        for pos in rng.choice(len(w), size=n, replace=False, p=w / w.sum()):
            problem = self.problems[pos]
            pick = dict(pos=int(pos), index=problem["index"], variant=-1, question=problem["question"],
                        gold=problem["gold"], pool="original")                  # variant -1 = original wording
            variants = self.rephrased.get(problem["index"], [])
            if self.p_backward > 0:                         # one draw decides: backward question, rewording, original
                u, back = rng.random(), self.backward.get(problem["index"], [])
                if back and u < self.p_backward:
                    variants, pick["pool"] = back, "backward"
                elif variants and u < self.p_backward + self.p_rephrased:
                    pick["pool"] = "rephrased"
            elif variants and rng.random() < self.p_rephrased:      # (the draws of runs without a backward pool)
                pick["pool"] = "rephrased"
            if pick["pool"] != "original":
                pick["variant"] = int(rng.integers(len(variants)))
                chosen = variants[pick["variant"]]
                pick.update(question=chosen["question"], gold=float(chosen["gold"]))
            picks.append(pick)
        return picks

    def update(self, pos: int, n_seen: int, n_solved: int) -> None:
        """Record a new group of rollouts of problem `pos`. Earlier counts are multiplied by `decay` first: they
        were produced by an older policy and should fade."""
        self.seen[pos] = self.decay * self.seen[pos] + n_seen
        self.solved[pos] = self.decay * self.solved[pos] + n_solved

    def state_dict(self) -> dict:
        return dict(index=[p["index"] for p in self.problems], seen=self.seen.tolist(), solved=self.solved.tolist())

    def load_state_dict(self, state: dict) -> None:
        assert state["index"] == [p["index"] for p in self.problems], "checkpoint is for a different problem list"
        self.seen, self.solved = np.array(state["seen"]), np.array(state["solved"])
