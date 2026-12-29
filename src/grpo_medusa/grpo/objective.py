"""The GRPO objective (Shao et al. 2024, "DeepSeekMath", sec. 4.1): reward, group-relative advantage, token
log-probabilities, and the clipped surrogate loss with a KL penalty towards the original model.

Setting: a problem q is answered G times by the current policy (a "group"); o_i is the i-th completion, r_i its reward.
The policy is the temperature-tau distribution pi(a | s) = softmax(logits / tau) over the whole vocabulary: rollouts
sample from it, and every log-probability below is taken under the same tau.
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from grpo_medusa.common.answer import extract_answer, is_correct

ADV_EPS = 1e-6      # keeps the division by a group's standard deviation finite


def answer_reward(text: str, gold: float, finished: bool, reward_other_format: float = 0.8) -> tuple:
    """Reward of one completion -> (reward, strict).
      1.0                  finished, correct, and the answer is given as "#### <number>" (the form the prompt asks for)
      reward_other_format  finished and correct, but the parser needed a fallback rule (\\boxed{..} or the last number)
      0.0                  wrong, no answer, reasoning block never closed, or cut off by max_new_tokens
    `strict` tells whether the "####" form was used at all; it is only logged."""
    parsed = extract_answer(text)
    if not (finished and is_correct(parsed.value, gold)):
        return 0.0, parsed.strict
    return (1.0 if parsed.strict else reward_other_format), parsed.strict


def group_advantages(rewards: torch.Tensor, adv_norm: str) -> tuple:
    """rewards [n_groups, G] -> (advantages [n_groups, G], mixed [n_groups]).

    The group mean is the baseline: A_i = r_i - mean(r) asks whether completion i was better than the policy's average
    attempt at the same problem.
      "std"   GRPO (DeepSeekMath): A_i = (r_i - mean) / (std + eps), so every group has unit-variance advantages
      "mean"  Dr. GRPO (Liu et al. 2025): A_i = r_i - mean. Dividing by the std gives very easy and very hard problems
              (small std) the largest weight, which that paper identifies as a bias.
    A group whose rewards are all equal carries no signal: `mixed` is False and the trainer drops it. Its advantage is
    set to exactly 0: the float32 mean of eight 0.8s is 6e-8 away from 0.8, and 6e-8 / (std + eps) would be 0.06.
    """
    assert adv_norm in ("std", "mean"), adv_norm
    adv = rewards - rewards.mean(dim=1, keepdim=True)
    if adv_norm == "std":
        adv = adv / (rewards.std(dim=1, keepdim=True, correction=0) + ADV_EPS)      # correction=0: the 1/G formula
    mixed = rewards.max(dim=1).values > rewards.min(dim=1).values
    return adv * mixed[:, None], mixed


def pack_microbatches(lengths: list, max_tokens: int) -> list:
    """Split sequence indices into micro-batches whose padded size (rows x longest row) stays within max_tokens.
    Sorting by length puts sequences of similar length together, so little of the budget is spent on padding.
    A sequence longer than the budget gets a micro-batch of its own."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])      # longest first; ties keep their order
    batches = [[order[0]]]
    for i in order[1:]:
        if (len(batches[-1]) + 1) * lengths[batches[-1][0]] > max_tokens:   # row 0 is the longest of its micro-batch
            batches.append([])
        batches[-1].append(i)
    return batches


@dataclass
class MicroBatch:
    """Sequences (prompt + completion) that go through the model together. N = number of generated tokens in them."""
    input_ids: torch.Tensor         # [rows, width] prompt + generated tokens, padded on the right
    rows: torch.Tensor              # [N] row of every generated token ...
    cols: torch.Tensor              # [N] ... and the position whose hidden state predicts it (its own position - 1)
    targets: torch.Tensor           # [N] the generated token ids
    adv: torch.Tensor               # [N] advantage of the sequence the token belongs to
    weight: torch.Tensor            # [N] weight of the token's loss in the total loss (see build_microbatches)
    logp_old: torch.Tensor = None   # [N] log-probs under the policy that produced the rollout; None = single update
    logp_ref: torch.Tensor = None   # [N] log-probs under the reference (original) model; stays None when beta = 0


def build_microbatches(sequences: list, n_rollouts: int, n_rollout_tokens: int, max_tokens: int, length_norm: str,
                       pad_id: int, device) -> list:
    """sequences [(prompt ids, generated ids, advantage)] -> list of MicroBatch on `device`.

    `sequences` are the kept rollouts (those of mixed groups); n_rollouts and n_rollout_tokens count ALL rollouts of
    the iteration and their generated tokens, kept or dropped.
    Padding is on the right: attention is causal, so real tokens never see the padding and no mask is needed.
    The weights turn the per-token losses L_it into one number, a mean over all rollouts of the iteration:
      "sequence"  mean over the tokens of a sequence, then over sequences (original GRPO):  w = 1 / (n_rollouts |o_i|)
      "token"     one mean over all generated tokens (as in DAPO, Yu et al. 2025):          w = 1 / n_rollout_tokens
    A dropped rollout has zero advantage: it adds nothing to the sum but counts in the mean, so an iteration with one
    mixed group gives a proportionally smaller gradient than one with eight. The KL term is evaluated on the kept
    sequences only (with the same weights).
    Under "sequence" a token of a long completion counts less than a token of a short one. Dr. GRPO (Liu et al. 2025)
    shows that this 1/|o_i| favours short correct and long wrong completions; "token" has no per-sequence factor.
    """
    assert length_norm in ("sequence", "token"), length_norm
    lengths = [len(prompt) + len(gen) for prompt, gen, _ in sequences]
    batches = []
    for members in pack_microbatches(lengths, max_tokens):
        input_ids = torch.full((len(members), lengths[members[0]]), pad_id)
        rows, cols, targets, adv, weight = [], [], [], [], []
        for row, i in enumerate(members):
            prompt, gen, a = sequences[i]
            input_ids[row, :lengths[i]] = torch.tensor(prompt + gen)
            rows += [row] * len(gen)
            cols += range(len(prompt) - 1, lengths[i] - 1)      # the hidden state at position t predicts token t + 1
            targets += gen
            adv += [a] * len(gen)
            weight += [1 / n_rollout_tokens if length_norm == "token" else 1 / (n_rollouts * len(gen))] * len(gen)
        batches.append(MicroBatch(input_ids.to(device),
                                  *(torch.tensor(x, device=device) for x in (rows, cols, targets, adv, weight))))
    return batches


def gather_hidden(model, mb: MicroBatch) -> torch.Tensor:
    """Run the transformer body once and return the final hidden states that predict the generated tokens: [N, H].
    bfloat16 autocast when the base model is bfloat16 (GPU), plain float32 otherwise (CPU). Logits are not computed
    here: for a whole micro-batch they would take rows x width x 151,936 numbers."""
    with torch.autocast(mb.input_ids.device.type, dtype=torch.bfloat16, enabled=model.dtype == torch.bfloat16):
        hidden = model.model(input_ids=mb.input_ids, use_cache=False).last_hidden_state
    return hidden[mb.rows, mb.cols]


def chunk_logprobs(model, hidden: torch.Tensor, targets: torch.Tensor, temperature: float) -> torch.Tensor:
    """log pi(target | context) for a chunk of positions: log_softmax(logits / tau) at the target id, in float32.
    (Cross-entropy with reduction="none" is exactly -log softmax(.)[target].)"""
    logits = model.lm_head(hidden).float() / temperature
    return -F.cross_entropy(logits, targets, reduction="none")


@torch.no_grad()
def token_logprobs(model, mb: MicroBatch, temperature: float, chunk: int) -> torch.Tensor:
    """Log-probs [N] of the generated tokens of a micro-batch under the model as it is now, without gradients.
    Used for the reference policy (LoRA switched off) and, with several updates per rollout, for the old policy."""
    hidden = gather_hidden(model, mb)
    return torch.cat([chunk_logprobs(model, hidden[s:s + chunk], mb.targets[s:s + chunk], temperature)
                      for s in range(0, len(mb.targets), chunk)])


def grpo_token_loss(logp_new, logp_old, logp_ref, adv, clip_eps: float, beta: float) -> tuple:
    """Per-token GRPO loss (DeepSeekMath eq. 3, sign flipped because we minimise):

        L = - min(rho * A, clip(rho, 1 - eps, 1 + eps) * A) + beta * KL
        rho = pi_new / pi_old = exp(logp_new - logp_old)

    Clipping: once the ratio has left [1 - eps, 1 + eps] in the direction the advantage asks for (A > 0 and
    rho > 1 + eps, or A < 0 and rho < 1 - eps) the minimum is the clipped, constant branch and the gradient is zero:
    one rollout may not move the policy arbitrarily far. Ratios that moved the wrong way are never clipped.
    KL = exp(d) - d - 1 with d = logp_ref - logp_new (DeepSeekMath eq. 4). For a token sampled from pi_new its
    expectation is sum(pi_ref) - 1 + KL(pi_new || pi_ref) = KL(pi_new || pi_ref): an unbiased, non-negative estimate
    that needs only the two log-probs of the sampled token. Its gradient on the sampled tokens is (1 - pi_ref/pi_new)
    * grad log pi_new, whose expectation under pi_new is the gradient of the reverse divergence KL(pi_ref || pi_new)
    (as in the usual GRPO implementations). Both divergences are zero exactly at pi_new = pi_ref, so the term still
    pulls the policy back towards the reference.

    Inputs are [n] tensors; logp_ref is None when beta = 0. Returns the loss [n] and a detached [4, n] record:
    policy-gradient term, KL term, ratio, 1.0 where the clipped branch is the active one."""
    ratio = torch.exp(logp_new - logp_old)
    unclipped, clipped = ratio * adv, ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv
    pg = -torch.minimum(unclipped, clipped)
    if logp_ref is None:
        kl = torch.zeros_like(pg)
    else:
        d = logp_ref - logp_new
        kl = torch.expm1(d) - d             # exp(d) - d - 1; expm1 keeps it accurate when d is small
    return pg + beta * kl, torch.stack([pg, kl, ratio, (clipped < unclipped).float()]).detach()


def accumulate_gradients(model, mb: MicroBatch, temperature: float, clip_eps: float, beta: float, chunk: int):
    """Add the gradient of this micro-batch's share of the loss, sum_t weight_t * L_t, to the LoRA parameters' .grad.

    Logits for all N tokens at once would need N x 151,936 floats, so the backward pass is done in two stages:
      1. run the body once (with gradient checkpointing: layer activations are recomputed in backward, not stored);
      2. cut the graph at the gathered hidden states (`leaf`); one chunk of positions at a time, compute logits,
         log-probs and loss and back-propagate to `leaf` only. leaf.grad accumulates d loss / d hidden and the
         chunk's logits are freed before the next chunk;
      3. back-propagate leaf.grad through the body once (chain rule); this reaches the LoRA matrices.
    The gradient is the same as that of a single backward pass. Returns the [4, N] record of grpo_token_loss."""
    model.train()       # transformers checkpoints the layers in training mode only (Qwen3 has no dropout to switch on)
    hidden = gather_hidden(model, mb)
    model.eval()        # generation needs eval mode: checkpointed layers would drop its KV cache
    leaf = hidden.detach().requires_grad_(True)
    records = []
    for s in range(0, len(mb.targets), chunk):
        part = slice(s, s + chunk)
        logp = chunk_logprobs(model, leaf[part], mb.targets[part], temperature)
        # Single update per rollout: the old policy is the current one, its log-probs are these (detached), ratio = 1.
        old = logp.detach() if mb.logp_old is None else mb.logp_old[part]
        ref = None if mb.logp_ref is None else mb.logp_ref[part]
        loss, record = grpo_token_loss(logp, old, ref, mb.adv[part], clip_eps, beta)
        (loss * mb.weight[part]).sum().backward()
        records.append(record)
    hidden.backward(leaf.grad)
    return torch.cat(records, dim=1)
