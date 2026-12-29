"""Fast batched generation for Qwen3: GRPO rollouts and every evaluation use this loop instead of model.generate.

    tokens, finished, stats = generate(model, prompts, max_new=2048, greedy=True, batch_size=24,
                                       stop_ids=ids.stop_ids, pad_id=ids.pad_id)       # ids = special_ids(tok)

Thinking-mode answers are about 1,000 tokens long, so nearly all the time goes into single-token decode steps on a
long key/value cache. The loop computes what the Hugging Face (HF) modules compute, without the copies and the
per-call overhead around them:

1. Cohorts with eviction. Prompts are processed in cohorts of up to `batch_size` left-padded rows. A row that
   produced a stop token (or max_new tokens) leaves the batch at once, so time and memory follow the rows that are
   still running; model.generate keeps feeding finished rows until the longest one ends. Rows of a batch never
   interact (each row attends only to its own columns), so removing a row cannot change the others. Cohorts are not
   refilled: the cache is one rectangle per layer, a newcomer would have to be padded to the width of the oldest row.
2. Slab cache (SlabCache). HF's DynamicCache appends the new keys/values with torch.cat, which copies the whole cache
   of every layer at every step. Here each layer owns one pre-allocated tensor; the new column is written in place
   and attention reads a view. Same numbers, stored once.
3. Copy-free grouped-query attention. Qwen3 has more query heads than key/value heads (0.6B: 16 and 8). In a padded
   batch HF materialises the keys and values once per query head (repeat_kv), another full copy per layer and step.
   We reshape the queries to [rows, kv_heads, group, head_dim] instead and let matmul broadcast over the group:
   every query head is multiplied with exactly the keys it would get from repeat_kv.
4. Lean decode step (LeanDecoder). The single-token forward pass written directly on the weight tensors, with HF's
   operations in HF's order (RMSNorm in float32, q/k norm per head, RoPE, softmax in float32, SwiGLU) but without
   module, kwargs and mask-building overhead. LoRA wrappers around the projections are honoured through a hook
   (_projection): the step adds the low-rank update itself, unmerged, as the wrapper's forward() does.
5. Sampling on the GPU, one host synchronisation per step (to ask whether any row finished).
6. Time slices (optional, `quantum`). A cohort has to run until its longest row ends, so with answers of 300 to
   8,000 tokens most steps serve one or two rows (measured: 4.4 rows per step in cohorts of 20). With a quantum the
   cohort stops after that many steps; rows still running are put back and continued later in a cohort of rows of
   similar length (the shortest sequences are scheduled first). Continuing costs one HF forward pass over prompt +
   tokens so far. Cohorts then stay nearly full and the rectangle per layer is as wide as its rows need: the number
   of rows per step is limited by cache memory (`token_budget`).
   Measured (GRPO checkpoint, 600 validation problems, sampled, cap 8,192, quantum 256, 7 GiB): float32 cohorts of
   20 run to the end 109,689 steps (4.7 rows per step), 1,829 s; float32 with slices 52,530 steps (10.3 rows),
   1,562 s; bfloat16 with unmerged LoRA and slices 25,245 steps (23.3 rows), 954 s. A step with more rows on longer
   caches costs more (30-38 ms against 17 ms) and every slice pays for its prefill, so the time shrinks less than
   the number of steps. Greedy outputs, and sampled outputs with (7), were token-identical with and without slices
   on 40 problems (26,000 tokens each).
7. One random stream per prompt (optional, `row_streams`). Token t of a prompt is drawn by inverting the cumulative
   distribution at a uniform number that depends only on (seed, prompt, t). A sampled answer is then a function of
   the prompt, like a greedy one: it does not depend on the batch size, the other prompts or the time slices
   (up to the rounding noise described below).

Measured on an RTX 3070 with Qwen3-0.6B and thinking-mode GSM8K prompts (scripts/check_fastgen.py; GiB = peak
allocated memory; ranges = repeated runs while other jobs used the CPU):
  bfloat16, temperature 0.8, 1,536 new tokens, the same 48 prompts: model.generate 200-212 tok/s (24 rows, 5.8 GiB);
    this loop 640-715 tok/s (24 rows, 2.9 GiB) and 1,290-1,351 tok/s (48 rows, 4.0 GiB);
    300 prompts: 1,511 tok/s in cohorts of 60 (5.1 GiB), 1,739 tok/s in cohorts of 75 (5.9 GiB).
  float32, greedy, 2,048 new tokens, cohorts of 24: 486-604 tok/s (5.6 GiB).
  bfloat16 with LoRA of rank 64 on every projection, temperature 0.8, one cohort of 64: 1,243-1,396 tok/s.
A step costs 13-17 ms with one row and 19-26 ms with a full cohort (about 1,200 small GPU kernels in float32, 1,400
in bfloat16, 400 more with LoRA), so throughput grows with the rows per step; the batch size is limited by the
memory of the cache.

Is it the same computation? The prompt is run once through the unmodified HF model (prefill), so the first token
always comes from HF. After that the decode step applies HF's operations to the same weights; only the attention
kernel rounds differently (HF calls torch's scaled_dot_product_attention, the step evaluates
softmax(q k^T / sqrt(d) + mask) v explicitly). In float32 the logits (up to 42 in size) differ from a plain HF
forward by at most 1.1e-4, as much as two HF batchings of the same row differ (0.9e-4), and greedy output was
token-identical to model.generate on 32 prompts / 15,189 tokens. A token can differ only where the two best logits
are closer than that noise, and for the same reason when the batch size changes (batch 22 against 24: one such
position in 96 answers / 95,000 tokens, gap 3e-5). In bfloat16 logits are accurate to about 0.5 only: the best
token differs at ~0.5% of the positions, between this loop and HF as well as between two batch sizes of HF.

Memory. One cached token costs 2 * layers * kv_heads * head_dim numbers (Qwen3-0.6B: 57,344, i.e. 115 kB in bfloat16
and 229 kB in float32). The slabs change shape every CHUNK steps, which PyTorch's default GPU allocator handles badly:
start the process with PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (it must be set before the first CUDA
allocation). The same run then reserved 5.7 instead of 7.4 GiB and was 20% faster. A cohort that does not fit raises
torch.OutOfMemoryError, is split in two and run again; suggest_batch_size() helps to avoid that.
"""
import gc
import hashlib
import math
import struct
import time

import torch
import torch.nn.functional as F
from transformers import DynamicCache

CHUNK = 32   # spare cache columns allocated at a time; every CHUNK steps the slabs are re-packed to the active rows
PREFILL_BYTES = 2 ** 30   # bound on the attention entries (rows * heads * block * width) of one prefill forward pass
PREFILL_MIN_BLOCK = 256   # ... but never fewer columns per pass than this


def _projection(linear, dtype):
    """(W^T, LoRA update or None) of one bias-free linear layer: what _project() needs to apply it to a 2-D input.
    A plain nn.Linear gives (weight^T, None). A wrapper has to expose exactly one of two hooks (asserted: without
    a hook the step would silently decode with the base weight, with both it would apply the update twice):
      lora_factors() -> (A [r, in], B [out, r], scale) or None while the update is switched off. The step then
        computes x W^T + scale * (x A^T) B^T like the wrapper's forward(), with A and B cast to the model dtype.
        The update is not merged into W: bfloat16 weights sit on a coarse grid, W + scale * B A would be rounded
        back onto it and lose every entry of the update below half a grid step (measured on Qwen3 weights: an
        update of relative size 1e-3 keeps a cosine of 0.67 with what was intended, one of 1e-4 only 0.23).
      effective_weight() -> the matrix to use instead of W, already in the model dtype."""
    merged, low_rank = hasattr(linear, "effective_weight"), hasattr(linear, "lora_factors")
    assert getattr(linear, "bias", None) is None                 # Qwen3 projections have none
    assert isinstance(linear, torch.nn.Linear) or merged != low_rank
    weight = linear.effective_weight() if merged else linear.weight
    factors = linear.lora_factors() if low_rank else None
    if factors is None:
        return weight.t(), None
    a, b, scale = factors
    return weight.t(), (a.to(dtype).t(), b.to(dtype).t(), scale)


def _project(x, weight_t, lora):
    """x W^T (what nn.Linear computes for 2-D input), plus the LoRA update scale * (x A^T) B^T if there is one."""
    y = x @ weight_t
    return y if lora is None else torch.addmm(y, x @ lora[0], lora[1], alpha=lora[2])


def _rms_norm(x, gain, eps):
    """Qwen3RMSNorm: x / sqrt(mean(x^2) + eps) over the last dimension, computed in float32 (bfloat16 has too few
    digits for the mean of squares), cast back to the model dtype, then multiplied by the learned gain."""
    return F.rms_norm(x.float(), x.shape[-1:], None, eps).to(x.dtype) * gain


class SlabCache:
    """Key/value cache that is written in place. Per layer one K and one V tensor ("slab") of shape
    [rows, kv_heads, capacity, head_dim]; the first `rows` rows are the active ones, column c holds token c of the
    left-padded sequence. Nothing is copied when a token is appended."""

    def __init__(self, prefill, chunk):
        """prefill: the DynamicCache that HF filled during the prompt forward pass. Its tensors become the first
        slabs (capacity == prompt width); the first grow() moves them into slabs with spare columns."""
        self.K, self.V = [layer.keys for layer in prefill.layers], [layer.values for layer in prefill.layers]
        self.rows, self.cap, self.chunk = self.K[0].shape[0], self.K[0].shape[2], chunk

    def grow(self, cur):
        """Re-allocate every slab as [active rows, kv_heads, cur + chunk, head_dim] and copy the `cur` filled columns.
        This both makes room for the next `chunk` tokens and returns the memory of rows evicted since the last call.
        One slab is replaced at a time, so the old and the new cache never exist side by side (28 layers: 56 slabs)."""
        self.cap = cur + self.chunk
        for slabs in (self.K, self.V):
            for i, old in enumerate(slabs):
                new = old.new_empty(self.rows, old.shape[1], self.cap, old.shape[3])
                new[:, :, :cur] = old[:self.rows, :, :cur]
                slabs[i] = new

    def write(self, layer, cur, k, v):
        """Store the keys/values [rows, kv_heads, head_dim] of the token in column `cur`; return views of columns
        0..cur of the active rows (what this token attends to, itself included)."""
        K, V = self.K[layer], self.V[layer]
        K[:self.rows, :, cur], V[:self.rows, :, cur] = k, v
        return K[:self.rows, :, :cur + 1], V[:self.rows, :, :cur + 1]

    def move_rows(self, dst, src, cur, rows):
        """Eviction: copy the active rows `src` from the tail into the slots `dst` of finished rows, after which the
        first `rows` rows are exactly the active ones. Only len(dst) rows move, the rest of the cache is untouched."""
        for slab in self.K + self.V:
            slab[dst, :, :cur] = slab[src, :, :cur]
        self.rows = rows


class LeanDecoder:
    """Single-token forward pass of Qwen3 on the raw weight tensors (see module docstring, point 4).

    Whatever the hooks of LoRA wrappers return (casts of the factors, merged weights) is held only by this object:
    build one per generate() call (the weights change with every optimizer step); it is freed when dropped."""

    @torch.no_grad()
    def __init__(self, model):
        core, cfg = model.model, model.config
        assert cfg.hidden_act == "silu" and not core.has_sliding_layers and core.rotary_emb.attention_scaling == 1.0
        self.dtype, self.eps = model.dtype, cfg.rms_norm_eps
        self.H, self.Hkv, self.D = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        self.embed, self.final_gain = core.embed_tokens.weight, core.norm.weight
        dt = self.dtype
        self.head = _projection(model.lm_head, dt)
        self.inv_freq = core.rotary_emb.inv_freq.float()                 # [D/2] RoPE frequencies
        self.layers = []
        for layer in core.layers:
            a, m = layer.self_attn, layer.mlp
            # q_norm and k_norm are RMSNorms over head_dim; stacking their gains lets one call normalise all heads
            qk_gain = torch.cat([a.q_norm.weight.expand(self.H, -1), a.k_norm.weight.expand(self.Hkv, -1)])
            self.layers.append((layer.input_layernorm.weight, _projection(a.q_proj, dt), _projection(a.k_proj, dt),
                                _projection(a.v_proj, dt), qk_gain, _projection(a.o_proj, dt),
                                layer.post_attention_layernorm.weight, _projection(m.gate_proj, dt),
                                _projection(m.up_proj, dt), _projection(m.down_proj, dt)))

    @torch.no_grad()
    def step(self, tok, pos, mask, cache, cur):
        """Next-token logits [B, vocab] for the B active rows.

        tok [B]: the token each row just produced; it occupies column `cur` of the cache.
        pos [B]: its position inside the row's own sequence (column minus left padding) -> RoPE angle.
        mask [B, 1, 1, cur + 1]: 0 for real columns, -inf for left padding (exp(-inf) = 0: padding gets no weight).
        """
        B, H, Hkv, D, dt, eps = tok.shape[0], self.H, self.Hkv, self.D, self.dtype, self.eps
        x = F.embedding(tok, self.embed)                                         # [B, hidden]
        angle = pos.float()[:, None] * self.inv_freq                             # [B, D/2], float32 as in HF
        cos = torch.cat((angle.cos(), angle.cos()), -1).to(dt)[:, None]          # [B, 1, D]
        # HF: v * cos + rotate_half(v) * sin with rotate_half(v) = cat(-v2, v1). v.roll(D/2) = cat(v2, v1), so the
        # minus sign is moved into the sine: cat(-v2, v1) * cat(s, s) == cat(v2, v1) * cat(-s, s).
        sin = torch.cat((-angle.sin(), angle.sin()), -1).to(dt)[:, None]
        for i, (g_in, q_proj, k_proj, v_proj, g_qk, o_proj, g_post, gate, up, down) in enumerate(self.layers):
            h = _rms_norm(x, g_in, eps)                                          # input_layernorm
            qk = torch.cat((_project(h, *q_proj), _project(h, *k_proj)), -1)     # all query heads, then all key heads
            qk = _rms_norm(qk.view(B, H + Hkv, D), g_qk, eps)                    # q_norm / k_norm, head by head
            qk = qk * cos + qk.roll(D // 2, -1) * sin                            # RoPE on queries and keys
            K, V = cache.write(i, cur, qk[:, H:], _project(h, *v_proj).view(B, Hkv, D))     # views [B, Hkv, cur+1, D]
            q = qk[:, :H].reshape(B, Hkv, H // Hkv, D)                           # query head j reads kv head j // group
            # mask + (q k^T) / sqrt(D) in one float32 operation. The mask is 0 or -inf, so the result equals
            # "scale, then add the mask" (the formula of HF's eager attention) bit for bit.
            score = torch.add(mask, torch.matmul(q, K.transpose(2, 3)), alpha=D ** -0.5)    # [B, Hkv, group, cur + 1]
            attn = torch.matmul(torch.softmax(score, -1).to(dt), V)              # [B, Hkv, group, D]
            x = x + _project(attn.reshape(B, H * D), *o_proj)                    # residual connection
            h = _rms_norm(x, g_post, eps)                                        # post_attention_layernorm
            x = x + _project(F.silu(_project(h, *gate)) * _project(h, *up), *down)          # SwiGLU MLP, residual
        return _project(_rms_norm(x, self.final_gain, eps), *self.head)          # final norm, LM head


def _sample(logits, greedy, temperature, top_k, top_p, rng):
    """Next token per row [B]. greedy: argmax. Otherwise a draw from softmax(logits / temperature) over the full
    vocabulary; top_k / top_p (off by default) truncate it in HF's order: top-k first, then nucleus."""
    if greedy:
        return logits.argmax(-1)
    probs = torch.softmax(logits.float() / temperature, -1)
    if probs.device.type == "cpu":
        # torch.multinomial on the CPU draws float32 exponentials that are occasionally the smallest float, and such a
        # draw wins whatever its probability (measured: 0.4% of draws returned a near-zero-probability token).
        # float64 probabilities avoid it; CUDA uses another sampler and is not affected.
        probs = probs.double()
    if top_k > 0 or top_p < 1.0:
        probs, order = torch.sort(probs, -1, descending=True)
        if top_k > 0:
            probs[:, top_k:] = 0.0
            probs = probs / probs.sum(-1, keepdim=True)
        if top_p < 1.0:                              # keep the smallest prefix whose probability mass reaches top_p
            probs = probs.masked_fill(probs.cumsum(-1) - probs >= top_p, 0.0)
        return order.gather(1, torch.multinomial(probs, 1, generator=rng)).squeeze(1)
    return torch.multinomial(probs, 1, generator=rng).squeeze(1)


def _sample_inverse(logits, temperature, top_k, top_p, u):
    """Next token per row [B] by inverting the cumulative distribution at u [B] (float64 in [0, 1)): the same
    distribution as _sample (temperature, then top-k, then nucleus), with the randomness supplied by the caller.
    Tokens are ordered by decreasing probability; row b gets the first token whose cumulative mass exceeds u[b]."""
    k = top_k if top_k > 0 else logits.shape[-1]
    values, order = torch.topk(logits.float() / temperature, k, dim=-1)      # sorted, most likely first
    probs = torch.softmax(values.double(), -1)                               # renormalised over the top k
    if top_p < 1.0:                                  # keep the smallest prefix whose probability mass reaches top_p
        probs = probs.masked_fill(probs.cumsum(-1) - probs >= top_p, 0.0)
    cdf = probs.cumsum(-1)
    idx = (cdf <= u[:, None] * cdf[:, -1:]).sum(-1)
    idx = torch.minimum(idx, (probs > 0).sum(-1) - 1)                        # rounding at the upper end of the cdf
    return order.gather(1, idx[:, None]).squeeze(1)


def _row_uniforms(prompts, seed, max_new):
    """[len(prompts), max_new] float64 in [0, 1): entry [i, t] decides generated token t of prompt i. Row i comes
    from a generator seeded with a hash of (seed, token ids of prompt i): it is the same in every call that contains
    this prompt, whatever the other prompts are."""
    assert len({tuple(p) for p in prompts}) == len(prompts), "row_streams: equal prompts would get equal answers"
    table = torch.empty(len(prompts), max_new, dtype=torch.float64)
    for i, p in enumerate(prompts):
        digest = hashlib.blake2b(struct.pack(f"<{len(p) + 1}q", seed, *p), digest_size=8).digest()
        rng = torch.Generator().manual_seed(int.from_bytes(digest, "little") >> 1)
        table[i] = torch.rand(max_new, generator=rng, dtype=torch.float64)
    return table


def _prefill(model, ids, real, pos):
    """Forward pass of the stock HF model over the left-padded prompts -> (logits after the last column [rows, vocab],
    the DynamicCache it filled). Only the last position goes through the output layer. Wide inputs (resumed rows:
    prompt + tokens so far) are fed in blocks of columns, each attending to the cache of the blocks before it: the
    same computation, with attention matrices of rows * heads * block * width entries instead of width squared."""
    rows, width = ids.shape
    cfg = model.config
    block = max(PREFILL_MIN_BLOCK, PREFILL_BYTES // (rows * cfg.num_attention_heads * width * model.dtype.itemsize))
    cache = DynamicCache(config=cfg)
    for a in range(0, width, block):
        b = min(width, a + block)
        hidden = model.model(input_ids=ids[:, a:b], attention_mask=real[:, :b].long(), position_ids=pos[:, a:b],
                             past_key_values=cache, use_cache=True).last_hidden_state
    return model.lm_head(hidden[:, -1]), cache


def _run_cohort(model, decoder, prompts, rid, max_new, draw, stop, pad_id, out, n_out, finished, stats,
                n_gen0=None, quantum=None):
    """Generate for one cohort. rid[r] is the index of row r in the caller's prompt list; results are written to
    out[rid] (tokens), n_out[rid] (how many) and finished[rid] (stop token seen).
    Resumed rows: n_gen0[r] tokens of row r exist already and are the tail of prompts[r]. With `quantum` the cohort
    stops after that many tokens per row; rows still running then keep finished = False and n_out < max_new."""
    dev = model.device
    nb, width = len(prompts), max(len(p) for p in prompts)
    n_gen = torch.tensor(n_gen0 if n_gen0 is not None else [0] * nb, dtype=torch.long, device=dev)
    steps = max_new - int(n_gen.min())                           # tokens the row with the fewest so far may still get
    steps = steps if quantum is None else min(steps, quantum)
    ids = torch.full((nb, width), pad_id, dtype=torch.long)
    for r, p in enumerate(prompts):
        ids[r, width - len(p):] = torch.tensor(p)                # left padding: the last column is a real token
    start = torch.tensor([width - len(p) for p in prompts], device=dev)          # first real column of each row
    cols = torch.arange(width + steps, device=dev)
    real = cols >= start[:, None]                                # [nb, width + steps]
    mask = torch.zeros(real.shape, device=dev).masked_fill_(~real, float("-inf"))[:, None, None, :]
    # Prefill with the stock HF model. Positions count real tokens only, as generate() derives them from the mask.
    logits, cache = _prefill(model, ids.to(dev), real[:, :width], (cols[:width] - start[:, None]).clamp(min=0))
    if decoder is not None:
        cache = SlabCache(cache, CHUNK)
    rid = torch.tensor(rid, device=dev)
    cur = width                                                  # cache column of the token sampled next
    for step in range(steps):
        tok = draw(logits, rid, n_gen)                           # n_gen: index of the token each row gets now
        out[rid, n_gen] = tok
        n_gen += 1
        hit_stop = (tok[:, None] == stop).any(1)
        done = hit_stop | (n_gen >= max_new)
        if done.any():                                           # the only GPU -> CPU synchronisation of a step
            n_out[rid[done]], finished[rid[done]] = n_gen[done], hit_stop[done]
            keep = ~done
            nb = int(keep.sum())
            if nb == 0:
                return
            # Compact: finished rows among the first nb slots are overwritten by active rows from behind slot nb
            # (there are equally many of both). idx[i] = old row that becomes row i.
            dst, src = done[:nb].nonzero().squeeze(1), keep[nb:].nonzero().squeeze(1) + nb
            idx = torch.arange(nb, device=dev)
            idx[dst] = src
            rid, n_gen, start, mask, tok = (t[idx] for t in (rid, n_gen, start, mask, tok))
            if decoder is not None:
                cache.move_rows(dst, src, cur, nb)
            else:
                cache.batch_select_indices(idx)
        if step == steps - 1:                                    # the quantum is used up: the rest is resumed later
            n_out[rid] = n_gen
            return
        if decoder is not None:
            if cur == cache.cap:
                cache.grow(cur)
            logits = decoder.step(tok, cur - start, mask[..., :cur + 1], cache, cur)
        else:                                                    # reference path: HF modules and HF cache
            logits = model.lm_head(model.model(input_ids=tok[:, None], position_ids=(cur - start)[:, None],
                                               attention_mask=(mask[:, 0, 0, :cur + 1] == 0).long(),
                                               past_key_values=cache, use_cache=True).last_hidden_state[:, -1])
        cur += 1
        stats["steps"] += 1
        stats["row_steps"] += nb


def kv_bytes_per_token(model) -> int:
    """Bytes one cached token takes: keys and values of every layer, 2 * layers * kv_heads * head_dim numbers."""
    cfg = model.config
    return 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * cfg.head_dim * model.dtype.itemsize


def suggest_batch_size(model, max_new, prompt_len, free_bytes, thinking=True):
    """Cohort size expected to fit into `free_bytes` of GPU memory (what is left once the model, and with LoRA the
    merged weight copies of the lean decoder, are loaded). A heuristic: generate() still splits a too large cohort.

    One cached token costs 2 * layers * kv_heads * head_dim numbers. Finished rows are evicted, so the cache is
    largest long before the last step. Measured on GSM8K with the original Qwen3-0.6B, per initial row of a cohort:
      thinking (median answer ~800 tokens, 18% still running at 2,048): the peak is prompt_len + ~450 tokens on
        average and prompt_len + ~600 for the heaviest 5% of 24-row cohorts, for every max_new >= 1024;
      non-thinking (mean answer ~195 tokens): prompt_len + ~130 tokens.
    We budget prompt_len + min(max_new, 600 or 300) tokens per row and keep 20% of the memory for everything else:
    vocabulary-sized logits for every row, and blocks the allocator cannot reuse while the slabs are re-packed
    (reserved memory peaked 7-16% above allocated memory).
    """
    token_bytes = kv_bytes_per_token(model)
    row_tokens = prompt_len + min(max_new, 600 if thinking else 300)
    return max(1, int(0.8 * free_bytes / (token_bytes * row_tokens)))


@torch.inference_mode()
def generate(model, prompts, max_new, *, greedy=False, temperature=1.0, top_k=0, top_p=1.0, batch_size=64, seed=0,
             stop_ids, pad_id, lean=True, row_streams=False, quantum=None, token_budget=None, on_complete=None):
    """Generate one completion per prompt.

    prompts: list of token-id lists (chat-templated). Returns (tokens, finished, stats):
      tokens[i]   generated ids of prompt i, including the stop token if one was produced (at most max_new ids)
      finished[i] True iff a stop token was produced within max_new tokens
      stats       wall_sec, n_tokens, tok_per_s, steps, mean_rows, oom_retries, cohorts, peak_mem_gib
                  (torch.cuda.max_memory_reserved: the peak since the caller last reset that counter)
    greedy=False samples from softmax(logits / temperature) over the full vocabulary unless top_k / top_p are set;
    model.generation_config is never read. lean=False decodes through model.model(...) with HF's own cache (slow;
    reference for tests). The model must be in eval mode (in training mode HF's gradient checkpointing drops the cache).

    The output is a deterministic function of (model, prompts, batch_size, seed): pass a new seed for every sampled
    call. Another batch size puts rows into other cohorts; that changes rounding (module docstring) and the order in
    which the random numbers are consumed.

    Out of memory: the cohort is split in two and both halves start again from their prompts. Every row is redone,
    also the ones that had finished, so sampled outputs are not biased towards short completions. In greedy mode the
    halves give exactly what a run with these smaller cohorts gives.

    row_streams=True (sampling only, prompts must be distinct): one random stream per prompt, see the module
    docstring (7). The answer to a prompt then does not depend on batch_size, quantum or the other prompts, except
    where rounding moves a cumulative probability across the uniform number (as rare as a flipped greedy near-tie).
    quantum=N: time slices, see the module docstring (6). Cohorts hold at most batch_size rows and, if token_budget
    is given, at most token_budget cache columns: rows * (longest prompt + tokens so far + quantum). A cohort that
    runs out of memory is split and its slice repeated from where its rows were. A cohort that holds every row
    still running gets a longer slice (as long as the budget allows): there is nobody to make room for.
    on_complete: called after every cohort with {prompt index: generated ids} of the prompts whose answer became
    final in it (each prompt exactly once), so that a long run can report progress.
    """
    assert max_new >= 1 and (greedy or temperature > 0) and all(len(p) > 0 for p in prompts)
    dev, n = model.device, len(prompts)
    out = torch.full((n, max_new), pad_id, dtype=torch.long, device=dev)
    n_out = torch.zeros(n, dtype=torch.long, device=dev)
    finished = torch.zeros(n, dtype=torch.bool, device=dev)
    stop = torch.tensor(list(stop_ids), dtype=torch.long, device=dev)
    rng = torch.Generator(device=dev).manual_seed(seed)
    decoder = LeanDecoder(model) if lean else None
    assert quantum is None or quantum >= 1
    if row_streams and not greedy:
        uniform = _row_uniforms(prompts, seed, max_new).to(dev)

        def draw(logits, rid, n_gen):
            return _sample_inverse(logits, temperature, top_k, top_p, uniform[rid, n_gen])
    else:
        def draw(logits, rid, n_gen):
            return _sample(logits, greedy, temperature, top_k, top_p, rng)

    stats = dict(steps=0, row_steps=0, oom_retries=0, cohorts=[])
    count = [0] * n                                              # tokens generated so far per prompt
    if quantum is None:
        # ceil(n / batch_size) cohorts of nearly equal size: as many cohorts (hence steps) as full ones plus a small
        # remainder would need, but fewer rows, i.e. less memory, in each.
        size = math.ceil(n / math.ceil(n / batch_size)) if n else 1
        todo, waiting = [list(range(i, min(n, i + size))) for i in range(0, n, size)][::-1], []    # stack of cohorts
    else:
        todo, waiting = [], list(range(n))                       # cohorts are formed from the waiting rows as we go
    t0 = time.time()
    stretch = True                                               # see below; switched off after an OOM
    while todo or waiting:
        slice_len = quantum
        if todo:
            rows = todo.pop()
        else:
            # The shortest sequences first: rows of one cohort have similar widths, so little of the rectangle is
            # padding, and it takes as many of them as fit into the token budget.
            waiting.sort(key=lambda i: (len(prompts[i]) + count[i], i))
            k = 1
            while k < min(len(waiting), batch_size) and (token_budget is None or (k + 1) * (
                    len(prompts[waiting[k]]) + count[waiting[k]] + quantum) <= token_budget):
                k += 1
            rows, waiting = waiting[:k], waiting[k:]
            if not waiting and stretch:
                # Nobody is waiting for a place in a cohort, so stopping after `quantum` steps would only cost a
                # prefill: the slice gets as long as the memory allows (the last, longest rows run to their end).
                widest = len(prompts[rows[-1]]) + count[rows[-1]]
                slice_len = max_new if token_budget is None else max(quantum, token_budget // k - widest)
        index = torch.tensor(rows, device=dev)
        before = [count[i] for i in rows]
        cohort = [prompts[i] for i in rows]
        if any(before):                                          # resumed rows: prompt + the tokens they have so far
            cohort = [p + done[:c] for p, done, c in zip(cohort, out[index].tolist(), before)]
        t1, s1 = time.time(), stats["steps"]
        try:
            _run_cohort(model, decoder, cohort, rows, max_new, draw, stop, pad_id, out, n_out, finished, stats,
                        before, slice_len)
            oom = False
        except torch.OutOfMemoryError:
            oom = True
        if oom:   # handled outside the except block: there the traceback would still hold the cohort's tensors
            if len(rows) == 1:
                raise RuntimeError("fastgen: a single row does not fit in GPU memory")
            del cohort
            gc.collect()
            torch.cuda.empty_cache()
            n_out[index], finished[index] = torch.tensor(before, device=dev), False     # forget the failed slice
            todo += [rows[len(rows) // 2:], rows[:len(rows) // 2]]
            stats["oom_retries"] += 1
            stretch = False                                      # the budget was too optimistic: plain slices only
            continue
        stats["cohorts"].append(dict(rows=len(rows), steps=stats["steps"] - s1, sec=round(time.time() - t1, 2)))
        final = []
        for i, c, stopped in zip(rows, n_out[index].tolist(), finished[index].tolist()):
            count[i] = c
            if quantum is not None and not stopped and c < max_new:
                waiting.append(i)                                # resumed in a later slice
            else:
                final.append(i)
        if on_complete is not None and final:
            on_complete({i: ids[:count[i]] for i, ids in zip(final, out[torch.tensor(final, device=dev)].tolist())})
    lengths, tokens = n_out.tolist(), out.tolist()               # .tolist() also waits for the GPU to finish
    tokens = [tokens[i][:lengths[i]] for i in range(n)]
    wall = time.time() - t0
    stats.update(wall_sec=wall, n_tokens=sum(lengths), tok_per_s=sum(lengths) / wall,
                 mean_rows=stats.pop("row_steps") / max(stats["steps"], 1),
                 peak_mem_gib=torch.cuda.max_memory_reserved(dev) / 2 ** 30 if dev.type == "cuda" else None)
    return tokens, finished.tolist(), stats
