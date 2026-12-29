"""MLX-LM handles Qwen3, LoRA and KV caches. These few functions expose the training math."""

import math
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten
from mlx_lm.models.cache import BatchKVCache
from mlx_lm.tuner.utils import linear_to_lora_layers, load_adapters
from mlx_lm.utils import load_model
from tokenizers import Tokenizer

from .io_util import BASE, read
from .metrics import record, summarize

# Keep unused Metal buffers bounded on a shared laptop.
mx.set_cache_limit(192 * 1024**2)


class Codec:
    def __init__(self, path=BASE):
        self.tok = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.eos = read(path / "config.json")["eos_token_id"]

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=False)


def model_from(adapter=None, new=None, path=BASE):
    model, args = load_model(Path(path), trust_remote_code=False)
    if args["model_type"] != "qwen3" or not args["tie_word_embeddings"]:
        raise ValueError("本实验要求 Qwen3 且输入输出嵌入共享")
    model.freeze()
    if adapter is not None:
        load_adapters(model, adapter)
    elif new is not None:
        linear_to_lora_layers(model, new["num_layers"], new["lora_parameters"])
    model.eval()
    mx.eval(model.parameters())
    return model


def trainable(model):
    return dict(tree_flatten(model.trainable_parameters()))


def pack_segments(xs, ys, pad=0):
    """Right padding never enters an earlier position's causal attention.
    For token y[t], project h[len(x)-1+t]. Only real answer tokens contribute."""
    if not xs or len(xs) != len(ys) or not all(xs) or not all(ys):
        raise ValueError("empty or unmatched prompt/completion")
    width = max(len(x) + len(y) - 1 for x, y in zip(xs, ys))
    ywidth = max(map(len, ys))
    buf = np.full((len(xs), width), pad, dtype=np.int32)
    pos = np.zeros((len(xs), ywidth), dtype=np.int32)
    labels = np.full_like(pos, pad)
    real = np.zeros_like(pos, dtype=np.float32)
    for i, (x, y) in enumerate(zip(xs, ys)):
        buf[i, : len(x) + len(y) - 1] = x + y[:-1]
        labels[i, : len(y)] = y
        pos[i, : len(y)] = np.arange(len(x) - 1, len(x) + len(y) - 1)
        real[i, : len(y)] = 1
    return tuple(mx.array(a) for a in (buf, pos, labels, real))


def token_logps(model, batch, temperature=1.0):
    buf, positions, labels, mask = batch
    hidden = model.model(buf)
    chosen = hidden[mx.arange(buf.shape[0])[:, None], positions]
    logits = model.model.embed_tokens.as_linear(chosen).astype(mx.float32)
    if temperature != 1:
        logits = logits / temperature
    return -nn.losses.cross_entropy(logits, labels) * mask


def lm_loss(model, batch):
    lp = token_logps(model, batch)
    n = batch[3].sum()
    return -lp.sum() / n, {"tokens": n}


def dpo_loss(model, batch, ref_sums, beta):
    """Positive examples precede matched negative examples. Reference = frozen SFT."""
    sums = token_logps(model, batch).sum(axis=1)
    chosen, rejected = mx.split(sums - ref_sums, 2)
    margin = beta * (chosen - rejected)
    return mx.logaddexp(0.0, -margin).mean(), {
        "tokens": batch[3].sum(),
        "preference_margin": margin.mean(),
        "pref_win": (margin > 0).astype(mx.float32).mean(),
    }


def grpo_loss(model, batch, old_lp, ref_lp, adv, eps, beta, temperature):
    """Token-level PPO clip, group-standardized outcome advantage and sampled KL.
    Normalize over real tokens in each completion first, then average completions."""
    mask = batch[3]
    lp = token_logps(model, batch, temperature=temperature)
    ratio = mx.exp(lp - old_lp)
    surrogate = mx.minimum(ratio * adv, mx.clip(ratio, 1 - eps, 1 + eps) * adv)
    delta = ref_lp - lp
    kl = mx.exp(delta) - delta - 1
    loss = (((beta * kl - surrogate) * mask).sum(1) / mask.sum(1)).mean()
    return loss, {
        "tokens": mask.sum(),
        "kl": (kl * mask).sum() / mask.sum(),
        "clip_fraction": ((mx.abs(ratio - 1) > eps) * mask).sum() / mask.sum(),
        "ratio_mean": (ratio * mask).sum() / mask.sum(),
    }


def generate(model, codec, prompts, limit=9, temperature=0.0, seed=0):
    """No JSON grammar, forced prefix, top-k or label filter. Record exact sampled logp."""
    if temperature < 0 or limit <= 0:
        raise ValueError("temperature/limit")
    inputs = [codec.encode(x) for x in prompts]
    pad = [max(map(len, inputs)) - len(x) for x in inputs]
    x = mx.array([[codec.eos] * p + t for p, t in zip(pad, inputs)])
    cache = [BatchKVCache(pad) for _ in model.layers]
    ids, logps = [[] for _ in inputs], [[] for _ in inputs]
    ended = [False] * len(inputs)
    keys = mx.random.split(mx.random.key(seed), limit)
    for t in range(limit):
        h = model.model(x, cache=cache)[:, -1, :]
        logits = model.model.embed_tokens.as_linear(h).astype(mx.float32)
        if temperature:
            logits = logits / temperature
            tok = mx.random.categorical(logits, key=keys[t])
        else:
            tok = mx.argmax(logits, axis=-1)
        lp = -nn.losses.cross_entropy(logits, tok)
        mx.eval(tok, lp)
        for i, (token, score) in enumerate(zip(tok.tolist(), lp.tolist())):
            if not ended[i]:
                ids[i].append(token)
                logps[i].append(score)
                ended[i] = token == codec.eos
        if all(ended):
            break
        x = tok[:, None]
    return [
        dict(text=codec.decode(ts[:-1] if end else ts), ended=end, token_ids=ts, logp=ps)
        for ts, ps, end in zip(ids, logps, ended)
    ]


def evaluate(model, codec, examples, cfg):
    result = []
    model.eval()
    for i in range(0, len(examples), cfg["eval_batch"]):
        chunk = examples[i : i + cfg["eval_batch"]]
        outputs = generate(model, codec, [x["prompt"] for x in chunk], cfg["max_new"])
        for item, sample in zip(chunk, outputs):
            result.append(record(item, sample["text"], sample["ended"]))
    return summarize(result), result


def validation_nll(model, codec, texts, batch_size=4):
    """Nats per next token, excluding first token and EOS, no cross-document context."""
    total = count = 0
    model.eval()
    for i in range(0, len(texts), batch_size):
        ids = [codec.encode(r["text"]) for r in texts[i : i + batch_size]]
        batch = pack_segments([t[:1] for t in ids], [t[1:] for t in ids])
        total -= token_logps(model, batch).sum().item()
        count += sum(len(t) - 1 for t in ids)
    return {"nll": total / count, "tokens": count, "ppl": math.exp(total / count)}
