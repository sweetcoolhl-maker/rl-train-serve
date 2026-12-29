"""One prompt, one rollout group and a fresh GRPO optimizer for local teaching."""

import math
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

LAB = Path(__file__).resolve().parents[1] / "llm-lab"
if str(LAB) not in sys.path:
    sys.path.insert(0, str(LAB))

from lab.task import LABELS, render, reply, reward, verify_id

TEMPERATURE = 1.0
MAX_NEW = 9
STEPS = 2
LR = 1.3e-5
BETA = 0.025
EPS = 0.2


def _probabilities(model, codec, prompt):
    """Joint probabilities of the four canonical token sequences including EOS.

    Teacher forcing uses the complete vocabulary at each position. There is no
    rescaling across answers, so these probabilities need not sum to one.
    """
    import mlx.core as mx
    from lab.mlx_engine import pack_segments, token_logps

    answers = [codec.encode(reply(label)) + [codec.eos] for label in LABELS]
    batch = pack_segments([codec.encode(prompt)] * len(answers), answers)
    logp = token_logps(model, batch, TEMPERATURE)
    probs = mx.exp(logp.sum(axis=1)).tolist()
    if not all(math.isfinite(p) and 0 <= p <= 1 for p in probs):
        raise FloatingPointError("答案概率异常，停止本轮采样")
    return dict(zip(LABELS, probs, strict=True))


def sample(adapter: Path, world: dict, count: int, seed: int) -> dict:
    """Draw independent completions without filtering duplicates or resampling."""
    from lab.mlx_engine import Codec, generate, model_from

    if type(count) is not int or count < 2:
        raise ValueError("组内比较至少需要两份采样")
    prompt = render(world)
    codec = Codec()
    model = model_from(Path(adapter))
    draws = generate(model, codec, [prompt] * count, MAX_NEW, TEMPERATURE, seed)
    return {
        "prompt": prompt,
        "draws": draws,
        "probabilities": _probabilities(model, codec, prompt),
    }


def score(world: dict, draws: list) -> dict:
    """Only an exact, correctly terminated JSON answer earns one point."""
    return {
        "gold": verify_id(world),
        "rewards": [reward(world, d["text"], d["ended"]) for d in draws],
    }


def relative(rewards: list) -> dict:
    import numpy as np
    from lab.train import advantages

    if len(rewards) < 2 or any(r not in (0, 1) for r in rewards):
        raise ValueError("本轮需要至少两条 0 或 1 的奖励")
    values = np.asarray([rewards], dtype=np.float32)
    return {
        "mean": float(values.mean()),
        "std": float(values.std()),
        "advantages": advantages(values).ravel().tolist(),
    }


def _validate(codec, draws):
    """The text scored by the verifier must describe the tokens being trained."""
    vocab = codec.tok.get_vocab_size()
    for d in draws:
        tokens = d["token_ids"]
        lp = d["logp"]
        if (
            not 1 <= len(tokens) <= MAX_NEW
            or any(type(t) is not int or not 0 <= t < vocab for t in tokens)
            or len(tokens) != len(lp)
            or any(not math.isfinite(p) or p > 0 for p in lp)
            or codec.eos in tokens[:-1]
            or d["ended"] is not (tokens[-1] == codec.eos)
            or (not d["ended"] and len(tokens) != MAX_NEW)
            or codec.decode(tokens[:-1] if d["ended"] else tokens) != d["text"]
        ):
            raise ValueError("采样的文本、词元、终止标记或概率不一致，请重新采样")


def update(adapter: Path, world: dict, draws: list, dest: Path) -> dict:
    """Train only the adapter, retaining the original rollout's per-token logp."""
    import mlx.core as mx
    import mlx.optimizers as optim
    import numpy as np
    from lab.mlx_engine import (
        Codec,
        grpo_loss,
        model_from,
        pack_segments,
        token_logps,
        trainable,
    )
    from mlx import nn

    started = perf_counter()
    adapter, dest = Path(adapter), Path(dest)
    if dest.exists():
        raise ValueError("本轮输出目录已存在，请勿覆盖已有模型")
    stats = relative(score(world, draws)["rewards"])
    if stats["std"] == 0:
        raise ValueError("本组奖励相同，缺少组内比较信号。请换一组采样再训练")
    codec = Codec()
    _validate(codec, draws)
    batch = pack_segments(
        [codec.encode(render(world))] * len(draws), [d["token_ids"] for d in draws]
    )
    old = np.zeros(batch[2].shape, np.float32)
    for i, d in enumerate(draws):
        old[i, : len(d["logp"])] = d["logp"]
    model = model_from(adapter)
    params = trainable(model)
    if not params or any(not k.endswith(("lora_a", "lora_b")) for k in params):
        raise ValueError("只允许更新 LoRA 参数")
    n_params = sum(p.size for p in params.values())

    # Evaluate once before mutating the policy. The reference stays frozen
    # throughout both updates and therefore needs no second model in memory.
    reference = mx.stop_gradient(token_logps(model, batch, TEMPERATURE))
    mx.eval(reference)
    adv = mx.array(stats["advantages"], dtype=mx.float32).reshape(-1, 1)
    args = (batch, mx.array(old), reference, adv, EPS, BETA, TEMPERATURE)
    model.train()
    optimizer = optim.AdamW(learning_rate=LR, weight_decay=0.01)
    loss_grad = nn.value_and_grad(model, grpo_loss)
    losses, grad_norms = [], []
    for _ in range(STEPS):
        (loss, _metrics), grads = loss_grad(model, *args)
        grads, norm = optim.clip_grad_norm(grads, 1.0)
        optimizer.update(model, grads)
        mx.eval(model.trainable_parameters(), optimizer.state, loss, norm)
        if not math.isfinite(loss.item()) or not math.isfinite(norm.item()):
            raise FloatingPointError("训练损失或梯度异常，已放弃本轮更新")
        losses.append(loss.item())
        grad_norms.append(norm.item())

    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        staging = Path(tmp)
        shutil.copyfile(
            adapter / "adapter_config.json", staging / "adapter_config.json"
        )
        mx.save_safetensors(str(staging / "adapters.safetensors"), trainable(model))
        staging.rename(dest)
    return {
        "steps": STEPS,
        "trainable": n_params,
        "lr": LR,
        "losses": losses,
        "grad_norms": grad_norms,
        "temperature": TEMPERATURE,
        "beta": BETA,
        "eps": EPS,
        "train_seconds": perf_counter() - started,
    }
