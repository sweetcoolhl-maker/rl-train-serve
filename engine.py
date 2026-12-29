"""Offline, single-job MLX engine. Importing this module does not import MLX."""

import math
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from engine_data import BATCH, LAB, STEPS, check_data, prepare

# isort: split
# engine_data adds the sibling lab to sys.path for direct imports outside worker.py.
from lab.io_util import REV, digest, read, rows, save_rows, sha, write
from lab.task import parse, render, reply, verify_id

__all__ = ["evaluate", "predict", "prepare", "train"]
TRAIN_LR = 1e-4
MAX_NEW = 9
EVAL_BATCH = 12
CHECKPOINT_INTERVAL = 8
ADAPTER_FILES = ("adapters.safetensors", "adapter_config.json")


def _v1():
    from lab.train import best_dir

    return best_dir(LAB / "runs" / "first", "dpo_slow")


def _decode(sample):
    return parse(sample["text"]) if sample["ended"] else None


def predict(adapter, world):
    """Generate without filtering or correction. Gold is used only for scoring."""
    from lab.mlx_engine import Codec, generate, model_from

    prompt = render(world)
    model = model_from(_v1() if adapter is None else Path(adapter))
    (sample,) = generate(model, Codec(), [prompt], limit=MAX_NEW)
    return {
        "raw": sample["text"],
        "prediction": _decode(sample),
        "gold": verify_id(world),
        "eos": sample["ended"],
        "prompt": prompt,
    }


def evaluate(run, notify):
    """Compare two fresh loads on the exact same sealed cases."""
    from lab.mlx_engine import Codec, generate, model_from

    run = Path(run)
    data_digest = check_data(run)
    cases = []
    for split in ("new", "old"):
        for case in rows(run / "data" / f"{split}.jsonl"):
            if case["gold"] != verify_id(case["world"]) or case["prompt"] != render(case["world"]):
                raise ValueError("验收题面与规则不一致")
            cases.append({**case, "split": split})
    codec = Codec()
    for version, key, adapter in [("V1", "before", _v1()), ("V2", "after", run / "adapter")]:
        notify({"message": f"加载 {version}，准备独立验收"})
        model = model_from(adapter)
        for i in range(0, len(cases), EVAL_BATCH):
            group = cases[i : i + EVAL_BATCH]
            samples = generate(model, codec, [r["prompt"] for r in group], limit=MAX_NEW)
            for case, sample in zip(group, samples, strict=True):
                case[key] = _decode(sample)
                case[f"{key}_raw"] = sample["text"]
                case[f"{key}_eos"] = sample["ended"]
            notify({"message": f"{version} 已自由生成 {i + len(group)} / {len(cases)} 题"})
        del model
    return {"rows": cases, "digest": data_digest}


def _checkpoint(folder, model, optimizer, config, history, fingerprint):
    """Make a new checkpoint visible only after model, Adam moments and logs are complete."""
    from lab.train import save_state

    dest = folder / f"step-{len(history):05d}"
    with TemporaryDirectory(dir=folder) as tmp:
        tmp = Path(tmp)
        save_state(tmp, model, optimizer, config)
        save_rows(tmp / "history.jsonl", history)
        files = {file.name: sha(file) for file in tmp.iterdir()}
        write(tmp / "checkpoint.json", {"step": len(history), "run": fingerprint, "files": files})
        tmp.rename(dest)
    return dest


def _finish(run, last, history, budget, data_digest, n_params, resumed):
    """Expose the final LoRA only. Never select a checkpoint with gate labels."""
    adapter = run / "adapter"
    if not adapter.exists():
        with TemporaryDirectory(dir=run) as tmp:
            for name in ADAPTER_FILES:
                shutil.copyfile(last / name, Path(tmp) / name)
            Path(tmp).rename(adapter)
    if any(sha(adapter / f) != sha(last / f) for f in ADAPTER_FILES):
        raise ValueError("候选模型与最后的训练检查点不一致")
    save_rows(run / "history.jsonl", history)
    return {
        "steps": len(history),
        "train_seconds": sum(x["seconds"] for x in history),
        "trainable": n_params,
        "budget": budget,
        "batch": BATCH,
        "lr": TRAIN_LR,
        "samples": len(history) * BATCH,
        "digest": data_digest,
        "resumed_from": resumed,
        "first_loss": history[0]["loss"],
        "last_loss": history[-1]["loss"],
        "losses": [h["loss"] for h in history],
        "peak_gb": max(h["peak_gb"] for h in history),
    }


def train(run, budget, notify):
    """Continue V1 LoRA with supervised answers and EOS, excluding prompt tokens."""
    if budget not in STEPS:
        raise ValueError("未知训练预算")
    import mlx.core as mx
    import mlx.optimizers as optim
    from lab.mlx_engine import Codec, lm_loss, model_from, pack_segments, trainable
    from lab.train import ckpt_steps, lr_for, restore_optimizer
    from mlx import nn

    run = Path(run)
    parent = _v1()
    config = read(parent / "adapter_config.json")
    data_digest = check_data(run)
    spec = {"steps": STEPS[budget], "batch": BATCH, "lr": TRAIN_LR}
    fingerprint = digest([REV, sha(parent / ADAPTER_FILES[0]), config, spec, data_digest])
    data = rows(run / "data" / "train.jsonl")
    if len(data) != STEPS["normal"] * BATCH:
        raise ValueError("训练数据数量不符")

    folder = run / "checkpoints"
    folder.mkdir(exist_ok=True)
    previous = ckpt_steps(folder, fingerprint)
    last = previous[-1][0] if previous else None
    history = rows(last / "history.jsonl") if last else []
    resumed = len(history)
    if previous and (previous[-1][1]["step"] != resumed or resumed > spec["steps"]):
        raise ValueError("检查点与训练日志步数不一致")

    codec = Codec()
    model = model_from(last or parent)
    params = trainable(model)
    if not params or not all(k.endswith(("lora_a", "lora_b")) for k in params):
        raise ValueError("只允许更新 LoRA 参数")
    n_params = sum(x.size for x in params.values())
    del params
    optimizer = optim.AdamW(learning_rate=TRAIN_LR, weight_decay=0.01)
    if last:
        restore_optimizer(last, optimizer)
    loss_grad = nn.value_and_grad(model, lm_loss)
    model.train()

    for step in range(resumed + 1, spec["steps"] + 1):
        started = perf_counter()
        group = data[(step - 1) * BATCH : step * BATCH]
        batch = pack_segments(
            [codec.encode(x["prompt"]) for x in group],
            [codec.encode(reply(x["gold"])) + [codec.eos] for x in group],
        )
        lr = lr_for(spec, step)
        optimizer.learning_rate = lr
        (loss, extra), grads = loss_grad(model, batch)
        grads, norm = optim.clip_grad_norm(grads, 1.0)
        optimizer.update(model, grads)
        mx.eval(model.trainable_parameters(), optimizer.state, loss, norm, extra)
        if not math.isfinite(loss.item()) or not math.isfinite(norm.item()):
            raise FloatingPointError(f"第 {step} 步的损失或梯度不是有限值，停止训练")
        event = {
            "step": step,
            "total": spec["steps"],
            "loss": loss.item(),
            "lr": lr,
            "grad_norm": norm.item(),
            "tokens": int(extra["tokens"].item()),
            "seconds": perf_counter() - started,
            "peak_gb": mx.get_peak_memory() / 1e9,
        }
        history.append(event)
        if step % CHECKPOINT_INTERVAL == 0 or step == spec["steps"]:
            completed = _checkpoint(folder, model, optimizer, config, history, fingerprint)
            if last:
                # An interruption during cleanup must not expose a half-removed step.
                with TemporaryDirectory(dir=folder) as trash:
                    last.rename(Path(trash) / last.name)
            last = completed
        notify(event.copy())

    return _finish(run, last, history, budget, data_digest, n_params, resumed)
