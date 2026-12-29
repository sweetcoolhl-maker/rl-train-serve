"""One stage = one parent, frozen references, durable checkpoints and validation-only selection."""

import gc
import math
import random
import shutil
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from .io_util import REV, digest, event, now, read, rows, save_rows, sha, write
from .mlx_engine import (
    Codec,
    dpo_loss,
    evaluate,
    generate,
    grpo_loss,
    lm_loss,
    model_from,
    pack_segments,
    token_logps,
    trainable,
    validation_nll,
)
from .task import reply, reward, verify_id

PARENT = {
    "dpo_slow": "sft",
    "cpt": "base",
    "sft": "cpt",
    "dpo": "sft",
    "rl": "dpo",
    "control": "dpo",
    "direct": "base",
    "warm": "dpo",
    "radius_rl": "warm",
    "radius_sft": "warm",
}
RADIUS = {"warm": "sft", "radius_rl": "rl", "radius_sft": "control"}


def best_dir(out, stage):
    if stage == "base":
        return None
    path = out / stage
    chosen = read(path / "stage.json")
    best = path / chosen["best"]
    if sha(best / "adapters.safetensors") != chosen["sha256"]:
        raise ValueError(f"{stage} 权重摘要不符")
    return best


def save_state(directory, model, optimizer, adapter_config):
    write(directory / "adapter_config.json", adapter_config)
    mx.save_safetensors(str(directory / "adapters.safetensors"), trainable(model))
    # Preserve sparse MLX lists and empty dicts when serializing Adam moments.
    tensors = {}

    def freeze(x):
        if isinstance(x, mx.array):
            k = str(len(tensors))
            tensors[k] = x
            return {"$array": k}
        if isinstance(x, (list, tuple)):
            return [freeze(y) for y in x]
        if isinstance(x, dict):
            return {k: freeze(x[k]) for k in sorted(x)}
        return x

    write(directory / "optimizer.json", freeze(optimizer.state))
    mx.save_safetensors(str(directory / "optimizer.safetensors"), tensors)


def restore_optimizer(directory, optimizer):
    tensors = mx.load(str(directory / "optimizer.safetensors"))

    def thaw(x):
        if isinstance(x, dict) and list(x) == ["$array"]:
            return tensors[x["$array"]]
        if isinstance(x, list):
            return [thaw(y) for y in x]
        if isinstance(x, dict):
            return {k: thaw(y) for k, y in x.items()}
        return x

    optimizer.state = thaw(read(directory / "optimizer.json"))


def samples(data, spec, seed):
    order = []
    rng = random.Random(seed)
    while len(order) < spec["steps"] * spec["batch"]:
        idx = list(range(len(data)))
        rng.shuffle(idx)
        order.extend(idx)
    return [data[i] for i in order[: spec["steps"] * spec["batch"]]]


def corpus_batches(examples, codec, spec, seed):
    random.Random(seed).shuffle(examples)
    ids = []
    for r in examples:
        ids.extend(codec.encode(r["text"]) + [codec.eos])
    width = spec["seq"]
    total = spec["steps"] * spec["batch"] * width + 1
    stream = (ids * math.ceil(total / len(ids)))[:total]
    return [stream[i : i + width + 1] for i in range(0, total - 1, width)]


def advantages(values):
    mean = values.mean(1, keepdims=True)
    std = values.std(1, keepdims=True)
    return ((values - mean) / (std + 1e-4)).reshape(-1, 1)


def make_rollout(model, ref, codec, chunk, spec, cfg, step):
    group = spec["group"]
    repeated = [r for r in chunk for _ in range(group)]
    prompts = [r["prompt"] for r in repeated]
    model.eval()
    draws = generate(model, codec, prompts, cfg["max_new"], spec["temperature"], cfg["seed"] + step)
    outcomes = np.array(
        [reward(r["world"], t["text"], t["ended"]) for r, t in zip(repeated, draws)],
        dtype=np.float32,
    ).reshape(-1, group)
    adv = advantages(outcomes)
    batch = pack_segments([codec.encode(p) for p in prompts], [t["token_ids"] for t in draws])
    old = np.zeros(batch[2].shape, np.float32)
    trace = []
    for i, (r, t) in enumerate(zip(repeated, draws)):
        old[i, : len(t["logp"])] = t["logp"]
        trace.append(
            dict(
                step=step,
                uid=r["uid"],
                draw=i % group,
                **t,
                reward=float(outcomes.flat[i]),
                advantage=float(adv[i, 0]),
            )
        )
    reference = token_logps(ref, batch, spec["temperature"])
    mx.eval(reference)
    model.train()
    args = (
        batch,
        mx.array(old),
        reference,
        mx.array(adv),
        spec["eps"],
        spec["beta"],
        spec["temperature"],
    )
    stats = {
        "reward": float(outcomes.mean()),
        "informative": int((outcomes.std(1) > 0).sum()),
        "groups": len(chunk),
        "rollouts": len(draws),
        "generated_tokens": sum(len(t["token_ids"]) for t in draws),
    }
    return args, stats, trace


def inputs(stage, model, ref, codec, chunk, spec, cfg, step):
    if stage == "rl":
        return make_rollout(model, ref, codec, chunk, spec, cfg, step)
    if stage == "cpt":
        batch = pack_segments([s[:1] for s in chunk], [s[1:] for s in chunk])
        return (batch,), {}, []
    prompts = [codec.encode(r["prompt"]) for r in chunk]
    if stage == "dpo":
        labels = [codec.encode(r[k]) + [codec.eos] for k in ("chosen", "rejected") for r in chunk]
        batch = pack_segments(prompts * 2, labels)
        reference = token_logps(ref, batch).sum(axis=1)
        mx.eval(reference)
        return (batch, reference, spec["beta"]), {}, []
    labels = [
        codec.encode(reply(verify_id(r["world"])) if stage == "control" else r["completion"])
        + [codec.eos]
        for r in chunk
    ]
    return (pack_segments(prompts, labels),), {}, []


def lr_for(spec, step):
    warm = max(1, int(spec["steps"] * 0.06))
    phase = max(0, step - warm) / max(1, spec["steps"] - warm)
    return spec["lr"] * min(1.0, step / warm) * (0.6 + 0.4 * math.cos(math.pi * phase))


def ckpt_steps(folder, fingerprint):
    found = []
    for d in sorted(folder.glob("step-*")):
        m = read(d / "checkpoint.json")
        if m["run"] != fingerprint:
            raise ValueError("上次训练的计划、权重或数据已改变。请用新运行名称。")
        for name, expected in m["files"].items():
            if sha(d / name) != expected:
                raise ValueError(f"{d.name}/{name} 摘要错误")
        found.append((d, m))
    return found


def preference_parent(out):
    """Retry an unstable DPO *from SFT*, without consulting any test data."""
    base = read(out / "sft/stage.json")["score"]

    def acceptable(stage):
        x = read(out / stage / "stage.json")["score"]
        return x["format"] >= 0.98 and x["exact"] >= base["exact"] - 0.03

    choice = "dpo"
    if not acceptable(choice):
        event(out, "dpo.retry", reason="dev format < 98% or exact falls > 3 points", factor=0.1)
        run(out, "dpo_slow")
        choice = "dpo_slow" if acceptable("dpo_slow") else "sft"
    result = dict(
        parent=choice,
        criteria={"format_min": 0.98, "max_dev_loss": 0.03},
        source="dev only",
        original=read(out / "dpo/stage.json")["sha256"],
    )
    path = out / "preference-parent.json"
    if path.exists() and read(path) != result:
        raise ValueError("偏好训练父版本已锁定")
    write(path, result)
    return choice


def run(out, stage, stop_at=None):
    out = Path(out)
    research = out / "limits" if stage in RADIUS else out
    behavior = "dpo" if stage == "dpo_slow" else RADIUS.get(stage, stage)
    cfg = read(research / "plan.json")
    d = research / "data"
    if stage == "dpo_slow":
        cfg["dpo_slow"] = {**cfg["dpo"], "lr": cfg["dpo"]["lr"] * 0.1}
        write(out / "retry-plan.json", cfg["dpo_slow"])
    spec = cfg["sft" if stage == "direct" else stage]
    folder = out / stage
    folder.mkdir(exist_ok=True, parents=True)
    parent_stage = preference_parent(out) if stage in {"rl", "control", "warm"} else PARENT[stage]
    parent = best_dir(out, parent_stage)
    parent_hash = sha(parent / "adapters.safetensors") if parent else REV
    fingerprint = digest([stage, parent_hash, cfg, sha(d / "manifest.json")])
    previous = ckpt_steps(folder, fingerprint)
    if (folder / "stage.json").exists():
        if read(folder / "stage.json")["run"] != fingerprint:
            raise ValueError("计划已改变。请用新运行名称。")
        best_dir(out, stage)
        event(out, "stage.cached", stage=stage)
        return
    seed = cfg["seed"]
    mx.random.seed(seed)
    codec = Codec()
    dataset = (
        "warm"
        if stage == "warm"
        else {"cpt": "corpus", "direct": "sft", "control": "rl"}.get(behavior, behavior)
    )
    raw = rows(d / f"{dataset}.jsonl")
    data = corpus_batches(raw, codec, spec, seed) if stage == "cpt" else samples(raw, spec, seed)
    dev = rows(d / "dev.jsonl")
    last = previous[-1][1]["step"] if previous else 0
    model = model_from(previous[-1][0] if previous else parent, new=cfg["adapter"])
    ref = model_from(parent) if behavior in {"rl", "dpo"} else None
    params = trainable(model)
    if not params or any(not name.endswith(("lora_a", "lora_b")) for name in params):
        raise ValueError("本训练只允许更新低秩增量")
    n_params = sum(x.size for x in params.values())
    del params
    optimizer = optim.AdamW(learning_rate=spec["lr"], weight_decay=0.01)
    if previous:
        restore_optimizer(previous[-1][0], optimizer)
    loss_grad = nn.value_and_grad(model, {"dpo": dpo_loss, "rl": grpo_loss}.get(behavior, lm_loss))
    event(
        out,
        "train.start",
        stage=stage,
        parent=parent_stage,
        resume=last,
        parameters=n_params,
        steps=spec["steps"],
        run=fingerprint[:12],
    )
    logs, traces = [], []
    model.train()
    bsz = spec["batch"]
    for step in range(last + 1, spec["steps"] + 1):
        start = perf_counter()
        chunk = data[(step - 1) * bsz : step * bsz]
        lr = lr_for(spec, step)
        optimizer.learning_rate = lr
        args, notes, trace = inputs(behavior, model, ref, codec, chunk, spec, cfg, step)
        traces.extend(trace)
        epochs = spec.get("epochs", 1)
        first = {}
        for epoch in range(epochs):
            (loss, extra), grads = loss_grad(model, *args)
            grads, norm = optim.clip_grad_norm(grads, 1.0)
            optimizer.update(model, grads)
            mx.eval(model.trainable_parameters(), optimizer.state, loss, extra, norm)
            values = {k: v.item() for k, v in extra.items()}
            if not all(math.isfinite(v) for v in (*values.values(), loss.item(), norm.item())):
                raise FloatingPointError(f"{stage} 第 {step} 步非有限值，停止提交")
            if epoch == 0 and epochs > 1:
                first = {f"first_{k}": v for k, v in values.items() if k != "tokens"}
        entry = dict(
            step=step,
            lr=lr,
            updates=epochs,
            loss=loss.item(),
            grad_norm=norm.item(),
            **values,
            **notes,
            **first,
            seconds=perf_counter() - start,
            peak_gb=mx.get_peak_memory() / 1e9,
        )
        logs.append(entry)
        if step == 1 or step % min(20, spec["save"]) == 0:
            event(out, "train.step", stage=stage, **entry)
        if step % spec["save"] == 0 or step == spec["steps"] or step == stop_at:
            val_start = perf_counter()
            model.eval()
            tmp = folder / ".writing"
            if tmp.exists():
                shutil.rmtree(tmp)
            tmp.mkdir()
            save_state(tmp, model, optimizer, cfg["adapter"])
            save_rows(tmp / "history.jsonl", logs)
            if traces:
                save_rows(tmp / "rollouts.jsonl", traces)
            if stage == "cpt":
                score = validation_nll(model, codec, rows(d / "domain_dev.jsonl"))
                objective = [-score["nll"]]
            else:
                score, predictions = evaluate(model, codec, dev, cfg)
                save_rows(tmp / "dev.jsonl", predictions)
                objective = [score["exact"], score["no_match_recall"], score["format"]]
                if stage in RADIUS:
                    objective.insert(0, score["pair_exact"])
            info = dict(
                run=fingerprint,
                step=step,
                parent_sha=parent_hash,
                stage=stage,
                score=score,
                objective=objective,
                saved=now(),
                val_seconds=perf_counter() - val_start,
                files={p.name: sha(p) for p in sorted(tmp.iterdir())},
            )
            write(tmp / "checkpoint.json", info)
            dest = folder / f"step-{step:05d}"
            tmp.rename(dest)
            if step % spec["save"] == 0 or step == spec["steps"]:
                previous.append((dest, info))
            logs, traces = [], []
            event(
                out,
                "checkpoint.saved",
                stage=stage,
                step=step,
                objective=objective,
                val_seconds=info["val_seconds"],
            )
            model.train()
            if step == stop_at and step < spec["steps"]:
                event(out, "train.paused", stage=stage, step=step)
                return
    previous = ckpt_steps(folder, fingerprint)
    scheduled = [
        (p, m) for p, m in previous if m["step"] % spec["save"] == 0 or m["step"] == spec["steps"]
    ]
    best, info = max(scheduled, key=lambda pair: pair[1]["objective"])
    history = [item for p, _ in previous for item in rows(p / "history.jsonl")]
    if [x["step"] for x in history] != list(range(1, spec["steps"] + 1)):
        raise RuntimeError("训练历史缺步")
    save_rows(folder / "history.jsonl", history)
    stage_info = dict(
        stage=stage,
        run=fingerprint,
        parent=parent_stage,
        parent_sha=parent_hash,
        best=best.name,
        sha256=info["files"]["adapters.safetensors"],
        trainable=n_params,
        score=info["score"],
        steps=len(history),
        updates=sum(h["updates"] for h in history),
        training_seconds=sum(h["seconds"] for h in history),
        targets=sum(h["tokens"] * h["updates"] for h in history),
        checkpoints={p.name: m["objective"] for p, m in scheduled},
    )
    write(folder / "stage.json", stage_info)
    event(
        out,
        "stage.complete",
        stage=stage,
        selected=best.name,
        seconds=stage_info["training_seconds"],
    )
    del model, ref, loss_grad, optimizer
    gc.collect()
    mx.clear_cache()
