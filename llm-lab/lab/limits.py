"""A second, separately versioned problem. Teach a distance limit using the same prompts."""

import random
from copy import deepcopy

from .data import build_world, names, signature
from .io_util import event, read, rows, save_rows, sha, write
from .metrics import paired
from .task import LETTERS, category, render, reply, solve, verify_id


def paired_prompts(worlds, rng, split):
    result = []
    for k, w in enumerate(worlds):
        selected = solve(w)
        m = w["shops"][LETTERS.index(selected)]["m"]
        # Change a single number and nothing else. Include exact boundary cases and short margins.
        low = max(10, m - rng.choice([10, 20, 50, 100, 150]))
        high = min(990, m + rng.choice([0, 0, 10, 20, 50, 100, 150]))
        style = rng.randrange(2)
        for maximum in (low, high):
            new = dict(deepcopy(w), radius=maximum)
            expected = verify_id(new)
            if expected != ("N" if maximum < m else selected) or expected != solve(new):
                raise ValueError(w)
            rec = {
                "uid": f"radius-{split}-{len(result):05d}",
                "world": new,
                "style": style,
                "prompt": render(new, style),
                "slice": category(new),
            }
            if split != "rl":
                rec["label"] = expected
            if split == "warm":
                rec["completion"] = reply(expected)
            result.append(rec)
    return result


def prepare(out):
    dest = out / "limits"
    d = dest / "data"
    plan = read(out / "plan.json")
    full = plan["sizes"]["more"] >= 512
    cfg = {key: plan[key] for key in ("seed", "max_new", "eval_batch", "adapter")}
    cfg.update(
        warm=dict(batch=4, steps=16 if full else 4, lr=0.000065, save=8 if full else 4),
        radius_rl=dict(
            batch=4,
            steps=128 if full else 16,
            lr=0.000013,
            save=32 if full else 16,
            group=4,
            eps=0.2,
            temperature=1.0,
            beta=0.025,
            epochs=2,
        ),
        radius_sft=dict(batch=4, steps=128 if full else 16, lr=0.000013, save=32 if full else 16),
    )
    if (d / "manifest.json").exists():
        manifest = read(d / "manifest.json")
        if cfg != read(dest / "plan.json") or manifest["source"] != sha(out / "data/manifest.json"):
            raise ValueError("扩展实验的配置发生变化")
        for f, h in manifest["files"].items():
            if sha(d / f) != h:
                raise ValueError(f)
        return cfg
    rng = random.Random(plan["seed"] + 19)
    # Reuse reserved, previously unseen training worlds, never the primary validation/test worlds.
    pool = [r["world"] for r in rows(out / "data/more.jsonl") if r["label"] != "N"]
    rng.shuffle(pool)
    n_warm, n_rl = (32, 256) if full else (8, 32)
    if len(pool) < n_warm + n_rl:
        raise ValueError("预留题不足")
    worlds = {"warm": pool[:n_warm], "rl": pool[n_warm : n_warm + n_rl]}
    recorded = {
        signature(r["world"])
        for split in ("sft", "dpo", "rl", "more", "dev", "test", "shift", "flip")
        for r in rows(out / f"data/{split}.jsonl")
    }
    for split, n in [("dev", 48 if full else 8), ("test", 96 if full else 16)]:
        worlds[split] = []
        while len(worlds[split]) < n:
            w = build_world(rng, names(split), rng.choice([1, 2, 3]))
            if signature(w) in recorded:
                continue
            recorded.add(signature(w))
            worlds[split].append(w)
    for name, items in worlds.items():
        save_rows(d / f"{name}.jsonl", paired_prompts(items, rng, name))
    write(dest / "plan.json", cfg)
    write(
        d / "manifest.json",
        dict(
            source=sha(out / "data/manifest.json"),
            files={p.name: sha(p) for p in sorted(d.glob("*.jsonl"))},
        ),
    )
    return cfg


def experiment(out):
    import gc

    import mlx.core as mx

    from .mlx_engine import Codec, evaluate, model_from
    from .train import best_dir, run

    best_dir(out, "dpo")
    cfg = prepare(out)
    path = out / "limits"
    for stage in ("warm", "radius_rl", "radius_sft"):
        run(out, stage)
    stages = (read(out / "warm/stage.json")["parent"], "warm", "radius_rl", "radius_sft")
    frozen = {stage: sha(best_dir(out, stage) / "adapters.safetensors") for stage in stages}
    if (path / "frozen.json").exists() and read(path / "frozen.json") != frozen:
        raise ValueError("扩展实验已选定权重，测试集不可重复调参")
    write(path / "frozen.json", frozen)
    test = rows(path / "data/test.jsonl")
    original = rows(out / "data/dev.jsonl")
    codec = Codec()
    scores = {}
    for stage in stages:
        model = model_from(best_dir(out, stage))
        stats, pred = evaluate(model, codec, test, cfg)
        old, _ = evaluate(model, codec, original, cfg)
        save_rows(path / f"{stage}.jsonl", pred)
        scores[stage] = {"test": stats, "old_dev": old}
        event(
            out,
            "radius.test",
            stage=stage,
            exact=stats["exact"],
            pair=stats["pair_exact"],
            no_match_recall=stats["no_match_recall"],
            old_dev=old["exact"],
        )
        del model
        gc.collect()
        mx.clear_cache()
    delta = paired(*[rows(path / f"{s}.jsonl") for s in ("radius_sft", "radius_rl")])
    write(path / "report.json", dict(sha=frozen, scores=scores, supervised_to_rl=delta))
