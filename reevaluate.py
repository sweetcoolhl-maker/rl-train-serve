"""Read-only regression evaluation for a GRPO round, independent of its reward.

The two development sets are diagnostics, not blind tests. The three boundary
splits are paired by their shared suffix, so all three conditions must pass on
the same stores to earn a point in the triple metric.
"""

import hashlib
import json
from copy import deepcopy
from pathlib import Path
from random import Random
from time import perf_counter
from typing import Callable

SEED = 20261229
DECODE = {"temperature": 0, "eval_batch": 12, "max_new": 9}
TRIPLE = ("inside", "outside", "unlimited")
COUNTS = {"dev_none": 48, "dev_match": 48, "old": 128, **dict.fromkeys(TRIPLE, 48)}
TOTAL = sum(COUNTS.values())
INPUT_KEYS = ("uid", "split", "prompt", "gold")
ANSWERS = {'{"id":"' + k + '"}': k for k in "ABCN"}


def _digest(data):
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()


def _triples(seen):
    from lab.data import build_world, names, signature
    from lab.task import SERVICES, render

    rng = Random(SEED)
    services = list(SERVICES) * 8
    Random(SEED).shuffle(services)
    pool = names("test")
    result = {k: [] for k in TRIPLE}
    for i, service in enumerate(services):
        target = "ABC"[i % 3]
        while True:
            world = build_world(rng, pool, 1, forced=target)
            world["service"] = service
            worlds = [deepcopy(world) for _ in TRIPLE]
            for w, meters in zip(worlds, [70 + 10 * (i % 2), 90, 90], strict=True):
                w["shops"][i % 3]["m"] = meters
            worlds[0]["radius"] = worlds[1]["radius"] = 80
            sigs = {signature(w) for w in worlds}
            if not sigs & seen:
                seen.update(sigs)
                break
        for key, w, label in zip(TRIPLE, worlds, (target, "N", target), strict=True):
            result[key].append(
                dict(
                    uid=f"{key}-{i:03}", world=w, prompt=render(w), label=label, style=0
                )
            )
    return result


def _questions(exclude_world=None):
    """Build a fixed ordered inventory and reject, rather than replace, leaked cases."""
    from engine_data import INCIDENT, LAB, _datasets

    # isort: split
    from lab.data import signature
    from lab.io_util import read, rows, sha
    from lab.task import render, solve, verify_id

    source = LAB / "runs" / "first"
    seen = {INCIDENT}
    devs = {}
    for name, path, parts in (
        ("distance", source / "limits/data", ("rl", "warm", "test", "dev")),
        (
            "old",
            source / "data",
            ("sft", "dpo", "rl", "more", "test", "shift", "flip", "dev"),
        ),
    ):
        meta = read(path / "manifest.json")
        if name == "distance" and meta["source"] != sha(source / "data/manifest.json"):
            raise ValueError("距离题与原始数据不匹配")
        for part in parts:
            file = path / f"{part}.jsonl"
            if sha(file) != meta["files"][file.name]:
                raise ValueError(f"{name}/{file.name} 与数据清单不符")
            items = rows(file)
            seen.update(signature(r["world"]) for r in items)
            if part == "dev":
                devs[name] = items
    for split in _datasets().values():
        seen.update(signature(x["world"]) for x in split)

    groups = {**devs, **_triples(seen)}
    excluded = signature(exclude_world) if exclude_world is not None else None
    prompts = set()
    cases = []
    for split, items in groups.items():
        if len(items) != (96 if split == "distance" else COUNTS[split]):
            raise ValueError("评测题量与约定不符")
        for i, item in enumerate(items):
            w, gold, prompt = item["world"], item["label"], item["prompt"]
            if signature(w) == excluded:
                raise ValueError("训练与评测使用了同一门店场景，即使问法不同也不能复评")
            if prompt in prompts or render(w, item["style"]) != prompt:
                raise ValueError("重复的题面或提示词与门店不符")
            prompts.add(prompt)
            if gold != solve(w) or gold != verify_id(w):
                raise ValueError("标准答案和门店条件不符")
            key = split
            if split == "distance":
                key = "dev_none" if i % 2 == 0 else "dev_match"
                if i % 2:
                    first = items[i - 1]
                    if (
                        signature(first["world"]) != signature(w)
                        or first["style"] != item["style"]
                    ):
                        raise ValueError("距离开发题没有按场景配对")
            cases.append(dict(uid=item["uid"], split=key, prompt=prompt, gold=gold))
    _check_inventory(cases)
    return cases


def _check_inventory(cases):
    if len(cases) != TOTAL:
        raise ValueError("评测题量不完整")
    expected = [
        (f"radius-dev-{i:05}", "dev_match" if i % 2 else "dev_none") for i in range(96)
    ]
    expected.extend((f"dev-{i:05}", "old") for i in range(COUNTS["old"]))
    expected.extend((f"{k}-{i:03}", k) for k in TRIPLE for i in range(COUNTS[k]))
    for row, (uid, split) in zip(cases, expected, strict=True):
        if (row["uid"], row["split"]) != (uid, split):
            raise ValueError("题号或分组不符，可能有重复或缺题")
        gold = row["gold"]
        if gold not in ANSWERS.values() or (
            split != "old" and (gold == "N") != (split in ("dev_none", "outside"))
        ):
            raise ValueError("标准答案与题目分组不符")


def _answer(raw, eos):
    if not isinstance(raw, str) or type(eos) is not bool:
        raise ValueError("模型输出或结束标记缺失")
    return ANSWERS.get(raw) if eos else None


def _change(before_correct, after_correct):
    if before_correct == after_correct:
        return "same"
    return "lost" if before_correct else "gained"


def _counts(pairs):
    return dict(
        n=len(pairs),
        before=sum(a for a, _ in pairs),
        after=sum(b for _, b in pairs),
        gained=sum(not a and b for a, b in pairs),
        lost=sum(a and not b for a, b in pairs),
    )


def summarize(rows):
    """Compute stats from strict raw text and EOS. No model or filesystem dependency."""
    _check_inventory(rows)
    sets = {k: [] for k in COUNTS}
    formats = []
    for row in rows:
        values = [
            _answer(row[k + "_raw"], row[k + "_eos"]) for k in ("before", "after")
        ]
        correct = [x == row["gold"] for x in values]
        if values != [row["before"], row["after"]] or row["change"] != _change(
            *correct
        ):
            raise ValueError("回答或得失标记与原文不符")
        formats.append([x is not None for x in values])
        sets[row["split"]].append(correct)
    sets["triple"] = [
        (all(a for a, _ in group), all(b for _, b in group))
        for group in zip(*(sets[k] for k in TRIPLE), strict=True)
    ]
    sets["format"] = formats
    return {key: _counts(pairs) for key, pairs in sets.items()}


def _protocol(cases):
    from core import LAB, ROOT, foundation, sha

    files = {
        "reevaluate.py": Path(__file__),
        "engine_data.py": ROOT / "engine_data.py",
        **{
            "llm-lab/lab/" + name: LAB / "lab" / name
            for name in ("data.py", "task.py", "mlx_engine.py")
        },
    }
    return dict(
        dataset_sha256=_digest(cases),
        decode=DECODE.copy(),
        seed=SEED,
        code={k: sha(p) for k, p in files.items()},
        base=foundation(),
    )


def _batches(batch):
    base = 0
    for n in (
        COUNTS["dev_none"] + COUNTS["dev_match"],
        COUNTS["old"],
        *(COUNTS[k] for k in TRIPLE),
    ):
        for start in range(base, base + n, batch):
            yield start, min(start + batch, base + n)
        base += n


def _generate(adapter, cases, label, notify):
    import mlx.core as mx
    from lab.mlx_engine import Codec, generate, model_from

    notify(f"加载{label}权重")
    model = model_from(adapter)
    codec = Codec()
    batch = DECODE["eval_batch"]
    outputs = []
    try:
        # Keep the final short old-task batch separate from the boundary tests.
        for start, end in _batches(batch):
            prompts = [item["prompt"] for item in cases[start:end]]
            samples = generate(
                model, codec, prompts, DECODE["max_new"], DECODE["temperature"]
            )
            if len(samples) != len(prompts):
                raise ValueError("模型返回的回答数量与题目数量不一致")
            outputs.extend((s["text"], s["ended"]) for s in samples)
            notify(f"{label}已完成 {len(outputs)} / {TOTAL} 题")
    finally:
        del model
        mx.clear_cache()
    return outputs


def evaluate_pair(
    before: Path, after: Path, notify: Callable[[str], None], *, exclude_world=None
):
    """Both adapter directories must already be bound to a verified base and rollout."""
    from core import identity, verified

    started = perf_counter()
    notify("核对两套开发题，生成 48 组三联题")
    cases = _questions(exclude_world)
    manifest = dict(**_protocol(cases), before=identity(before), after=identity(after))
    rows = [row.copy() for row in cases]
    for name, adapter, label in (
        ("before", before, "训练起点"),
        ("after", after, "候选模型"),
    ):
        verified(adapter, manifest[name])
        outputs = _generate(adapter, cases, label, notify)
        for row, (raw, eos) in zip(rows, outputs, strict=True):
            row[name + "_raw"] = raw
            row[name + "_eos"] = eos
            row[name] = _answer(raw, eos)
    for row in rows:
        row["change"] = _change(
            row["before"] == row["gold"], row["after"] == row["gold"]
        )
    result = dict(rows=rows, summary=summarize(rows), manifest=manifest)
    manifest.update(
        results_sha256=_digest(rows), seconds=round(perf_counter() - started, 3)
    )
    verify_report(result, exclude_world=exclude_world)
    verified(before, manifest["before"])
    verified(after, manifest["after"])
    return result


def verify_report(report, *, exclude_world=None):
    """Rebuild the original prompts, recompute every metric and cross-check hashes."""
    cases = _questions(exclude_world)
    manifest = report["manifest"]
    rows = report["rows"]
    if any(manifest.get(k) != v for k, v in _protocol(cases).items()):
        raise ValueError("复评输入、解码参数或评分代码已变化")
    if [{k: r[k] for k in INPUT_KEYS} for r in rows] != cases:
        raise ValueError("复评结果存在题目错配或缺失")
    if manifest["results_sha256"] != _digest(rows):
        raise ValueError("复评记录摘要不符")
    stats = summarize(rows)
    if report["summary"] != stats:
        raise ValueError("复评汇总与逐题结果不一致")
    return stats
