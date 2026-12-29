"""A single problem, a frozen rollout and a private GRPO candidate per round."""

import hashlib
import json
from pathlib import Path

STEPS = {
    "rl_sample": "用起点模型采样",
    "rl_reward": "核对门店条件，计算奖励",
    "rl_relative": "计算组内优势",
    "rl_update": "用这组回答训练 LoRA",
    "rl_compare": "重新加载候选模型并采样",
    "rl_review": "候选复评 · 两个版本各 368 题",
}
SERVICES = ("儿童椅", "自提柜", "包间", "露台", "停车位", "充电桩")


def settings(body, s):
    """Only server-rendered, rule-verifiable questions can be submitted."""
    source = body.get("source")
    if source not in ("warm", "sft", "own") or (
        source == "own" and not s.get("trained")
    ):
        raise ValueError("请先选择已完成监督微调的模型")
    if body.get("service") not in SERVICES:
        raise ValueError("请选择支持的服务")
    for key, low, high, name in (
        ("radius", 1, 999, "步行上限"),
        ("meters", 1, 999, "B 门店距离"),
        ("seed", 0, 2147483647, "随机种子"),
    ):
        if type(body.get(key)) is not int or not low <= body[key] <= high:
            raise ValueError(f"{name}需要是 {low} 到 {high} 的整数")
    if body["meters"] == 230:
        raise ValueError("A 已在 230 米处，请避免两家店距离相同")
    if type(body.get("count")) is not int or body["count"] not in (2, 4, 8):
        raise ValueError("每组可以采样 2、4 或 8 份")
    if body.get("rule", "strict-v1") not in ("strict-v1", "format-v1"):
        raise ValueError("请选择有效奖励规则")
    return {
        **({"rule": body["rule"]} if "rule" in body else {}),
        **{
            k: body[k]
            for k in ("source", "service", "radius", "meters", "seed", "count")
        },
    }


def check_step(s, action):
    r = s.get("rl")
    if action == "rl_sample":
        return
    if not r:
        raise ValueError("请先采样")
    if action == "rl_review" and all(
        r.get(k) for k in ("scored", "relative", "trained", "after")
    ):
        return
    required = next(
        (
            name
            for name, attr in [
                ("rl_reward", "scored"),
                ("rl_relative", "relative"),
                ("rl_update", "trained"),
                ("rl_compare", "after"),
            ]
            if not r.get(attr)
        ),
        None,
    )
    if action != required:
        raise ValueError("这一步已完成或还未准备好，请按顺序操作")
    if action == "rl_update" and len(set(r["scored"]["rewards"])) <= 1:
        raise ValueError("本组奖励相同，教学练习不提交更新。请换种子或问题重新采样。")


def source_path(run, s, name):
    from core import LAB, read, sha, verified

    if name == "own" and s.get("trained"):
        return verified(run / "adapter", s["trained"]["files"])
    if name not in ("warm", "sft"):
        raise ValueError("模型来源无效")
    root = LAB / "runs/first" / name
    spec = read(root / "stage.json")
    path = root / spec["best"]
    if sha(path / "adapters.safetensors") != spec["sha256"]:
        raise ValueError("起点模型与训练记录不符")
    return path


def fingerprint(x):
    b = json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(b).hexdigest()


def job(run: Path, s, track):
    from lab.task import render

    import rl_engine as engine
    from core import identity, read, stamp, verified, world, write

    action = s["job"]["action"]
    uid = s["job"]["id"]
    check_step(s, action)
    if action == "rl_sample":
        cfg = settings(s["job"]["settings"], s)
        start = source_path(run, s, cfg["source"])
        w = world()
        w.update(service=cfg["service"], radius=cfg["radius"])
        w["shops"][1]["m"] = cfg["meters"]
        track("使用起点模型生成回答，记录每个词元的概率")
        files = identity(start)
        before = engine.sample(start, w, cfg["count"], cfg["seed"])
        if before["prompt"] != render(w) or len(before["draws"]) != cfg["count"]:
            raise ValueError("采样题面或数量与设置不一致")
        verified(start, files)
        frozen = dict(
            id=uid, created=stamp(), settings=cfg, world=w, files=files, before=before
        )
        write(run / "grpo" / uid / "rollout.json", frozen)
        return dict(**frozen, digest=fingerprint(frozen))

    r = s["rl"]
    folder = run / "grpo" / r["id"]
    frozen = read(folder / "rollout.json")
    if fingerprint(frozen) != r["digest"] or any(
        r.get(k) != v for k, v in frozen.items()
    ):
        raise ValueError("采样记录或起点已改变，请另起一轮")
    w, draws, cfg = r["world"], r["before"]["draws"], r["settings"]
    rule = cfg.get("rule", "strict-v1")
    scored = engine.score(w, draws, rule)
    if action == "rl_reward":
        return dict(**r, scored=scored)
    if scored != r["scored"]:
        raise ValueError("评分记录已改变，请重新采样")
    adv = engine.relative(scored["rewards"])
    if action == "rl_relative":
        return dict(**r, relative=adv)
    if adv != r["relative"]:
        raise ValueError("优势计算与记录不符，请重新采样")
    start = verified(source_path(run, s, cfg["source"]), r["files"])
    if action == "rl_update":
        track("读取本轮采样概率，更新独立的 LoRA 权重")
        dest = folder / uid
        result = engine.update(start, w, draws, dest, rule)
        verified(start, r["files"])
        files = identity(dest)
        if files["adapters.safetensors"] == r["files"]["adapters.safetensors"]:
            raise ValueError("没有检测到 LoRA 权重变化")
        trained = dict(result, files=files, folder=uid)
        write(dest / "training.json", dict(rollout=r["digest"], **trained))
        return dict(**r, trained=trained)
    track("用同一题、同样的种子和温度，测量更新后的回答概率")
    dest = verified(folder / r["trained"]["folder"], r["trained"]["files"])
    if read(dest / "training.json") != dict(rollout=r["digest"], **r["trained"]):
        raise ValueError("训练记录与采样批次不一致")
    if action == "rl_review":
        from core import sha
        from reevaluate import evaluate_pair, verify_report
        from review_gate import assess

        if read(folder / "result.json") != {
            k: v for k, v in r.items() if k != "review"
        }:
            raise ValueError("本轮复采记录有变动，复评未完成")
        report = evaluate_pair(start, dest, track, exclude_world=w)
        info = report["manifest"]
        if (info["before"], info["after"], info["base"]) != (
            r["files"],
            r["trained"]["files"],
            s["base"],
        ):
            raise ValueError("本次评测使用的权重不匹配，复评未完成")
        stats = verify_report(report, exclude_world=w)
        report["gate"] = assess(stats)
        info.update(
            round_id=r["id"], rollout=r["digest"], reward_rule=rule, completed=stamp()
        )
        filename = folder / "reviews" / (uid + ".json")
        write(filename, report)
        return dict(
            r,
            review=dict(
                id=uid,
                sha256=sha(filename),
                passed=report["gate"]["passed"],
                summary=stats,
            ),
        )
    after = engine.sample(dest, w, cfg["count"], cfg["seed"])
    if after["prompt"] != r["before"]["prompt"] or len(after["draws"]) != cfg["count"]:
        raise ValueError("更新后的对照输入不一致")
    after["scored"] = engine.score(w, after["draws"], rule)
    result = dict(**r, after=after)
    write(folder / "result.json", result)
    return result
