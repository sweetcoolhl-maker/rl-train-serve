"""Make a deterministic data snapshot. Held-out sets get disjoint names and worlds."""

import random
from collections import Counter
from copy import deepcopy
from pathlib import Path

from .io_util import digest, event, read, rows, save_rows, sha, write
from .task import LABELS, LETTERS, SERVICES, category, render, reply, solve, verify_id

INITIAL = {
    "train": "秋春南西海明山清竹梅金安白玉湖星玉平",
    "dev": "兰荷雨青万宁",
    "test": "晓河新月石长",
    "shift": "林沙碧虹晴夏",
    "flip": "静桃泉柳松风",
}
FINAL = "桥园亭岸湾街庭居阁坊楼里川港路谷苑台角巷"
TRAIN = ("sft", "dpo", "rl", "more")
HELD = ("dev", "test", "shift", "flip")
# A fixed, small general-text monitor, not a capability benchmark.
PROBES = [
    "傍晚的天空渐渐变暗，路灯一盏接一盏地亮了起来。",
    "春雨过后，院子里的树枝上长出了嫩绿的新叶。",
    "他把图书证放进口袋，沿着走廊走到了阅览室。",
    "小河从山谷流向平原，最后汇入了宽阔的大江。",
    "制作面包先把面粉和水混合，再让面团慢慢发酵。",
    "列车到达终点站后，乘客带好随身行李依次下车。",
    "一张纸对折两次，打开以后能看到清晰的折痕。",
    "地球绕着太阳公转，同时也绕着自身的轴转动。",
    "老师在黑板上画了一个圆，然后标出了它的半径。",
    "为了减少等待时间，大家提前准备好了需要的材料。",
    "一周有七天，星期三的下一天是星期四。",
    "风向改变以后，帆船缓缓驶向远处的小岛。",
    "雨停了，几个孩子穿着胶鞋跑到院子里玩水。",
    "纸箱上贴着标签，方便搬家时辨认里面装的东西。",
    "如果两条直线互相垂直，它们的夹角就是九十度。",
    "读完这篇文章之后，请用自己的话概括主要内容。",
]


def names(split):
    return [a + b for a in dict.fromkeys(INITIAL[split]) for b in FINAL]


def signature(world):
    return digest([world["service"], [(s["m"], s["open"], s["has"]) for s in world["shops"]]])


def build_world(rng, pool, n_valid, forced=None, shift=False):
    distances = rng.sample(range(100, 991, 10), 3)
    ids = rng.sample(pool, 3)
    flags = [(True, True)] * n_valid + [
        rng.choice([(False, True), (True, False), (False, False)]) for _ in range(3 - n_valid)
    ]
    rng.shuffle(flags)
    shops = [
        {"id": "", "name": a, "m": m, "open": op, "has": has}
        for a, m, (op, has) in zip(ids, distances, flags)
    ]
    if forced and forced != "N":
        best = min((s for s in shops if s["open"] and s["has"]), key=lambda s: s["m"])
        i, j = shops.index(best), LETTERS.index(forced)
        shops[i], shops[j] = shops[j], shops[i]
    for idx, shop in zip(LETTERS, shops):
        shop["id"] = idx
    return {
        "service": rng.choice(("插座", "婴儿车位", "寄存柜") if shift else SERVICES),
        "shops": shops,
    }


def negative(w, answer, rng):
    shops = sorted(w["shops"], key=lambda x: x["m"])
    if answer == "N":
        return shops[0]["id"]
    if rng.random() < 0.2:
        return "N"
    return next(s["id"] for s in shops if s["id"] != answer)


def pack(split, seq, w, style, rng):
    gold = solve(w)
    rec = {
        "uid": f"{split}-{seq:05d}",
        "world": w,
        "style": style,
        "prompt": render(w, style),
        "slice": category(w),
        "label": gold,
    }
    if split == "dpo":
        rec.update(chosen=reply(gold), rejected=reply(negative(w, gold, rng)))
    if split in {"sft", "more"}:
        rec["completion"] = reply(gold)
    if split == "rl":
        # The policy gets only the prompt. The verifier gets only the world and the sample.
        del rec["label"]
    return rec


def docs(rng, pool, size):
    texts = set()
    while len(texts) < size:
        a, b = rng.sample(pool, 2)
        x, y = sorted(rng.sample(range(100, 991, 10), 2))
        service = rng.choice(SERVICES)
        status = rng.choice(("营业", "休息"))
        avail = rng.choice(("有", "无"))
        texts.add(
            rng.choice(
                (
                    f"{a}店今天的状态是{status}，店内{avail}{service}，步行距离为{x}米。",
                    f"从路口步行到{a}需要走{x}米，到{b}要走{y}米。{a}比{b}近。",
                    f"服务记录｜{a} | {status} | {avail}{service} | {y}米。距离以米为单位。",
                    f"想找有{service}的门店，要先看服务信息和营业状态。{a}当前{status}，{avail}{service}。",
                    f"门店{a}离此地{y}米，{b}只有{x}米。若两家都营业且有{service}，{b}更近。",
                    f"访客问起{a}店的情况。店员说这家店{avail}{service}，现在的状态是{status}。",
                )
            )
        )
    result = sorted(texts)
    rng.shuffle(result)
    return [{"text": t} for t in result]


def make(out, cfg):
    out = Path(out)
    d = out / "data"
    d.mkdir(exist_ok=True, parents=True)
    rng = random.Random(cfg["seed"])
    seen = set()
    all_data = {}
    # Held-out examples are fixed first. Changing train-set sizes cannot change them.
    for split in (*HELD, *TRAIN):
        n = cfg["sizes"][split]
        if n <= 0 or n % 4:
            raise ValueError("样本数必须为 4 的正倍数")
        pool = names("train" if split in TRAIN else split)
        data = []
        if split == "flip":
            for k in range(n // 2):
                while True:
                    a = build_world(rng, pool, 1 + k % 2)
                    b = deepcopy(a)
                    b["shops"][LETTERS.index(solve(a))]["open"] = False
                    if all(signature(w) not in seen for w in [a, b]):
                        break
                for w in (a, b):
                    seen.add(signature(w))
                    data.append(pack(split, len(data), w, k % 2, rng))
        else:
            # Balance labels in each block of four, with one/multiple valid candidates.
            for k in range(n // 4):
                labels = list(LABELS)
                rng.shuffle(labels)
                for gold in labels:
                    count = 0 if gold == "N" else rng.choice((1, 1, 2, 2, 3))
                    while True:
                        w = build_world(rng, pool, count, forced=gold, shift=(split == "shift"))
                        if signature(w) not in seen:
                            break
                    seen.add(signature(w))
                    style = 2 if split == "shift" else rng.randrange(2)
                    data.append(pack(split, len(data), w, style, rng))
        all_data[split] = data
    # Include deliberate duplicates, invalid rows and leakage canaries for an actual cleaning step.
    raw = list(all_data["sft"]) + all_data["sft"][:8] + [all_data["dev"][0]]
    raw += [{**row, "completion": "坏样本"} for row in raw[:3]]
    clean, logs, done = [], [], set()
    blocked = {signature(row["world"]) for split in HELD for row in all_data[split]}
    for row in raw:
        sig = signature(row["world"])
        if "completion" in row and row["completion"] != reply(verify_id(row["world"])):
            reason = "invalid"
        elif sig in blocked:
            reason = "held_out"
        elif sig in done:
            reason = "duplicate"
        else:
            done.add(sig)
            clean.append(row)
            continue
        logs.append({"reason": reason, "uid": row["uid"]})
    if clean != all_data["sft"]:
        raise ValueError("清洗改变了计划内样本")
    save_rows(d / "raw_sft.jsonl", raw)
    save_rows(d / "quarantine.jsonl", logs)
    all_data["sft"] = clean
    all_data["corpus"] = docs(rng, names("train"), cfg["sizes"]["corpus"])
    all_data["domain_dev"] = docs(rng, names("dev"), 64)
    all_data["general"] = [{"text": t} for t in PROBES]
    profile = {}
    for name, records in all_data.items():
        save_rows(d / f"{name}.jsonl", records)
        profile[name] = {"rows": len(records)}
        if name in TRAIN + HELD:
            profile[name].update(
                labels=dict(Counter(solve(x["world"]) for x in records)),
                slices=dict(Counter(x["slice"] for x in records)),
            )
    meta = dict(
        version=1,
        seed=cfg["seed"],
        source="synthetic, generated locally",
        cleaning=dict(
            raw=len(raw), kept=len(clean), removed=dict(Counter(x["reason"] for x in logs))
        ),
        splits=profile,
        files={p.name: sha(p) for p in sorted(d.glob("*.jsonl"))},
    )
    write(d / "manifest.json", meta)
    audit(d)
    event(out, "data.ready", snapshot=digest(meta)[:12], cleaning=meta["cleaning"])


def audit(d):
    d = Path(d)
    meta = read(d / "manifest.json")
    for f, checksum in meta["files"].items():
        if sha(d / f) != checksum:
            raise ValueError(f"{f} 校验失败")
    worlds, prompts, pools = set(), set(), {}
    for split in (*HELD, *TRAIN):
        for row in rows(d / f"{split}.jsonl"):
            w = row["world"]
            label = verify_id(w)
            if (
                row["prompt"] != render(w, row["style"])
                or label != solve(w)
                or label != row.get("label", label)
                or row.get("completion", reply(label)) != reply(label)
                or (
                    split == "dpo"
                    and (row["chosen"] != reply(label) or row["chosen"] == row["rejected"])
                )
            ):
                raise ValueError(row["uid"])
            if row["prompt"] in prompts or signature(w) in worlds:
                raise ValueError("重复实例 " + row["uid"])
            worlds.add(signature(w))
            prompts.add(row["prompt"])
            pools.setdefault(split if split in HELD else "train", set()).update(
                s["name"] for s in w["shops"]
            )
    if len(set.union(*pools.values())) != sum(map(len, pools.values())):
        raise ValueError("训练与评测店名交叉")
    return meta
