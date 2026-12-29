"""Synthetic StorePick cases. One distance unit here is ten metres."""

import random
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parents[1] / "llm-lab"
if str(LAB) not in sys.path:
    sys.path.insert(0, str(LAB))
from lab.data import signature
from lab.io_util import digest, save_rows, write
from lab.task import LETTERS, SERVICES, render, solve, verify_id

SUFFIXES = "桥园亭岸湾街庭居阁坊楼里川港路谷苑台角巷"
INITIALS = {
    "train": "秋春西海明清竹梅金安湖星玉平",
    "dev": "兰荷雨青万宁",
    "new": "晓河新月石长",
    "old": "林沙碧虹晴夏",
}
NEAR = list(range(10, 81, 10))
FAR = list(range(100, 991, 10))
INCIDENT = digest(["儿童椅", [(230, True, True), (180, True, True), (340, False, False)]])


def _world(rng, kind, names):
    num = rng.choice([1, 1, 2, 2, 3]) if kind != "empty" else 0
    if kind in ("accept", "edge"):
        distances = [80 if kind == "edge" else rng.choice(NEAR[:-1])]
        others = FAR + ([90] if kind == "edge" or rng.random() < 0.5 else NEAR + [90])
        distances.extend(rng.sample([d for d in others if d > distances[0]], num - 1))
    elif kind == "reject":
        distances = rng.sample(FAR, num)
        if rng.random() < 0.25:
            distances[0] = 90
    else:
        distances = rng.sample(FAR, num)
    places = []
    for i, name in enumerate(rng.sample(names, 3)):
        if i < num:
            op, has, m = True, True, distances[i]
        else:
            op, has = rng.choice([(False, True), (True, False), (False, False)])
            options = NEAR if kind in ("accept", "reject", "edge") and rng.random() < 0.4 else FAR
            m = rng.choice([d for d in options if d not in distances])
            distances.append(m)
        places.append({"name": name, "m": m, "open": op, "has": has})
    rng.shuffle(places)
    w = {
        "service": rng.choice(SERVICES),
        "shops": [dict(id=i, **p) for i, p in zip(LETTERS, places)],
    }
    if kind in ("accept", "reject", "edge"):
        w["radius"] = 80
    return w


def generate_set(split, groups, seed, seen):
    rng = random.Random(seed)
    names = [a + b for a in INITIALS[split] for b in SUFFIXES]
    result = []
    for group in range(groups):
        kinds = ["reject"] * 3 + ["edge"] + ["accept"] * 2 if split != "old" else []
        if split != "new":
            kinds += ["unlimited", "empty" if group % 2 else "unlimited"]
        rng.shuffle(kinds)
        for kind in kinds:
            while True:
                w = _world(rng, kind, names)
                sig = signature(w)
                if sig not in seen:
                    seen.add(sig)
                    break
            gold = solve(w)
            if gold != verify_id(w):
                raise ValueError(w)
            result.append(
                {
                    "uid": f"{split}-{len(result) + 1:04d}",
                    "world": w,
                    "prompt": render(w),
                    "gold": gold,
                    "kind": kind,
                }
            )
    return result


# New and old gates are frozen, independent of the pilot development set.
BATCH = 8
STEPS = {"short": 8, "normal": 96}
PARTS = {"train": (STEPS["normal"], 360), "new": (8, 11659), "old": (12, 11660)}


def _datasets():
    from lab.io_util import rows

    # Exclude scenes from the incident and from V1 training and checkpoint selection.
    seen = {INCIDENT}
    for part in ("sft", "dpo", "dev"):
        for item in rows(LAB / "runs" / "first" / "data" / f"{part}.jsonl"):
            seen.add(signature(item["world"]))
    sets = {"train": generate_set("train", *PARTS["train"], seen)}
    generate_set("dev", 8, 361, seen)  # Reserve pilot scenes. Never part of release metrics.
    for name in ("new", "old"):
        sets[name] = generate_set(name, *PARTS[name], seen)
    return sets


def prepare(run):
    """Build once from fixed seeds. Show training examples only."""
    from lab.io_util import sha

    data = Path(run) / "data"
    sets = _datasets()
    for split, items in sets.items():
        save_rows(data / f"{split}.jsonl", items)
    files = {split: sha(data / f"{split}.jsonl") for split in sets}
    examples = []
    for kind in ("reject", "edge", "accept", "unlimited"):
        item = next(x for x in sets["train"] if x["kind"] == kind)
        examples.append({k: item[k] for k in ("uid", "prompt", "gold", "kind")})
    report = {
        "counts": {s: len(d) for s, d in sets.items()},
        "digest": digest(files),
        "files": files,
        "examples": examples,
    }
    write(data / "manifest.json", report)
    return report


def check_data(run):
    from lab.io_util import read, sha

    folder = Path(run) / "data"
    manifest = read(folder / "manifest.json")
    files = {s: sha(folder / f"{s}.jsonl") for s in PARTS}
    if files != manifest["files"] or digest(files) != manifest["digest"]:
        raise ValueError("实验数据和生成时的清单不一致，请新建实验")
    return manifest["digest"]
