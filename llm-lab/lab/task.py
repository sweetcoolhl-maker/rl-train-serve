"""StorePick, a deliberately small Chinese text-to-JSON benchmark."""

import json
import re

LETTERS = "ABC"
LABELS = LETTERS + "N"
SERVICES = ("停车位", "充电桩", "露台", "包间", "儿童椅", "自提柜")
REPLY = re.compile(r'\{"id":"([ABCN])"\}')


def render(world, style=0):
    service, shops = world["service"], world["shops"]
    if style == 0:
        title = f'找有{service}且正在营业的最近门店。没有符合的选N。只返回{{"id":"编号"}}。'
    elif style == 1:
        title = f'需求：{service}。从营业且满足需求的店里选最近的，无解选N。只输出{{"id":"编号"}}。'
    elif style == 2:
        title = f'我需要{service}，哪家开着的店离我最近？找不到就用N。输出格式为{{"id":"编号"}}。'
    else:
        raise ValueError("未知模板")
    if "radius" in world:
        title = f"步行距离不得超过{world['radius']}米（含）。" + title
    lines = [title]
    for item in shops:
        idx, name, m = item["id"], item["name"], item["m"]
        opened = "营业" if item["open"] else "休息"
        has = ("有" if item["has"] else "无") + service
        if style == 2:
            lines.append(f"{idx} {name}，{m}米，{has}，{opened}")
        else:
            lines.append(f"{idx} {name} | {opened} | {has} | {m}米")
    return "\n".join(lines) + "\n答："


def solve(world):
    """Source of labels: filter candidates, then minimize travel distance."""
    valid = [
        s
        for s in world["shops"]
        if s["open"] and s["has"] and s["m"] <= world.get("radius", float("inf"))
    ]
    return min(valid, key=lambda s: s["m"])["id"] if valid else "N"


def verify_id(world):
    """Independent reward verifier: scan nearest to farthest, ignoring stored labels."""
    for s in sorted(world["shops"], key=lambda x: x["m"]):
        if "radius" in world and s["m"] > world["radius"]:
            return "N"
        if not s["open"]:
            continue
        if not s["has"]:
            continue
        return s["id"]
    return "N"


def reply(label):
    if label not in tuple(LABELS):
        raise ValueError(label)
    return json.dumps({"id": label}, separators=(",", ":"))


def parse(text):
    match = REPLY.fullmatch(text)
    return match[1] if match else None


def reward(world, text, ended):
    # No partial credit for syntax alone or explanations appended after the object.
    return float(ended and parse(text) == verify_id(world))


def category(world):
    n = sum(
        s["open"] and s["has"] and s["m"] <= world.get("radius", float("inf"))
        for s in world["shops"]
    )
    return ("none", "one", "compare", "compare")[n]


def demo_world():
    return {
        "service": "停车位",
        "shops": [
            {"id": "A", "name": "北桥", "m": 120, "open": False, "has": True},
            {"id": "B", "name": "云庭", "m": 450, "open": True, "has": True},
            {"id": "C", "name": "松溪", "m": 210, "open": True, "has": True},
        ],
    }
