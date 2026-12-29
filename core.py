"""Local single-user studio. The model server, exercises and original lab have separate state."""

import fcntl
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import rl_session
from gate import RULES, assess
from studio_paths import LAB, ROOT

DEFAULT = ROOT / "workspace"
FIRST = LAB / "runs/first/dpo_slow"
BASE = LAB / ".cache/Qwen3-0.6B-Base"
ACTIONS = (
    "reproduce",
    "prepare",
    "train",
    "evaluate",
    "deploy",
    "rollback",
    "restore",
    "predict",
    *rl_session.STEPS,
)
NAMES = [
    "复现用户反馈",
    "生成数据集",
    "训练候选模型",
    "新旧能力验收",
    "发布 V2",
    "回滚 V1",
    "恢复 V2",
    "调用模型服务",
    *rl_session.STEPS.values(),
]
ADAPTER = ("adapters.safetensors", "adapter_config.json")


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + "." + uuid.uuid4().hex)
    with tmp.open("w") as h:
        json.dump(data, h, ensure_ascii=False, allow_nan=False)
        h.flush()
        os.fsync(h.fileno())
    os.replace(tmp, path)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def world(m=180, limited=True):
    if (
        type(m) is not int
        or not 10 <= m <= 300
        or m % 10 != 0
        or m == 230
        or type(limited) is not bool
    ):
        raise ValueError(
            "南路门店的距离应在 10 到 300 米之间，按 10 米递增，避开与 A 相同的 230 米"
        )
    w = {
        "service": "儿童椅",
        "shops": [
            dict(id="A", name="白湾", open=True, has=True, m=230),
            dict(id="B", name="南路", open=True, has=True, m=m),
            dict(id="C", name="山苑", open=False, has=False, m=340),
        ],
    }
    if limited:
        w["radius"] = 80
    return w


def old_adapter():
    spec = read(FIRST / "stage.json")
    path = FIRST / spec["best"]
    if sha(path / ADAPTER[0]) != spec["sha256"]:
        raise ValueError("V1 原始权重有变化")
    return path


def identity(folder):
    return {k: sha(folder / k) for k in ADAPTER}


def foundation():
    lock = read(LAB / "configs/base.lock.json")
    return {
        k: lock["files"][k]["sha256"]
        for k in ("model.safetensors", "tokenizer.json", "config.json")
    }


def validate_base(state):
    if state["base"] != foundation():
        raise ValueError("基模清单和实验创建时不同")
    for file, expected in foundation().items():
        if sha(BASE / file) != expected:
            raise ValueError("缓存基模或词表与版本清单不符")


def verified(path, expected):
    if identity(path) != expected:
        raise ValueError("模型文件和验收时不同，请重新训练")
    return path


def release_path(run, state):
    path = run / "release"
    if not (path / "version.json").is_file():
        raise ValueError("本次实验的发布目录不完整，保留当前版本")
    card = read(path / "version.json")
    expected = dict(
        base=state["base"],
        source=state["source"],
        run=state["id"],
        dataset=state["data"]["files"],
        adapter=state["trained"]["files"],
        checks=state["evaluation"]["checks"],
        steps=state["trained"]["steps"],
    )
    if not all(card.get(k) == v for k, v in expected.items()):
        raise ValueError("发布记录与审批的模型不符")
    return verified(path, expected["adapter"])


def active_path(run, state):
    if state["base"] != foundation():
        raise ValueError("基模定义已更改")
    return (
        verified(old_adapter(), state["source"])
        if state["live"] == "V1"
        else release_path(run, state)
    )


def phase(s):
    return next(
        (
            i
            for i, k in enumerate(
                ["incident", "data", "trained", "evaluation", "published"]
            )
            if not s.get(k)
        ),
        5,
    )


def check_ready(s, a):
    if a not in ACTIONS:
        raise ValueError("未知操作")
    if a in rl_session.STEPS:
        return rl_session.check_step(s, a)
    if a in ACTIONS[:5] and phase(s) != ACTIONS.index(a):
        raise ValueError("请按当前实验的顺序操作")
    if a in ("deploy", "restore"):
        ev = s["evaluation"]
        if (
            not ev
            or not ev["passed"]
            or not assess(ev["rows"], ev["incident"])["passed"]
        ):
            raise ValueError("未通过验收，不可发布")
        if ev["files"] != s["trained"]["files"] or ev["rules"] != RULES:
            raise ValueError("验收条件或模型已更改")
    if a == "rollback" and s["live"] != "V2":
        raise ValueError("当前版本已经是 V1")
    if a == "restore" and (s["live"] != "V1" or not s["published"]):
        raise ValueError("请先完成首次发布")


def record(s, kind, label, **detail):
    s["events"].append(dict(time=stamp(), kind=kind, label=label, **detail))
    s["events"] = s["events"][-150:]


def init_state(uid):
    return dict(
        id=uid,
        created=stamp(),
        live="V1",
        base=foundation(),
        source=identity(old_adapter()),
        revision=0,
        incident=None,
        data=None,
        trained=None,
        evaluation=None,
        published=False,
        budget=None,
        events=[],
        calls=[],
        problem=None,
        history=[],
        job=None,
    )


def dump_projection(run, s):
    out = {**s, "phase": phase(s)}
    prog = run / "progress.json"
    if s["job"] and prog.exists():
        p = read(prog)
        if p["job"] == s["job"]["id"]:
            out["progress"] = p
    return out


class Studio:
    def __init__(self, space=DEFAULT):
        self.space = Path(space).resolve()
        self.space.mkdir(exist_ok=True, parents=True)
        self.file = self.space / "index.json"
        self.lock = threading.RLock()
        self.lease = (self.space / "studio.lock").open("a+")
        try:
            fcntl.flock(self.lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("同一工作区已打开，请使用之前的终端和页面")
        self.thread = None
        self.proc = None
        self.runs = (
            read(self.file) if self.file.exists() else {"active": None, "items": []}
        )
        if not self.runs["items"]:
            self.new()
        s = self.state()
        if s["job"]:
            s["problem"] = "上次操作被中断。已保留完成的阶段，请重新执行本步。"
            s["job"] = None
            s["revision"] += 1
            record(s, "error", s["problem"])
            self.save(s)

    def path(self):
        return self.space / self.runs["active"]

    def state(self):
        return read(self.path() / "state.json")

    def save(self, s):
        assert s["id"] == self.runs["active"]
        write(self.path() / "state.json", s)

    def new(self):
        uid = (
            "run-" + datetime.now().strftime("%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
        )
        s = init_state(uid)
        self.runs["active"] = uid
        self.runs["items"].insert(0, uid)
        record(s, "new", "创建实验，独立加载 V1")
        self.save(s)
        write(self.file, self.runs)

    def snapshot(self):
        with self.lock:
            s = dump_projection(self.path(), self.state())
            s["experiments"] = [
                {k: v[k] for k in ("id", "created", "budget", "live", "published")}
                for v in (
                    read(self.space / uid / "state.json") for uid in self.runs["items"]
                )
            ]
            return s

    def report(self, uid):
        """Serve a completed review by opaque ID, only for the selected experiment."""
        with self.lock:
            s = self.state()
            for r in [s.get("rl"), *s.get("rl_history", [])]:
                ref = r and r.get("review")
                if not ref or ref["id"] != uid:
                    continue
                file = (
                    self.path() / "grpo" / r["id"] / "reviews" / (ref["id"] + ".json")
                )
                if not file.is_file() or sha(file) != ref["sha256"]:
                    raise ValueError("评测记录缺失或摘要不符，请重新评测")
                result = read(file)
                m = result["manifest"]
                if (m["round_id"], m["rollout"], m["before"], m["after"]) != (
                    r["id"],
                    r["digest"],
                    r["files"],
                    r["trained"]["files"],
                ):
                    raise ValueError("复评报告与训练轮次不一致")
                return result
            raise ValueError("请切回报告所属实验")

    def launch(self, body):
        with self.lock:
            a = body.get("action")
            s = self.state()
            if body.get("run") != s["id"] or body.get("revision") != s["revision"]:
                raise ValueError("另一页面的操作已更新本实验，请刷新后重试")
            if s["job"]:
                if (
                    a == "pause"
                    and s["job"]["action"] == "train"
                    and s["budget"] == "normal"
                ):
                    write(self.path() / ("pause-" + s["job"]["id"]), {})
                    s["job"]["pause_requested"] = True
                    self.save(s)
                    return self.snapshot()
                raise ValueError("已有操作进行中，请等待本轮结束")
            if a == "new":
                self.new()
                return self.snapshot()
            if a == "switch":
                if body.get("target") not in self.runs["items"]:
                    raise ValueError("未知实验")
                self.runs["active"] = body["target"]
                write(self.file, self.runs)
                return self.snapshot()
            check_ready(s, a)
            if a == "train":
                if body.get("budget") not in ("short", "normal"):
                    raise ValueError("选择训练预算")
                if s["budget"] and s["budget"] != body["budget"]:
                    raise ValueError("更换预算请另开实验")
                s["budget"] = body["budget"]
            q = {}
            if a == "predict":
                q = world(body.get("meters", 180), body.get("limited", True))
            job = dict(
                id=uuid.uuid4().hex[:12],
                action=a,
                title=NAMES[ACTIONS.index(a)],
                started=time.time(),
                world=q,
            )
            if a == "rl_sample":
                job["settings"] = rl_session.settings(body, s)
            s["problem"] = None
            s["job"] = job
            s["revision"] += 1
            record(s, "start", job["title"], job=job["id"])
            self.save(s)
            self.thread = threading.Thread(
                target=self.execute, args=(job, self.path()), daemon=False
            )
            self.thread.start()
            return self.snapshot()

    def execute(self, job, path):
        started = time.monotonic()
        error = None
        try:
            with (path / "jobs.log").open("a") as log:
                env = dict(
                    os.environ,
                    HF_HUB_OFFLINE="1",
                    HF_HUB_DISABLE_TELEMETRY="1",
                    TOKENIZERS_PARALLELISM="false",
                    PYTHONDONTWRITEBYTECODE="1",
                )
                self.proc = subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        str(ROOT / "worker.py"),
                        str(path),
                        job["id"],
                    ],
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    cwd=ROOT,
                    pass_fds=(self.lease.fileno(),),
                    start_new_session=True,
                )
                rc = self.proc.wait()
                self.proc = None
            if rc:
                tail = (path / "jobs.log").read_text(errors="replace").splitlines()
                raise RuntimeError(tail[-1][-190:] if tail else "任务被中断")
            out = read(path / (job["id"] + ".json"))
        except Exception as exc:
            error = str(exc)
        with self.lock:
            s = self.state()
            if not s["job"] or s["job"]["id"] != job["id"]:
                return
            elapsed = round(time.monotonic() - started, 2)
            if not error:
                a = job["action"]
                if a in rl_session.STEPS:
                    if a == "rl_sample" and s.get("rl"):
                        s["rl_history"] = [s["rl"], *s.get("rl_history", [])][:8]
                    s["rl"] = out
                if a == "train" and out.get("paused"):
                    s["paused"] = out
                    job["title"] = "已在第 " + str(out["step"]) + " 步暂停"
                elif a in ACTIONS[:4]:
                    if a == "train":
                        s["paused"] = None
                    s[
                        ["incident", "data", "trained", "evaluation"][ACTIONS.index(a)]
                    ] = out
                if a in ("deploy", "restore", "rollback"):
                    s["live"] = out["version"]
                    s["published"] = True
                    s["history"].append(
                        dict(
                            version=s["live"],
                            when=stamp(),
                            action=a,
                            smoke=out["output"],
                        )
                    )
                if a in ("predict", "deploy", "rollback", "restore", "reproduce"):
                    s["calls"].insert(
                        0, dict(**out, when=stamp(), action=a, seconds=elapsed)
                    )
                    s["calls"] = s["calls"][:50]
            s["job"] = None
            s["revision"] += 1
            s["problem"] = error
            record(
                s,
                "error" if error else "done",
                job["title"],
                job=job["id"],
                seconds=elapsed,
                version=s["live"],
                error=error,
            )
            self.save(s)

    def wait(self, job, timeout=120):
        self.thread.join(timeout)
        with self.lock:
            s = self.state()
            item = self.path()
            if s["job"] or s["problem"] or s["events"][-1].get("job") != job["id"]:
                raise ValueError(s["problem"] or "状态有更新，请查看平台调用记录")
            return read(item / (job["id"] + ".json"))
