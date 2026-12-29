"""Each invocation loads actual local weights, so a staged deployment is tested cold."""

import os
import shutil
import sys
import time
from pathlib import Path

from core import (
    ADAPTER,
    LAB,
    active_path,
    check_ready,
    identity,
    old_adapter,
    read,
    release_path,
    sha,
    stamp,
    validate_base,
    verified,
    world,
    write,
)
from gate import assess

sys.path.insert(0, str(LAB))
from lab.task import render, solve

import engine
import rl_session


class Pause(Exception):
    pass


def run_job(run, job_id):
    s = read(run / "state.json")
    job = s["job"]
    if job is None or job["id"] != job_id:
        raise ValueError("该次尝试已经失效")
    a = job["action"]
    check_ready(s, a)

    def notify(data):
        write(run / "progress.json", {**data, "job": job_id, "time": stamp()})
        if (
            a == "train"
            and data.get("step")
            and data["step"] < data["total"]
            and (run / ("pause-" + job_id)).exists()
        ):
            if (
                run / "checkpoints" / ("step-%05d" % data["step"]) / "checkpoint.json"
            ).exists():
                raise Pause(data)

    def track(m):
        notify({"message": m})

    def infer(path, w, version):
        start = time.monotonic()
        x = engine.predict(path, w)
        if x["gold"] != solve(w):
            raise ValueError("输入与评分不符")
        return dict(
            version=version,
            world=w,
            prompt=render(w),
            output=x,
            seconds_to_answer=round(time.monotonic() - start, 3),
        )

    def smoke():
        x = infer(release_path(run, s), world(), "V2")
        if (
            x["output"]["prediction"] != "N"
            or x["output"]["raw"] != s["evaluation"]["incident"]["raw"]
        ):
            raise ValueError("发布前独立加载未通过，继续服务 V1")
        return x

    track("核对基模和当前权重")
    if a not in ("prepare", "rl_reward", "rl_relative"):
        validate_base(s)
    if a in rl_session.STEPS:
        return rl_session.job(run, s, track)
    if a == "restore":
        return smoke()
    if a in ("predict", "reproduce"):
        w = job["world"] if a == "predict" else world()
        return infer(active_path(run, s), w, s["live"])
    if a == "prepare":
        track("生成训练样本并隔离验收题")
        data = engine.prepare(run)
        data["files"] = {
            k: sha(run / "data" / k)
            for k in ("train.jsonl", "old.jsonl", "new.jsonl", "manifest.json")
        }
        return data
    if a == "rollback":
        x = infer(verified(old_adapter(), s["source"]), world(), "V1")
        if x["output"]["raw"] != s["incident"]["output"]["raw"]:
            raise ValueError("V1 重载结果异常，保留当前版本")
        return x
    verified(old_adapter(), s["source"])
    if any(sha(run / "data" / name) != v for name, v in s["data"]["files"].items()):
        raise ValueError("训练或验收数据有变动，请另开实验")
    if a == "train":
        track("加载 V1，准备训练优化器")
        try:
            info = engine.train(run, s["budget"], notify)
        except Pause as e:
            return dict(paused=True, **e.args[0])
        info["files"] = identity(run / "adapter")
        if info["files"] == s["source"]:
            raise ValueError("权重未更新")
        return info
    candidate = verified(run / "adapter", s["trained"]["files"])
    if a == "evaluate":
        track("在相同的验收集上分别运行 V1 和候选版")
        info = engine.evaluate(run, notify)
        rows = info["rows"]
        for key in ("new", "old"):
            if sum(r["split"] == key for r in rows) != s["data"]["counts"][key]:
                raise ValueError("验收题数不符")
        track("复测用户原始反馈")
        incident = engine.predict(candidate, world())
        return dict(
            rows=rows,
            incident=incident,
            files=identity(candidate),
            **assess(rows, incident),
        )
    if a == "deploy":
        track("独立加载发布目录，检查原问题")
        dst = run / "release"
        if not dst.exists():
            staging = run / ("staging-" + job_id)
            staging.mkdir()
            for k in ADAPTER:
                shutil.copyfile(candidate / k, staging / k)
            write(
                staging / "version.json",
                dict(
                    base=s["base"],
                    source=s["source"],
                    run=s["id"],
                    dataset=s["data"]["files"],
                    adapter=s["trained"]["files"],
                    checks=s["evaluation"]["checks"],
                    built=stamp(),
                    steps=s["trained"]["steps"],
                ),
            )
            verified(staging, s["trained"]["files"])
            os.rename(staging, dst)
        return smoke()
    raise ValueError(a)


if __name__ == "__main__":
    path = Path(sys.argv[1])
    job = sys.argv[2]
    write(path / (job + ".json"), run_job(path, job))
