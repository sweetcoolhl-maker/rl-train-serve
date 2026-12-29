"""Build the local StorePick datasets and starting adapters from a fresh clone."""

import argparse
import os
from pathlib import Path

from lab import data, limits
from lab.io_util import ROOT, read, sha, write

STAGES = ("cpt", "sft", "dpo", "dpo_slow", "warm")


def prepare(out: Path):
    plan = ROOT / "configs/full.json"
    cfg = read(plan)
    saved = out / "plan.json"
    if saved.exists():
        if read(saved) != cfg:
            raise ValueError("已有实验的配置不同，保留原文件。请在新克隆中初始化。")
    else:
        write(saved, cfg)
    folder = out / "data"
    if not (folder / "manifest.json").exists():
        data.make(out, cfg)
    data.audit(folder)
    limits.prepare(out)
    for name in ("data", "limits/data"):
        manifest = out / name / "manifest.json"
        print(f"已核对 {name}  {sha(manifest)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="准备工作台使用的合成数据与起点模型")
    parser.add_argument(
        "--data-only", action="store_true", help="仅生成和核验数据，无需联网或安装 MLX"
    )
    parser.add_argument(
        "--offline", action="store_true", help="要求本地基模缓存完整，不下载模型"
    )
    args = parser.parse_args()
    out = ROOT / "runs/first"
    prepare(out)
    if args.data_only:
        return

    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
    )
    from lab.fetch import fetch
    from lab.train import best_dir, run

    fetch(offline=args.offline)
    for stage in STAGES:
        # Studio V1 reads dpo_slow even when the normal DPO recipe passes.
        run(out, stage)
        chosen = best_dir(out, stage)
        info = read(out / stage / "stage.json")
        print(f"完成 {stage}  起点 {info['parent']}  选中 {chosen.name}", flush=True)
    print("工作台起点已就绪。请回到项目根目录启动工作台。")


if __name__ == "__main__":
    main()
