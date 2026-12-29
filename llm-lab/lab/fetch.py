"""Fetch public files from the pinned upstream revision. Never loads remote code."""

import argparse
import subprocess

from .io_util import BASE, REV, ROOT, UPSTREAM, read, sha


def fetch(offline=False):
    meta = read(ROOT / "configs/base.lock.json")
    if (meta["repo"], meta["revision"]) != (UPSTREAM, REV):
        raise ValueError("基模标识与锁文件不一致")
    BASE.mkdir(parents=True, exist_ok=True)
    for filename, spec in meta["files"].items():
        if "/" in filename or filename.startswith("."):
            raise ValueError(filename)
        path = BASE / filename

        def ok(p):
            return p.is_file() and p.stat().st_size == spec["size"] and sha(p) == spec["sha256"]

        if not ok(path):
            if path.exists():
                raise ValueError(f"{path} 与锁文件不一致，保留原件，移开后再试")
            temp = path.with_suffix(path.suffix + ".part")
            if not ok(temp):
                if offline:
                    raise FileNotFoundError(f"缺少已校验文件 {path}，请先运行 ./lab.sh fetch")
                if temp.exists() and temp.stat().st_size >= spec["size"]:
                    raise ValueError(f"未通过校验，请移开 {temp} 后重试")
                url = f"https://huggingface.co/{UPSTREAM}/resolve/{REV}/{filename}?download=true"
                subprocess.run(
                    [
                        "curl",
                        "-fL",
                        "--proto",
                        "=https",
                        "--proto-redir",
                        "=https",
                        "--retry",
                        "3",
                        "--connect-timeout",
                        "20",
                        "-C",
                        "-",
                        "--output",
                        str(temp),
                        url,
                    ],
                    check=True,
                )
                if not ok(temp):
                    raise ValueError(f"{filename} 大小或 SHA-256 不符")
            temp.replace(path)
        print(f"✓ {filename}  {spec['size']:,} bytes  {spec['sha256'][:12]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    fetch(**vars(parser.parse_args()))
