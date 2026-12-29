# 为 RL Train & Serve 准备本地模型和 StorePick 示例

以下命令都从项目内的 `llm-lab/` 运行。使用 Python 3.12。完整训练需要 Apple Silicon Mac、Metal 和 curl。

## 先检查数据

```sh
python3.12 bootstrap.py --data-only
```

此命令只用 Python 标准库，按固定种子在 `runs/first/` 生成门店任务与距离任务的数据集，检查重复、标签和文件摘要。再次执行会复核已有数据。它不会下载模型或启动训练。要在本机调用模型，还需完成下面的准备。

## 准备本机模型

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -c requirements-mac.lock 'mlx-lm[train]' tokenizers numpy
.venv/bin/python bootstrap.py
```

安装命令将原环境的依赖锁文件用作版本约束，仅安装训练所需的包及其依赖。引导脚本先检查数据，再从 Hugging Face 下载公开的 Qwen3-0.6B-Base 文件到 `.cache/`，其中权重约 1.2 GB。仓库版本、文件大小与 SHA-256 由 [configs/base.lock.json](configs/base.lock.json) 固定。已有完整缓存时可运行 `.venv/bin/python bootstrap.py --offline`。

脚本按 [configs/full.json](configs/full.json) 依次运行领域续训、监督微调、常规 DPO、低学习率 DPO 和距离任务短监督微调。工作台 V1 取低学习率 DPO 的开发集最佳检查点。距离任务的起点由 [lab/train.py](lab/train.py) 根据开发集选出。不同设备的选步和分数可能不同。实际选择见各阶段的 `stage.json`。

训练中断后重新执行同一命令即可检查已完成阶段，并从最近的完整检查点继续。请避免同时运行多个初始化进程。完成后回到工作台根目录启动。模型、训练日志和检查点均留在本机。
