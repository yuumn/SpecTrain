# SpecTrain

SpecTrain 在单机上训练和评测推测解码草稿模型。网页和命令行共用参数校验、FIFO 队列、检查点和历史记录。目标模型冻结，训练只更新草稿模型。

## 启动

在包含 `SpecTrain/` 的目录执行：

```bash
./run_spectrain.sh
```

浏览器打开终端打印的地址，默认是 `http://127.0.0.1:7860`。脚本激活 `SpecTrain/.venv`，按 `requirements.txt` 检查并安装依赖，注册 `spectrain` 命令，再启动网页。可用 `./run_spectrain.sh --port 7861` 指定端口。运行训练需要 CUDA 版 PyTorch 和 NVIDIA GPU。服务默认仅监听本机。

## 训练与续训

网页「训练工作台」默认选择 Qwen3-4B、EAGLE3 和随附的训练集。提交后可在任务详情中看进度、各步指标和每个 rank 的显存。训练进程每隔指定步数及结束时写入检查点。CLI 也可从 SpecTrain 目录执行：

```bash
source .venv/bin/activate
spectrain train --target Qwen3-4B --draft DSpark --dataset train-example.jsonl \
  --gpus 0 1 --epochs 1 --lr 0.0001 --logging-steps 1 --checkpointing-steps 100 \
  --loss-weights '{"ce":1,"confidence_loss":0.1}'
```

启动 WebUI 时，CLI 将任务提交给同一队列并返回任务 ID。独立使用 CLI 时，命令在终端运行至任务结束。可用 `--config FILE.json` 加载参数，用命令行选项覆盖文件中的字段。`spectrain train --help` 和 `spectrain eval --help` 列出所有选项。

检查点位于 `checkpoints/<任务ID>/step-<步数>.pt`，保存草稿结构、权重、AdamW 状态、训练配置与全局步数。继续训练可在网页「恢复训练检查点」选择文件，或向同一训练命令添加 `--resume <文件路径>` 并增加 `--epochs`。恢复时保持模型结构、数据集、序列长度、每卡批量、卡数和种子一致。

## 查看训练日志

在「训练工作台 → 任务队列」点击正在运行的任务，或在「训练记录」打开历史任务详情。曲线按真实训练步数展示 loss、学习率、梯度范数、accuracy、accept_rate 和各 rank 显存。显存按 rank 标明对应的物理 GPU 编号，数值为采样时 PyTorch 在该 rank 上已分配的显存（MiB）。第 1 步、每个 `logging_steps` 间隔和最后一步记录指标；网页约每 2.5 秒读取新增样本。

运行队列的终端逐条打印训练指标，同一份采样实时保存到 `.cache/train_history/<任务ID>/events.jsonl`。可用 `tail -f` 跟踪该文件中的指标及运行消息。直接用 `python -m src.trainer.worker` 或 `torchrun` 启动独立训练时，rank 0 将 JSONL 保存到配置的检查点目录下的 `events.jsonl`。

## 评测

在「模型评测」选择检查点、一个或多个评测集和 GPU，按任务提交。命令行也可执行：

```bash
# 使用最近保存的检查点
checkpoint=$(find checkpoints -type f -name 'step-*.pt' -printf '%T@ %p\n' | sort -nr | head -1 | cut -d' ' -f2-)
src/scripts/eval.sh --checkpoint "$checkpoint" --gpus 0 \
  --temperature 0.7 --top-p 0.9 --max-new-tokens 32
```

温度为 0 时用贪心验证，大于 0 时使用目标与草稿经过温度和 top-p 处理后的概率做拒绝采样，在首次拒绝时从归一化的正残差分布中采样。多卡评测用 Transformers/Accelerate 在选定的可见设备上分配目标模型，卡数可以为任意正整数。

评测报告按数据集记录以下统计：

| 指标 | 计算方式 |
| --- | --- |
| 平均接收长度 | 接收的草稿 token 总数 ÷ 起草轮数 |
| 接收率 | 接收的草稿 token 总数 ÷ 实际提出的草稿 token 总数 |
| 第 k 个位置的接收率 | 成功接收至第 k 位的轮数 ÷ 提出第 k 位的轮数 |

目标模型产生的首个 token、纠正 token 和整块通过后的奖励 token 均不计入草稿接收数。训练面板中的 accuracy 为草稿与目标的 argmax 一致率，accept_rate 为两者预测分布重叠质量的平均值。每次保存检查点还会在固定提示上做贪心前缀验证。

## 模型和数据

内置五种目标模型预设：Qwen3-4B、Qwen3-8B、Qwen3-14B、Qwen3.8-27B、Qwen3.6-35B-A3B。默认从 `/home/yeh/workspace/icml/models/Qwen` 查找完整权重，其他位置可设置 `SPECTRAIN_MODEL_DIR`，也可向 CLI 的 `--target` 直接传本地目录。缺少内置目标权重时从 ModelScope 下载至 `.cache/models/`。

EAGLE3 和 EAGLE3.1 使用多层目标特征与递归起草，EAGLE3.1 使用 RMSNorm；DFlash 用并行掩码槽预测；DFlash2 增加因果卷积和候选重排；DSpark 增加前驱 token 条件化和置信度头。五种草稿均为本框架的紧凑实现，默认宽度为 64，使用项目自身的检查点格式。支持 CE、D-PACE、分布 L1 和 DSpark 置信度损失按权重组合。

每种目标模型在 `src/modeling/` 下有独立的 Python 包。例如，Qwen3-4B 的 DSpark 架构定义在 `src/modeling/qwen3_4b/dspark.py`。每个包均包含 `eagle3.py`、`eagle3_1.py`、`dflash.py`、`dflash2.py` 和 `dspark.py`。公共解码层和起草循环位于 `common.py`。训练和评测都通过 `build_draft_model(target, architecture)` 构建草稿；旧检查点从训练配置读取目标名称。对于本地权重目录，框架会读取配置识别内置目标模型，其他兼容的本地模型使用 Qwen3-4B 包中的通用草稿结构，词表和特征维度取自实际模型。

内置 JSONL 示例位于 `datasets/`。在数据集管理页输入 ModelScope 的 `组织/仓库` 下载数据，训练集与评测集分别缓存于 `.cache/train_datasets/` 和 `.cache/eval_datasets/`。CLI 也可传本地文件或目录。支持 JSONL、JSON 和 Parquet，记录可使用 `text`、`messages`、ShareGPT `conversations`、提示与回答或 `input_ids`。对话评测截至最后一条用户消息。预处理后的 token 序列缓存在 `.cache/preprocessed/`。

## 源码结构

| 目录 | 实现 |
| --- | --- |
| `src/config`、`src/cli` | 模型预设、参数校验、统一任务队列、CLI 和工作进程启动 |
| `src/data` | 数据发现、ModelScope 下载、对话模板和分词缓存 |
| `src/modeling` | 草稿架构注册、按目标模型划分的实现及共享解码层 |
| `src/loss` | 交叉熵、D-PACE、L1 和置信度损失的计算与加权 |
| `src/trainer` | 冻结目标模型加载、层钩子、在线提取隐藏状态、反向传播、梯度裁剪、AdamW、余弦学习率和断点续训 |
| `src/eval`、`benckmark` | 检查点评测、分位置统计、独立 benchmark 入口 |
| `src/logger`、`src/utils` | 日志与状态落盘、GPU 发现 |
| `src/webui`、`src/scripts` | 本地 HTTP 服务、中文控制台、训练和评测示例脚本 |

训练支持 1、2、4、8 张 GPU。多卡模式由 torchrun 启动各个 rank，目标模型采用 Transformers 张量并行。相同的全局输入经过目标层钩子后，每个 rank 选取相应的批量切片，交给 FSDP 草稿模型。可用 `--layer-ids 1 8 16` 指定从零开始的层号。每个训练作业在数据充足时留出一条样本用于保存前验证。

训练和评测历史分别存储于 `.cache/train_history/`、`.cache/eval_history/`；每个任务有状态文件、已解析配置及完整 JSONL 事件流。正常关闭服务会中断正在执行的任务，队列中尚未开始的任务在重启后继续。单测可用 `python -m unittest discover -s tests` 运行。
