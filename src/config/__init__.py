"""Shared defaults and validation for the CLI, the queue and the dashboard."""
import math
from pathlib import Path

from src.modeling import DRAFTS, TARGETS

ROOT = Path(__file__).resolve().parents[2]
LOSSES = ["ce", "d_pace", "l1", "confidence_loss"]
PRESETS = {
    name: {"max_length": length, "batch_size": 1, "draft_length": 4}
    for name, length in zip(TARGETS, [512, 512, 384, 256, 256])
}


def settings():
    train = dict(target=TARGETS[0], draft=DRAFTS[0], dataset="train-example.jsonl",
                 lr=0.0001, epochs=1, logging_steps=1, checkpointing_steps=100,
                 checkpoint_dir=str(ROOT / "checkpoints"), resume="", loss_weights={"ce": 1.0},
                 gpus=[0], seed=42, layer_ids=None, **PRESETS[TARGETS[0]])
    evaluate = dict(checkpoint="", datasets=["eval-example.jsonl"], temperature=0.0,
                    top_p=1.0, max_new_tokens=32, max_length=256, gpus=[0], seed=42)
    return dict(targets=TARGETS, drafts=DRAFTS, losses=LOSSES, presets=PRESETS,
                defaults=dict(train=train, eval=evaluate))


def _integer(value, field, minimum):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{field} 必须是大于等于 {minimum} 的整数")


def _number(value, field):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError(f"{field} 必须是有限数值")
    return value


def _text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} 不能为空")
    return value.strip()


def _checkpoint(value, field):
    path = Path(_text(value, field)).expanduser()
    if path.suffix != ".pt" or not path.is_file():
        raise ValueError(f"{field} 需要指向已有的 SpecTrain .pt 检查点文件：{path}")
    return str(path.resolve())


def validate(kind, payload, gpu_ids=None):
    from src.data import local_model, validate_dataset

    if kind not in {"train", "eval"} or not isinstance(payload, dict):
        raise ValueError("需要 train 或 eval 任务配置")
    config = settings()["defaults"][kind]
    if extra := payload.keys() - config.keys():
        raise ValueError(f"未知参数：{', '.join(sorted(extra))}")
    if kind == "train":
        target = _text(payload.get("target", config["target"]), "target")
        if target not in TARGETS:
            path = local_model(target)
            if path is None:
                raise ValueError("请选择支持的目标模型或包含配置和权重的本地模型目录")
            target = str(path)
        config.update(PRESETS.get(target, {}))
    config.update(payload)
    gpus = config["gpus"]
    if not isinstance(gpus, list) or not gpus:
        raise ValueError("至少选择一张 GPU")
    for gpu in gpus:
        _integer(gpu, "GPU 编号", 0)
    if len(set(gpus)) != len(gpus) or (gpu_ids is not None and not set(gpus).issubset(gpu_ids)):
        raise ValueError("GPU 编号不可重复，并且必须是当前可用设备")
    if kind == "train" and len(gpus) not in (1, 2, 4, 8):
        raise ValueError("训练支持 1、2、4 或 8 张 GPU")
    _integer(config["seed"], "seed", 0)
    if config["seed"] >= 2**63:
        raise ValueError("seed 需要小于 2^63")
    _integer(config["max_length"], "max_length", 3 if kind == "train" else 2)
    if kind == "eval":
        config["checkpoint"] = _checkpoint(config["checkpoint"], "checkpoint")
        datasets = config["datasets"]
        if not isinstance(datasets, list) or not datasets:
            raise ValueError("至少选择一个评测数据集")
        config["datasets"] = [validate_dataset(kind, _text(item, "datasets")) for item in datasets]
        if len(set(config["datasets"])) != len(config["datasets"]):
            raise ValueError("评测数据集不可重复")
        _integer(config["max_new_tokens"], "max_new_tokens", 1)
        if _number(config["temperature"], "temperature") < 0:
            raise ValueError("temperature 必须大于等于 0")
        if not 0 < _number(config["top_p"], "top_p") <= 1:
            raise ValueError("top_p 必须在 (0, 1] 范围内")
        return config

    config["target"] = target
    config["dataset"] = validate_dataset(kind, _text(config["dataset"], "dataset"))
    if config["draft"] not in DRAFTS:
        raise ValueError("未知的草稿模型")
    layer_ids = config["layer_ids"]
    if layer_ids is not None:
        if not isinstance(layer_ids, list) or not layer_ids:
            raise ValueError("layer_ids 需要是一个非空的层编号列表")
        for index in layer_ids:
            _integer(index, "layer_ids", 0)
        if len(set(layer_ids)) != len(layer_ids):
            raise ValueError("layer_ids 含重复层编号")
    for field in ("epochs", "logging_steps", "checkpointing_steps", "batch_size", "draft_length"):
        _integer(config[field], field, 1)
    if config["draft_length"] >= config["max_length"]:
        raise ValueError("draft_length 必须小于 max_length")
    if _number(config["lr"], "lr") <= 0:
        raise ValueError("学习率必须大于 0")
    weights = config["loss_weights"]
    if not isinstance(weights, dict) or not weights or set(weights) - set(LOSSES):
        raise ValueError("请选择支持的损失项")
    for loss, weight in weights.items():
        if _number(weight, loss) < 0:
            raise ValueError("损失权重不能为负数")
    if not any(weights.values()):
        raise ValueError("至少一项损失权重必须大于 0")
    if weights.get("confidence_loss") and config["draft"] != "DSpark":
        raise ValueError("confidence_loss 仅适用于 DSpark")
    output = Path(_text(config["checkpoint_dir"], "checkpoint_dir")).expanduser()
    if output.exists() and not output.is_dir():
        raise ValueError("checkpoint_dir 需要指向目录")
    config["checkpoint_dir"] = str(output.resolve())
    if config["resume"] is not None and config["resume"] != "":
        config["resume"] = _checkpoint(config["resume"], "resume")
    return config
