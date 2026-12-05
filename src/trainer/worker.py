"""torchrun-compatible training entry point: python -m src.trainer.worker JOB.json."""
import json
import math
import os
import random
import sys
from pathlib import Path

import torch
from torch import distributed as dist
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_state_dict, set_state_dict
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from src.data import read_samples
from src.logger import TrainingLogger
from src.loss.loss import compute_draft_loss
from src.modeling import build_draft_model
from src.trainer.target import Target


def capture_batch(target, rows, anchors, length, rank, batch_size):
    # Every TP rank executes the same global teacher batch. Each FSDP rank keeps
    # a different batch slice of the resulting replicated hidden states and labels.
    device = target.device
    size = max(map(len, rows))
    ids = torch.zeros((len(rows), size), dtype=torch.long, device=device)
    lengths = torch.tensor(list(map(len, rows)), device=device)
    for i, row in enumerate(rows):
        ids[i, :len(row)] = torch.tensor(row, device=device)
    attention = torch.arange(size, device=device) < lengths[:, None]
    features, logits, _ = target(ids, attention.long())
    local = slice(rank * batch_size, (rank + 1) * batch_size)
    anchor = torch.tensor(anchors[local], device=device)
    max_prefix = max(anchors[local])
    features = features[local, :max_prefix].contiguous()
    padding = torch.arange(max_prefix, device=device) >= anchor[:, None]
    positions = anchor[:, None] + torch.arange(length, device=device)
    valid = positions + 1 < lengths[local, None]
    batch = torch.arange(batch_size, device=device)[:, None]
    previous = ids[local][batch, positions.clamp(max=size - 1)]
    labels = ids[local][batch, (positions + 1).clamp(max=size - 1)]
    teacher = logits[local][batch, positions.clamp(max=size - 1)]
    return features, previous, padding, teacher, labels, valid


@torch.no_grad()
def verify_checkpoint(target, draft, row, length):
    # Greedy proposal and target verification on a fixed prompt, aligned at the anchor.
    anchor = max(1, len(row) // 2)
    prefix = torch.tensor([row[:anchor + 1]], device=target.device)
    features, _, _ = target(prefix)
    inputs = prefix[:, -1:].expand(-1, length)
    _, _, proposed = draft(features[:, :-1], inputs, generate=True)
    _, verified, _ = target(torch.cat([prefix, proposed], dim=1))
    matched = verified[:, anchor:anchor + length].argmax(-1).eq(proposed)
    accepted = int(matched.long().cumprod(-1).sum())
    return {"validation_accept_length": accepted, "validation_accept_rate": accepted / length}


def save(path, model, optim, payload, rank):
    weights, state = get_state_dict(model, optim, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    if rank == 0:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        try:
            torch.save(dict(**payload, model=weights, optimizer=state), temp)
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
    if dist.is_initialized():
        dist.barrier()


def run(cfg, rank, world, device):
    seed = cfg["seed"]
    torch.manual_seed(seed)
    logger = TrainingLogger(rank, cfg["gpus"], cfg["checkpoint_dir"])
    logger.emit("progress", message="加载目标模型并挂载隐藏层钩子", step=0)
    target = Target(cfg["model_path"], device, cfg.get("layer_ids"), tp=world > 1)
    samples = [r for r in read_samples(cfg["dataset_path"], target.tokenizer, cfg["max_length"]) if len(r) >= 3]
    if not samples:
        raise ValueError("训练集需要至少一条包含三个有效 token 的文本")
    # Keep one fixed example unseen during training when the dataset allows it.
    validation = samples.pop() if len(samples) > 1 else samples[0]
    length = cfg["draft_length"]
    architecture = dict(kind=cfg["draft"], vocab_size=target.vocab_size, target_width=target.hidden_size,
                        feature_width=len(target.layer_ids) * target.hidden_size, width=64,
                        length=length, layer_ids=target.layer_ids)
    model = build_draft_model(cfg["target"], architecture).to(device)
    if world > 1:
        model = FSDP(model, device_id=device, use_orig_params=True)
    optim = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    start = 0
    batch_size = cfg["batch_size"]
    global_batch = batch_size * world
    steps_per_epoch = math.ceil(len(samples) / global_batch)
    total = cfg["epochs"] * steps_per_epoch
    resume = cfg.get("resume")
    if resume:
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        if saved["architecture"] != architecture or saved["config"]["target"] != cfg["target"]:
            raise ValueError("断点的目标模型、隐藏层和草稿结构必须与当前配置一致")
        for key in ("dataset", "max_length", "batch_size", "seed"):
            if saved["config"][key] != cfg[key]:
                raise ValueError(f"恢复训练需要保持 {key} 一致")
        if len(saved["config"]["gpus"]) != world:
            raise ValueError("为保持数据游标一致，恢复训练需要相同的 GPU 数量")
        start = saved["step"]
        if start >= total:
            raise ValueError(f"断点已完成 {start} 步，请将 epochs 调高以继续训练")
        set_state_dict(model, optim, model_state_dict=saved["model"], optim_state_dict=saved["optimizer"],
                       options=StateDictOptions(full_state_dict=True))
        del saved

    logger.emit("progress", step=start, total=total, message="开始训练")
    for epoch in range(start // steps_per_epoch, cfg["epochs"]):
        order = list(range(len(samples)))
        random.Random(seed + epoch).shuffle(order)
        for offset in range(steps_per_epoch):
            step = epoch * steps_per_epoch + offset + 1
            if step <= start:
                continue
            first = offset * global_batch
            rows = [samples[order[j % len(order)]] for j in range(first, first + global_batch)]
            rng = random.Random(seed + step)
            anchors = [rng.randint(1, len(row) - 2) for row in rows]
            features, previous, padding, teacher, labels, valid = capture_batch(
                target, rows, anchors, length, rank, batch_size
            )
            draft_logits, confidence, _ = model(features, previous, padding)
            loss, correct, overlap, count = compute_draft_loss(
                draft_logits, teacher, labels, valid, confidence, cfg["loss_weights"], cfg["draft"].startswith("EAGLE")
            )
            optim.zero_grad(set_to_none=True)
            loss.backward()
            grad = model.clip_grad_norm_(1.0) if world > 1 else torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(loss) or not torch.isfinite(grad):
                raise ArithmeticError("训练出现非有限损失或梯度")
            lr = cfg["lr"] * (1 + math.cos(math.pi * (step - 1) / total)) / 2
            for group in optim.param_groups:
                group["lr"] = lr
            optim.step()
            if step == 1 or step % cfg["logging_steps"] == 0 or step == total:
                logger.log_metrics(step=step, total=total, epoch=epoch + 1, loss=loss, lr=lr,
                                   grad_norm=grad, correct=correct, overlap=overlap, count=count)
            else:
                logger.emit("progress", step=step, total=total)
            if step % cfg["checkpointing_steps"] == 0 or step == total:
                model.eval()
                metrics = verify_checkpoint(target, model, validation, length)
                model.train()
                path = Path(cfg["checkpoint_dir"]) / f"step-{step}.pt"
                save(path, model, optim, dict(architecture=architecture, config=cfg, step=step), rank)
                logger.emit("progress", step=step, total=total, checkpoint=str(path), **metrics,
                            message=f"已保存 {path.name}，验证接收长度 {metrics['validation_accept_length']}")
    logger.emit("result", step=total, total=total, checkpoint=str(path), **metrics)


def main():
    cfg = json.loads(Path(sys.argv[1]).read_text())
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl", device_id=device)
    try:
        run(cfg, rank, world, device)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
