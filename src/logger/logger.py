"""Persist job events as JSONL and expose training samples to the terminal and WebUI."""
import json
import os
from datetime import datetime, timezone
from pathlib import Path


def atomic_json(path: Path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(temp, path)


def _metric_line(event):
    fields = [f"[{event['time']}]" if "time" in event else "[train]",
              f"step={event['step']}/{event.get('total', '?')}"]
    for key in ("loss", "lr", "grad_norm", "accuracy", "accept_rate"):
        if key in event:
            value = event[key]
            fields.append(f"{key}={value:.6g}" if value is not None else f"{key}=—")
    devices = event.get("gpu_ids", [])
    for rank, memory in enumerate(event.get("memory_mb", [])):
        device = f"/gpu{devices[rank]}" if rank < len(devices) else ""
        fields.append(f"rank{rank}{device}={memory:.1f}MiB")
    return "  ".join(fields)


def append_event(path: Path, event, *, terminal_json=False):
    line = json.dumps(event, ensure_ascii=False, allow_nan=False)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
    if event.get("type") == "metric" and not terminal_json:
        print(_metric_line(event), flush=True)
    else:
        print(line, flush=True)


def recent_events(path: Path, limit=500):
    """Read only the tail needed for the detail panel, even on a long run."""
    if not path.is_file():
        return []
    chunks = []
    with path.open("rb") as stream:
        offset = stream.seek(0, os.SEEK_END)
        newlines = 0
        while offset and newlines <= limit:
            size = min(offset, 65536)
            offset -= size
            stream.seek(offset)
            chunk = stream.read(size)
            chunks.append(chunk)
            newlines += chunk.count(b"\n")
    lines = b"".join(reversed(chunks)).split(b"\n")[:-1]
    return [json.loads(line) for line in lines[-limit:]]


def metric_page(path: Path, cursor: int):
    """Return completed metric records and the next byte offset in the append-only log."""
    if cursor < 0:
        raise ValueError("日志游标不能为负数")
    metrics = []
    if not path.is_file():
        if cursor:
            raise ValueError("日志游标超出文件范围")
        return dict(metrics=[], cursor=0, has_more=False)
    with path.open("rb") as stream:
        end = stream.seek(0, os.SEEK_END)
        if cursor > end:
            raise ValueError("日志游标超出文件范围")
        if cursor:
            stream.seek(cursor - 1)
            if stream.read(1) != b"\n":
                raise ValueError("日志游标必须位于记录边界")
        stream.seek(cursor)
        page_end = min(end, cursor + 1024 * 1024)
        while cursor < page_end and len(metrics) < 1000:
            line = stream.readline()
            if not line.endswith(b"\n"):
                # A concurrent append may not have finished writing its final line.
                return dict(metrics=metrics, cursor=cursor, has_more=False)
            cursor = stream.tell()
            event = json.loads(line)
            if event.get("type") == "metric":
                metrics.append(event)
    return dict(metrics=metrics, cursor=cursor, has_more=cursor < end)


class TrainingLogger:
    def __init__(self, rank, gpu_ids, checkpoint_dir):
        self.rank = rank
        self.gpu_ids = gpu_ids
        self.log_path = None
        if rank == 0 and os.environ.get("SPECTRAIN_QUEUE_WORKER") != "1":
            self.log_path = Path(checkpoint_dir) / "events.jsonl"
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, kind, **fields):
        if self.rank != 0:
            return
        event = dict(type=kind, **fields)
        if self.log_path is None:
            # The job queue timestamps, prints and persists this stdout event.
            print(json.dumps(event, ensure_ascii=False, allow_nan=False), flush=True)
        else:
            event["time"] = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
            append_event(self.log_path, event, terminal_json=True)

    def log_metrics(self, *, step, total, epoch, loss, lr, grad_norm, correct, overlap, count):
        """All ranks enter once per log step; memory_mb follows process-group rank order."""
        import torch
        from torch import distributed as dist

        with torch.no_grad():
            device = loss.device
            memory_mb = torch.cuda.memory_allocated(device) / 2**20 if device.type == "cuda" else 0
            memory = torch.tensor(memory_mb, dtype=torch.float32, device=device)
            sample = torch.stack((loss.float(), correct, overlap, count, memory))
            samples = [sample]
            if dist.is_initialized():
                samples = [torch.empty_like(sample) for _ in range(dist.get_world_size())]
                dist.all_gather(samples, sample)
            if self.rank == 0:
                samples = torch.stack(samples).cpu()
                summed_loss, hits, overlap_sum, tokens = samples[:, :4].sum(dim=0).tolist()
                self.emit("metric", step=step, total=total, epoch=epoch, loss=summed_loss / len(samples),
                          lr=lr, grad_norm=grad_norm.item(), accuracy=hits / tokens if tokens else None,
                          accept_rate=overlap_sum / tokens if tokens else None,
                          gpu_ids=self.gpu_ids, memory_mb=samples[:, 4].tolist())
