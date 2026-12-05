"""Local catalogs and resumable ModelScope downloads for training and evaluation."""
import fcntl
import json
import os
import re
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from src.config import ROOT, TARGETS
from .samples import data_files, read_samples

CACHE = ROOT / ".cache"
EXAMPLES = ROOT / "datasets"
REPO_ID = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*/[A-Za-z0-9_-][A-Za-z0-9_.-]*")


def _dataset_dir(kind):
    if kind not in ("train", "eval"):
        raise ValueError("数据集用途必须为 train 或 eval")
    return CACHE / f"{kind}_datasets"


def list_datasets(kind):
    base = _dataset_dir(kind)
    paths = {p.name: p for p in EXAMPLES.glob("*.jsonl")
             if not p.name.startswith("eval-" if kind == "train" else "train-")}
    if base.is_dir():
        for entry in base.iterdir():
            if entry.name.startswith("."):
                continue
            published = sorted(entry.glob("*/.spectrain-ready")) if entry.is_dir() else []
            if published:
                paths.update((p.parent.relative_to(base).as_posix(), p.parent) for p in published)
            elif data_files(entry):
                paths[entry.name] = entry
    return [dict(name=name, path=str(path), size=sum(f.stat().st_size for f in data_files(path)))
            for name, path in sorted(paths.items())]


def catalog(kind):
    return [row["name"] for row in list_datasets(kind)]


def _has_weights(path):
    if not (path / "config.json").is_file():
        return False
    for index in ["model.safetensors.index.json", "pytorch_model.bin.index.json"]:
        if (path / index).is_file():
            try:
                shards = set(json.loads((path / index).read_text())["weight_map"].values())
            except (ValueError, KeyError, TypeError):
                return False
            return bool(shards) and all((path / shard).is_file() for shard in shards)
    return (path / "model.safetensors").is_file() or (path / "pytorch_model.bin").is_file()


def local_model(target):
    explicit = Path(target).expanduser()
    if _has_weights(explicit):
        return explicit.resolve()
    if target in TARGETS:
        external = Path(os.environ.get("SPECTRAIN_MODEL_DIR", "/home/yeh/workspace/icml/models/Qwen"))
        for path in (external / target, CACHE / "models" / "Qwen" / target):
            if _has_weights(path):
                return path.resolve()
    return None


@contextmanager
def _lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def _callbacks(progress):
    from modelscope.hub.callback import ProgressCallback

    lock = threading.Lock()

    class ReportFile(ProgressCallback):
        def __init__(self, filename, file_size):
            super().__init__(filename, file_size)
            self.done = 0
            self.previous = 0

        def update(self, size):
            with lock:
                self.done += size
                now = time.monotonic()
                if now - self.previous >= 0.5:
                    self.report()
                    self.previous = now

        def report(self):
            progress(dict(message=f"下载 {self.filename}", downloaded=self.done,
                          total=self.file_size, filename=self.filename))

        def end(self):
            with lock:
                self.report()

    return [ReportFile]


def _download(repo_id, base, model, progress):
    if not isinstance(repo_id, str) or not REPO_ID.fullmatch(repo_id):
        raise ValueError("请输入完整的 ModelScope 仓库名，例如 Qwen/Qwen3-4B")
    final = base / repo_id
    stage = base / ".downloads" / repo_id
    with _lock(stage.with_name(stage.name + ".lock")):
        valid = _has_weights if model else data_files
        if final.is_dir() and valid(final):
            (final / ".spectrain-ready").touch(exist_ok=True)
            return final
        # Adopt an existing incomplete cache in place of starting over. Failed
        # SDK jobs already live in the hidden staging tree and resume there.
        if final.is_dir() and not stage.exists():
            final.rename(stage)
        from modelscope.hub.snapshot_download import snapshot_download

        if progress:
            progress(dict(message=f"连接 ModelScope · {repo_id}", downloaded=0, total=0))
        stage.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=repo_id, repo_type="model" if model else "dataset", local_dir=str(stage),
            allow_patterns=None if model else ["*.jsonl", "*.parquet", "*.json"],
            progress_callbacks=_callbacks(progress) if progress else None,
        )
        if model and not _has_weights(stage):
            raise ValueError(f"{repo_id} 未提供完整的 Transformers 权重")
        if not model and not data_files(stage):
            raise ValueError(f"{repo_id} 未提供 JSONL、JSON 或 Parquet 数据文件")
        (stage / ".spectrain-ready").touch()
        final.parent.mkdir(parents=True, exist_ok=True)
        stage.rename(final)
        return final


def resolve_model(target, progress=None):
    if path := local_model(target):
        return path
    if target not in TARGETS:
        raise ValueError(f"本地目标模型缺少权重或配置：{target}")
    return _download(f"Qwen/{target}", CACHE / "models", True, progress)


def download_dataset(kind, repo_id, progress=None):
    return _download(repo_id, _dataset_dir(kind), False, progress)


def _local_dataset(kind, name):
    base = _dataset_dir(kind)
    for path in (Path(name).expanduser(), base / name, EXAMPLES / name):
        if data_files(path):
            return path.resolve()
    return None


def validate_dataset(kind, name):
    if path := _local_dataset(kind, name):
        return str(path) if Path(name).expanduser().exists() else name
    if not REPO_ID.fullmatch(name):
        raise ValueError(f"找不到数据集：{name}。可使用本地路径或 ModelScope 仓库名")
    return name


def resolve_dataset(kind, name, progress=None):
    if path := _local_dataset(kind, name):
        return path
    return download_dataset(kind, name, progress)
