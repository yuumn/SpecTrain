"""Resolve inputs once before launching the training ranks."""
import json
import os
import subprocess
import sys
from pathlib import Path

from src.data import download_dataset, resolve_dataset, resolve_model
from src.logger import atomic_json


def event(kind, **fields):
    print(json.dumps({**fields, "type": kind}, ensure_ascii=False), flush=True)


def progress(fields):
    event("progress", **fields)


def run(job_path):
    job = json.loads(job_path.read_text())
    cfg = {**job["config"], "kind": job["kind"]}
    kind = cfg["kind"]
    if kind == "download":
        path = download_dataset(cfg["dataset_kind"], cfg["repo_id"], progress)
        event("result", path=str(path))
        return
    env = {**os.environ, "PYTHONUNBUFFERED": "1",
           "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
           "CUDA_VISIBLE_DEVICES": ",".join(map(str, cfg["gpus"]))}
    if kind == "train":
        cfg["model_path"] = str(resolve_model(cfg["target"], progress))
        cfg["dataset_path"] = str(resolve_dataset(kind, cfg["dataset"], progress))
        cfg["checkpoint_dir"] = str(Path(cfg["checkpoint_dir"]).expanduser().resolve() / job["id"])
        module = "src.trainer.worker"
    else:
        cfg["dataset_paths"] = [str(resolve_dataset(kind, dataset, progress)) for dataset in cfg["datasets"]]
        module = "src.eval.worker"
    args = [sys.executable, "-m"]
    if kind == "train" and len(cfg["gpus"]) > 1:
        args.extend(["torch.distributed.run", "--standalone", "--nproc-per-node", str(len(cfg["gpus"])), "-m"])
    path = job_path.parent / "config.json"
    atomic_json(path, cfg)
    subprocess.run([*args, module, str(path)], check=True, env=env)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
