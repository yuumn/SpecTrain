"""Single-host FIFO backed by one metadata file and append-only log per job."""
import fcntl
import json
import os
import signal
import subprocess
import sys
import threading
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

from src.config import ROOT, validate
from src.data import REPO_ID
from src.logger import append_event, atomic_json, metric_page, recent_events
from src.utils.system import gpu_info


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class JobQueue:
    def __init__(self):
        self.cache = ROOT / ".cache"
        self.cache.mkdir(exist_ok=True)
        self.lock = (self.cache / "queue.lock").open("a+")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.lock.close()
            raise RuntimeError("已有 SpecTrain 服务正在运行，请通过该服务提交任务") from None
        self.jobs = {}
        self.cv = threading.Condition()
        self.closing = False
        self.process = None
        for path in self.cache.glob("*_history/*/job.json"):
            job = json.loads(path.read_text())
            if job["status"] == "running":
                job.update(status="interrupted", finished_at=now(), error="上次服务已退出")
                atomic_json(path, job)
            self.jobs[job["id"]] = job
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def path(self, job):
        return self.cache / (job["kind"] + "_history") / job["id"]

    def submit(self, kind, payload):
        if kind == "download":
            repo = str(payload.get("repo_id", "")).strip()
            if not REPO_ID.fullmatch(repo):
                raise ValueError("请输入有效的 ModelScope 数据集 ID，如 namespace/dataset")
            if payload.get("dataset_kind") not in {"train", "eval"}:
                raise ValueError("请选择训练集或评测集")
            config = dict(repo_id=repo, dataset_kind=payload["dataset_kind"])
        elif kind in {"train", "eval"}:
            config = validate(kind, payload, gpu_ids=[gpu["id"] for gpu in gpu_info()])
        else:
            raise ValueError("未知任务类型")
        with self.cv:
            job = dict(id=uuid.uuid4().hex, kind=kind, config=config, status="queued",
                       created_at=now(), started_at=None, finished_at=None, progress={}, metric={}, result={}, error=None)
            self.path(job).mkdir(parents=True)
            self._save(job)
            self.jobs[job["id"]] = job
            self.cv.notify_all()
            return job.copy()

    def _save(self, job):
        atomic_json(self.path(job) / "job.json", job)

    def list(self):
        with self.cv:
            return sorted((j.copy() for j in self.jobs.values()), key=lambda j: j["created_at"], reverse=True)

    def detail(self, key):
        with self.cv:
            job = self.jobs[key].copy()
            job["events"] = recent_events(self.path(job) / "events.jsonl")
            return job

    def metrics(self, key, cursor):
        with self.cv:
            path = self.path(self.jobs[key]) / "events.jsonl"
        return metric_page(path, cursor)

    def checkpoints(self):
        roots = {ROOT / "checkpoints"} | {Path(j["config"]["checkpoint_dir"]).expanduser()
                for j in self.list() if j["kind"] == "train"}
        return sorted({str(p.resolve()) for root in roots for p in root.glob("**/step-*.pt")})

    def _loop(self):
        while True:
            with self.cv:
                pending = [j for j in self.jobs.values() if j["status"] == "queued"]
                if self.closing:
                    return
                if not pending:
                    self.cv.wait()
                    continue
                job = min(pending, key=lambda j: j["created_at"])
                job.update(status="running", started_at=now())
                self._save(job)
            try:
                self._run(job)
                status, error = "completed", None
            except Exception as exc:
                status, error = "failed", str(exc)
            with self.cv:
                if self.closing:
                    status, error = "interrupted", "服务已关闭"
                job.update(status=status, finished_at=now(), error=error)
                self.process = None
                self._save(job)
                self.cv.notify_all()

    def _run(self, job):
        path = self.path(job)
        with self.cv:
            if self.closing:
                raise RuntimeError("服务已关闭")
            proc = self.process = subprocess.Popen(
                [sys.executable, "-u", "-m", "src.cli.job_worker", str(path / "job.json")],
                cwd=ROOT, start_new_session=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, errors="replace", env={**os.environ, "PYTHONUNBUFFERED": "1", "TQDM_DISABLE": "1",
                                                  "SPECTRAIN_QUEUE_WORKER": "1"})
        tail = deque(maxlen=16)
        def read_errors():
            with proc.stderr as errors:
                for line in errors:
                    if line.strip():
                        with self.cv:
                            tail.append(line.rstrip())
                            append_event(path / "events.jsonl", dict(type="log", message=line.rstrip(), time=now()))

        error_reader = threading.Thread(target=read_errors)
        error_reader.start()
        with proc.stdout as stream:
            for line in stream:
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                    if not isinstance(event, dict):
                        raise ValueError
                except ValueError:
                    event = dict(type="log", message=line.rstrip())
                    tail.append(line.rstrip())
                event.setdefault("time", now())
                with self.cv:
                    append_event(path / "events.jsonl", event)
                    typ = event.get("type")
                    if typ in {"progress", "metric", "result"}:
                        job[typ] = event
                        if typ == "metric" and "step" in event:
                            job["progress"] = dict(step=event["step"], total=event.get("total"))
                        self._save(job)
        error_reader.join()
        if proc.wait():
            raise RuntimeError("\n".join(tail) or f"任务进程退出 ({proc.returncode})")
        if not job["result"]:
            raise RuntimeError("任务进程退出时没有写入结果")

    def close(self):
        with self.cv:
            self.closing = True
            self.cv.notify_all()
            proc = self.process
        if proc and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        self.thread.join()
        self.lock.close()
