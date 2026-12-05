import argparse
import errno
import json
import os
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from src.cli.queue import JobQueue
from src.config import ROOT, settings
from src.webui.server import serve


def parser():
    cmd = argparse.ArgumentParser(prog="spectrain", description="SpecTrain 草稿模型训练与评测")
    actions = cmd.add_subparsers(dest="action", required=True)
    start = actions.add_parser("start", help="启动 WebUI 和任务队列")
    start.add_argument("--host", default="127.0.0.1")
    start.add_argument("--port", type=int, default=7860)
    for kind, defaults in settings()["defaults"].items():
        action = actions.add_parser(kind, help="提交训练任务" if kind == "train" else "提交评测任务")
        action.add_argument("--config", type=Path, help="JSON 参数文件，可用命令行选项覆盖")
        for key, default in defaults.items():
            kwargs = {"default": argparse.SUPPRESS}
            if isinstance(default, list) or key == "layer_ids":
                kwargs.update(nargs="+", type=int if key in {"gpus", "layer_ids"} else str)
            elif isinstance(default, dict):
                kwargs["type"] = json.loads
            else:
                kwargs["type"] = type(default)
            action.add_argument("--" + key.replace("_", "-"), **kwargs)
    return cmd


def submit(kind, config):
    marker = ROOT / ".cache/service.json"
    if marker.is_file():
        url = json.loads(marker.read_text())["address"] + "/api/jobs/" + kind
        req = Request(url, json.dumps(config).encode(), {"Content-Type": "application/json"})
        try:
            with build_opener(ProxyHandler({})).open(req, timeout=8) as response:
                job = json.load(response)
            print(f"已提交 {job['id']} · {job['status']}")
            return
        except HTTPError as exc:
            raise ValueError(json.load(exc).get("error", str(exc))) from exc
        except URLError:
            pass
    queue = JobQueue()
    try:
        job = queue.submit(kind, config)
        with queue.cv:
            queue.cv.wait_for(lambda: queue.jobs[job["id"]]["status"] not in {"queued", "running"})
            final = queue.jobs[job["id"]]
        if final["status"] != "completed":
            raise RuntimeError(final["error"])
        print(json.dumps(final["result"], indent=2, ensure_ascii=False))
    finally:
        queue.close()


def main(argv=None):
    args = vars(parser().parse_args(argv))
    action = args.pop("action")
    try:
        if action == "start":
            os.chdir(ROOT)
            try:
                serve(**args)
            except OSError as exc:
                marker = ROOT / ".cache/service.json"
                if exc.errno != errno.EADDRINUSE or not marker.is_file():
                    raise
                host = "127.0.0.1" if args["host"] == "0.0.0.0" else args["host"]
                address = f"http://{host}:{args['port']}"
                if address != json.loads(marker.read_text()).get("address"):
                    raise
                with build_opener(ProxyHandler({})).open(address + "/api/state", timeout=8) as response:
                    if "presets" not in json.load(response):
                        raise exc
                print(f"SpecTrain WebUI 已运行  {address}")
            return
        path = args.pop("config", None)
        config = json.loads(path.read_text()) if path else {}
        if not isinstance(config, dict):
            raise ValueError("配置文件必须为 JSON 对象")
        # Resolve user-supplied paths before delegating to the server process.
        for key in ("target", "resume", "checkpoint", "dataset", "checkpoint_dir"):
            value = args.get(key, config.get(key))
            if isinstance(value, str) and value and (key == "checkpoint_dir" or Path(value).expanduser().exists()):
                args[key] = str(Path(value).expanduser().resolve())
        names = args.get("datasets", config.get("datasets"))
        if isinstance(names, list):
            args["datasets"] = [str(Path(n).expanduser().resolve()) if isinstance(n, str)
                                and Path(n).expanduser().exists() else n for n in names]
        submit(action, {**config, **args})
    except (ValueError, OSError, RuntimeError) as exc:
        sys.exit(f"SpecTrain: {exc}")


if __name__ == "__main__":
    main()
