import json
import mimetypes
import signal
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from src.cli.queue import JobQueue
from src.config import settings
from src.data import catalog
from src.logger import atomic_json
from src.utils.system import gpu_info


def serve(host, port):
    files = Path(__file__).parent

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, data, mime="application/json"):
            body = data if isinstance(data, bytes) else json.dumps(data, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", mime + ("; charset=utf-8" if mime != "application/octet-stream" else ""))
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urlsplit(self.path)
            path = url.path
            if path == "/api/state":
                state = dict(**settings(), gpus=gpu_info(), checkpoints=queue.checkpoints(),
                             jobs=queue.list(), datasets={k: catalog(k) for k in ("train", "eval")})
                return self.reply(200, state)
            if path.startswith("/api/jobs/"):
                try:
                    key, _, resource = path.removeprefix("/api/jobs/").partition("/")
                    if resource == "metrics":
                        cursor = int(parse_qs(url.query).get("cursor", ["0"])[0])
                        return self.reply(200, queue.metrics(key, cursor))
                    if resource:
                        return self.reply(404, {"error": "路径不存在"})
                    return self.reply(200, queue.detail(key))
                except ValueError as exc:
                    return self.reply(400, {"error": str(exc)})
                except KeyError:
                    return self.reply(404, {"error": "任务不存在"})
            name = "index.html" if path == "/" else path[1:]
            if name in ("index.html", "app.js", "charts.js", "style.css", "ui-zh.woff2", "OFL.txt"):
                return self.reply(200, (files / name).read_bytes(), mimetypes.guess_type(name)[0])
            self.reply(404, {"error": "路径不存在"})

        def do_POST(self):
            path = urlsplit(self.path).path
            if path not in {"/api/jobs/train", "/api/jobs/eval", "/api/jobs/download"}:
                return self.reply(404, {"error": "路径不存在"})
            if self.headers.get_content_type() != "application/json":
                return self.reply(415, {"error": "请提交 JSON"})
            origin = self.headers.get("Origin")
            if origin and urlsplit(origin).netloc != self.headers.get("Host"):
                return self.reply(403, {"error": "请求来源与服务地址不一致"})
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 1024 * 1024:
                    raise ValueError("请求大小无效")
                payload = json.loads(self.rfile.read(size))
                if not isinstance(payload, dict):
                    raise ValueError("参数必须为 JSON 对象")
                job = queue.submit(path.rsplit("/", 1)[-1], payload)
            except (ValueError, TypeError, OSError) as exc:
                return self.reply(400, {"error": str(exc)})
            self.reply(201, job)

        def log_message(self, fmt, *args):
            if self.command != "GET" or args[1] not in ("200", "304"):
                super().log_message(fmt, *args)

    with ThreadingHTTPServer((host, port), Handler) as server:
        queue = JobQueue()
        port = server.server_port
        address = f"http://{host}:{port}"
        marker = queue.cache / "service.json"
        atomic_json(marker, {"address": f"http://{('127.0.0.1' if host == '0.0.0.0' else host)}:{port}"})
        print(f"SpecTrain WebUI  {address}", flush=True)
        def stop(*_):
            threading.Thread(target=server.shutdown, daemon=True).start()
        previous = signal.signal(signal.SIGTERM, stop)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            signal.signal(signal.SIGTERM, previous)
            marker.unlink(missing_ok=True)
            queue.close()
