"""Start a single local model iteration console. One loopback listener and one compute slot."""

import argparse
import json
import secrets
import webbrowser
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from core import DEFAULT, LAB, ROOT, Studio, read, write

PUBLIC = {
    "/": "index.html",
    "/app.js": "app.js",
    "/grpo.js": "grpo.js",
    "/app.css": "app.css",
    "/grpo.css": "grpo.css",
    "/review.js": "review.js",
    "/review.css": "review.css",
}
STATIC = {
    "/lab.html": LAB / "从零到发布.html",
    "/rollout.html": ROOT.parent / "work/rollout-lab/一条回答如何改变训练.html",
    "/README.md": ROOT.parent / "work/rollout-lab/README.md",
    **{
        "/results/" + n + ".json": ROOT.parent
        / ("work/rollout-lab/results/" + n + ".json")
        for n in ("independent", "update", "upstream")
    },
}


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, data, mime="application/json"):
        text = (
            data
            if isinstance(data, str)
            else json.dumps(data, ensure_ascii=False, allow_nan=False)
        )
        body = text.encode("utf8")
        self.send_response(code)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def valid(self):
        addr = "127.0.0.1:" + str(self.server.server_port)
        return self.headers.get("Host") == addr and self.headers.get("Origin") in (
            None,
            "http://" + addr,
        )

    def do_GET(self):
        if not self.valid():
            return self.reply(403, {})
        try:
            path = urlsplit(self.path).path
            if path == "/api/state":
                return self.reply(200, self.server.studio.snapshot())
            if path.startswith("/api/reviews/"):
                return self.reply(200, self.server.studio.report(path.split("/")[-1]))
            if path == "/api/resources":
                return self.reply(
                    200,
                    {
                        "lab": STATIC["/lab.html"].exists(),
                        "rollout": STATIC["/rollout.html"].exists(),
                    },
                )
            samples = {
                "/api/reference": "example.json",
                "/api/short": "short.json",
                "/api/grpo": "grpo.json",
            }
            if path in samples:
                ref = ROOT / samples[path]
                return self.reply(200, read(ref) if ref.exists() else {})
            if path == "/api/health":
                return self.reply(
                    200,
                    {
                        "studio": "RL Train & Serve",
                        "local": True,
                        "instance": self.server.instance,
                    },
                )
            if path in PUBLIC or path in STATIC:
                file = STATIC[path] if path in STATIC else ROOT / PUBLIC[path]
                return self.reply(
                    200,
                    file.read_text(),
                    {
                        ".js": "text/javascript",
                        ".css": "text/css",
                        ".html": "text/html",
                        ".json": "application/json",
                        ".md": "text/plain",
                    }[file.suffix],
                )
            self.reply(404, {})
        except Exception as e:
            self.reply(500, {"error": str(e)})

    def do_POST(self):
        if not self.valid() or self.headers.get_content_type() != "application/json":
            return self.reply(403, {"error": "请从本机访问并传入 JSON"})
        try:
            n = int(self.headers.get("Content-Length", 0))
            if not 1 <= n <= 2048:
                raise ValueError("请检查输入大小")
            data = json.loads(self.rfile.read(n))
            if not isinstance(data, dict):
                raise ValueError("请传入 JSON 对象")
            app = self.server.studio
            if self.path == "/api/action":
                return self.reply(200, app.launch(data))
            if self.path == "/api/predict":
                if set(data) - {"meters", "limited"}:
                    raise ValueError("只接受 meters 和 limited")
                before = app.state()
                r = app.launch(
                    dict(
                        **data,
                        run=before["id"],
                        revision=before["revision"],
                        action="predict",
                    )
                )
                return self.reply(200, app.wait(r["job"]))
            self.reply(404, {})
        except (ValueError, TypeError) as e:
            self.reply(409, {"error": str(e)})
        except Exception as e:
            self.reply(500, {"error": str(e)})

    def log_message(self, *args):
        pass


def running_url(space):
    try:
        data = read(space / "server.json")
        port = int(data["port"])
        if not 0 < port <= 65535:
            return None
        conn = HTTPConnection("127.0.0.1", port, timeout=2)
        try:
            conn.request("GET", "/api/health")
            if json.load(conn.getresponse()).get("instance") == data["instance"]:
                return f"http://127.0.0.1:{port}/"
        finally:
            conn.close()
    except (OSError, KeyError, ValueError):
        pass
    return None


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--open", action="store_true")
    args.add_argument("--grpo", action="store_true")
    args.add_argument("--port", type=int, default=0)
    args.add_argument("--space", type=Path, default=DEFAULT)
    p = args.parse_args()
    suffix = "#grpo" if p.grpo else ""
    try:
        app = Studio(p.space)
    except RuntimeError:
        url = running_url(p.space) if p.open else None
        if not url:
            raise
        webbrowser.open_new_tab(url + suffix)
        return
    with ThreadingHTTPServer(("127.0.0.1", p.port), Handler) as server:
        server.studio = app
        server.instance = secrets.token_hex(8)
        write(
            app.space / "server.json",
            dict(port=server.server_port, instance=server.instance),
        )
        url = f"http://127.0.0.1:{server.server_port}/" + suffix
        print("RL Train & Serve · 强化学习推训平台", url, flush=True)
        print("只在这台 Mac 运行。训练期间请保留终端，结束时按 Control+C。", flush=True)
        if p.open:
            webbrowser.open_new_tab(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("正在结束网页服务，已提交的任务会在完成后退出。", flush=True)


if __name__ == "__main__":
    main()
