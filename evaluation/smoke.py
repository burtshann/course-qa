"""Launch a short-lived loopback server and exercise real HTTP without a model."""
import json
import socket
import threading
import time
from urllib.request import ProxyHandler, Request, build_opener

import uvicorn

from courseqa.demo import app


def run():
    client = build_opener(ProxyHandler({}))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        host, port = sock.getsockname()
        url = f"http://{host}:{port}"
        server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
        worker = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        worker.start()
        try:
            deadline = time.monotonic() + 10
            while not server.started:
                if not worker.is_alive() or time.monotonic() >= deadline:
                    raise RuntimeError("Server failed to start")
                time.sleep(0.02)

            def fetch(route, body=None):
                payload = json.dumps(body).encode() if body else None
                req = Request(url + route, data=payload, headers={"Content-Type": "application/json"})
                with client.open(req, timeout=5) as resp:
                    assert resp.status == 200
                    return resp.read().decode()

            assert "三路对照" in fetch("/")
            health = json.loads(fetch("/health"))
            assert health == {"status": "ok"}
            rows = {}
            questions = ["读取失败时，上下文管理器还会关闭文件吗？",
                         "In Python, can await appear outside an async function?",
                         "Why can a default list preserve mutations across function calls?"]
            for mode in ("keyword", "vector", "hybrid"):
                hits = json.loads(fetch("/search", {"query": questions[0], "mode": mode}))["hits"]
                parts = json.loads(fetch("/answer", {"questions": questions, "mode": mode}))["parts"]
                assert [p["refused"] for p in parts] == [mode == "keyword", True, False]
                assert parts[2]["evidence"]["start_line"] == 9
                if mode != "keyword":
                    assert parts[0]["evidence"]["start_line"] == 23
                    assert parts[0]["citations"][0] in [h["chunk_id"] for h in hits]
                rows[mode] = {"first_query_hits": [h["chunk_id"] for h in hits], "parts": parts}
            return {"transport": url, "home": 200, "health": health, "results": rows}
        finally:
            server.should_exit = True
            worker.join(timeout=5)
            if worker.is_alive():
                raise RuntimeError("Server did not stop")


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
