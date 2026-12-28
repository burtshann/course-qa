"""Offline Windows demo: python -m courseqa.cpu_demo --home PATH --open"""
import argparse
import json
import threading
import webbrowser
from contextlib import ExitStack
from pathlib import Path

import uvicorn
from fastapi.responses import HTMLResponse

from courseqa.api import create_app
from courseqa.coverage import DemoReader
from courseqa.local_vectors import LocalEmbeddings
from courseqa.pipeline import RetrievalConfig
from courseqa.runtime import HOST, free_port, worker
from courseqa.zh import chinese_terms


def build(home, embed, chat):
    vectors = LocalEmbeddings(embed, home / "index")
    app = create_app(embeddings=vectors, config=RetrievalConfig(mode="hybrid"),
                     tokenizer=chinese_terms, reader_factory=lambda: DemoReader(chat))

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def page():
        return Path(__file__).with_name("cpu.html").read_text(encoding="utf8")

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, required=True)
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    stats = {}
    home = args.home.resolve()
    try:
        with ExitStack() as stack:
            print("Checking local model files and loading CPU workers…", flush=True)
            embed = stack.enter_context(worker(home, "embed", stats))
            chat = stack.enter_context(worker(home, "chat", stats))
            app = build(home, embed, chat)
            port = args.port or free_port()
            server = uvicorn.Server(uvicorn.Config(app, host=HOST, port=port, workers=1))
            url = f"http://{HOST}:{port}/"
            print(f"CourseQA · CPU · {url} · Ctrl+C to stop", flush=True)
            if args.open:
                threading.Timer(1, lambda: webbrowser.open(url) if server.started else None).start()
            server.run()
    finally:
        if stats:
            (home/"last-demo.json").write_text(json.dumps(stats, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
