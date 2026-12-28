"""Run with python -m courseqa.demo. No credentials or external services."""
from pathlib import Path

import uvicorn
from fastapi.responses import HTMLResponse

from courseqa import mock
from courseqa.api import create_app
from courseqa.pipeline import RetrievalConfig

app = create_app(propose=mock.propose, verify=mock.verify, embeddings=mock.MockEmbeddings(),
                 config=RetrievalConfig(mode="hybrid", min_cosine=0.25))


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home():
    return Path(__file__).with_name("demo.html").read_text(encoding="utf-8")


if __name__ == "__main__":
    import argparse
    import socket
    import threading
    import webbrowser

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--open", action="store_true", help="Open the demo in your browser")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", args.port))
        address, port = sock.getsockname()
        url = f"http://{address}:{port}/"
        print(f"CourseQA · Offline demo · {url} · Ctrl+C to stop", flush=True)
        if args.open:
            threading.Timer(1.0, webbrowser.open, args=(url,)).start()
        uvicorn.Server(uvicorn.Config(app, host=address, port=port)).run(sockets=[sock])
