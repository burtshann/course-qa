"""Pinned portable llama.cpp workers. No automatic downloads or cloud endpoints."""
import ctypes
import hashlib
import json
import os
import secrets
import socket
import subprocess
import threading
import time
from contextlib import contextmanager
from http.client import HTTPConnection
from pathlib import Path

BUILD = "b13368 / 7b923e60a"
SERVER = "489ac235aecb3e3778bc2d42dec27d9eb06079cffbd9471a3d20dc97dd68fae2"
MODELS = {
    "embed": ("Qwen3-Embedding-0.6B-Q8_0.gguf",
              "06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439",
              "370f27d7550e0def9b39c1f16d3fbaa13aa67728"),
    "chat": ("Qwen3-4B-Q4_K_M.gguf",
             "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5",
             "bc640142c66e1fdd12af0bd68f40445458f3869b"),
}
HOST = "127.0.0.1"
LOCK = threading.Lock()
_TOKEN = secrets.token_hex(24)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def request(port, path, data=None, timeout=45):
    # http.client connects directly, without HTTP proxies or redirect following.
    if type(port) is not int or not 1024 <= port <= 65535 or not path.startswith("/"):
        raise ValueError("Invalid local request")
    with LOCK:
        conn = HTTPConnection(HOST, port, timeout=timeout)
        try:
            body = None if data is None else json.dumps(data, ensure_ascii=False).encode()
            conn.request("GET" if data is None else "POST", path, body,
                         {"Content-Type": "application/json", "Authorization": "Bearer " + _TOKEN})
            res = conn.getresponse()
            if res.status != 200:
                raise RuntimeError(f"Local HTTP {res.status}")
            return json.loads(res.read(4000000))
        finally:
            conn.close()


def free_port():
    with socket.socket() as s:
        s.bind((HOST, 0))
        return s.getsockname()[1]


def memory(proc):
    # PROCESS_MEMORY_COUNTERS layout on 64-bit Windows.
    values = (ctypes.c_size_t * 10)()
    values[0] = ctypes.sizeof(values) - 8
    handle = ctypes.c_void_p(int(proc._handle))
    if not ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(values), values[0]):
        raise OSError("Process memory unavailable")
    return {"peak_working_set_MiB": round(values[1] / 2**20, 2),
            "working_set_MiB": round(values[2] / 2**20, 2)}


@contextmanager
def worker(home, kind, stats):
    home = Path(home).resolve()
    exe = home / "bin" / "llama-server.exe"
    filename, sha, revision = MODELS[kind]
    weights = home / filename
    if digest(exe) != SERVER or digest(weights) != sha:
        raise ValueError("Unexpected binary or model checksum")
    port = free_port()
    alias = kind + "-" + sha[:16]
    context = 512 if kind == "embed" else 1536
    extra = (["--embedding", "--pooling", "last", "--embd-normalize", "2"]
             if kind == "embed" else ["--reasoning", "off", "--jinja", "--cache-ram", "0"])
    flags = ["--offline", "--no-webui", "-ngl", "0", "-np", "1", "-t", "8", "-tb", "8",
             "--threads-http", "2", "-c", str(context), "-b", "512", "-ub", "512",
             "--no-context-shift", "--alias", alias, *extra]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "HF_", "OPENAI_", "GGML_"))}
    env["HF_HUB_OFFLINE"] = "1"
    env["LLAMA_API_KEY"] = _TOKEN
    log = home / f"{kind}-{port}.log"
    with log.open("wb") as fp:
        started = time.perf_counter()
        proc = subprocess.Popen([str(exe), "-m", str(weights), "--host", HOST, "--port", str(port),
                                 *flags], stdout=fp, stderr=fp, env=env, cwd=exe.parent,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            while time.perf_counter() - started < 100:
                if proc.poll() is not None:
                    raise RuntimeError(f"Model exited, see {log}")
                try:
                    if request(port, "/health", timeout=2).get("status") == "ok":
                        break
                except (OSError, RuntimeError):
                    pass
                time.sleep(0.15)
            else:
                raise TimeoutError("Model startup timeout")
            if request(port, "/v1/models")["data"][0]["id"] != alias:
                raise RuntimeError("Model identity mismatch")
            stats[kind] = dict(file=filename, sha256=sha, revision=revision, build=BUILD,
                               flags=flags, startup_s=round(time.perf_counter()-started, 3),
                               **memory(proc))
            yield port, alias
        finally:
            if proc.poll() is None:
                try:
                    if kind in stats:
                        stats[kind].update(memory(proc))
                finally:
                    proc.terminate()
                    proc.wait(timeout=10)
