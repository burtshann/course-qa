"""Explicit, one-time download only. Never called by the app or evaluator."""
import argparse
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path

from courseqa.runtime import MODELS, SERVER, digest

ZIP_URL = "https://github.com/ggml-org/llama.cpp/releases/download/b13368/llama-b13368-bin-win-cpu-x64.zip"
ZIP_SHA = "6ddc1b22f4d41c191097cb1474e6ccc64d76f006c2b178cb04c61e64cddc103f"


def fetch(url, target, expected):
    if target.exists():
        if digest(target) == expected:
            return
        raise ValueError(f"Unexpected existing file: {target}. Use a fresh directory.")
    partial = target.with_suffix(target.suffix + ".partial")
    print(f"Downloading {target.name}", flush=True)
    with urllib.request.urlopen(url, timeout=120) as response, partial.open("wb") as f:
        shutil.copyfileobj(response, f, length=1024*1024)
    if digest(partial) != expected:
        raise ValueError(f"Checksum mismatch for {target.name}")
    os.replace(partial, target)


def prepare(home):
    home.mkdir(parents=True, exist_ok=True)
    fetch(ZIP_URL,home/"cpu.zip",ZIP_SHA)
    if not (home/"bin").exists():
        with zipfile.ZipFile(home/"cpu.zip") as z:
            z.extractall(home/"bin")
    if digest(home/"bin"/"llama-server.exe") != SERVER:
        raise ValueError("Unexpected server build")
    for role, (name, sha, ref) in MODELS.items():
        repo = "Qwen3-4B-GGUF" if role=="chat" else "Qwen3-Embedding-0.6B-GGUF"
        fetch(f"https://huggingface.co/Qwen/{repo}/resolve/{ref}/{name}",home/name,sha)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--home",required=True,type=Path)
    prepare(p.parse_args().home)
