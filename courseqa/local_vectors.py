"""Model- and corpus-bound local embeddings. Cache documents, never queries."""
import hashlib
import json
import os
import tempfile
from pathlib import Path

from courseqa.runtime import MODELS, BUILD, request
from courseqa.vector import VectorIndex

PREFIX = "Instruct: Given a question in Chinese, retrieve English Python course notes that answer it.\nQuery: "
DIMS = 1024


def identity(chunks, version):
    return {"model": list(version), "engine": BUILD, "pooling": "last", "normalize": 2,
            "dim": DIMS, "prefix": PREFIX, "format": 1,
            "chunks": [[c.chunk_id, c.heading, hashlib.sha256(c.text.encode()).hexdigest()]
                       for c in chunks]}


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


class LocalEmbeddings:
    def __init__(self, endpoint, directory):
        self.port, self.alias = endpoint
        self.directory = Path(directory)
        self.version = MODELS["embed"]
        self.cache_info = {}

    def _one(self, text):
        response = request(self.port, "/v1/embeddings",
                           {"input": [text], "model": self.alias, "encoding_format": "float"})
        if response["model"] != self.alias:
            raise ValueError("Embedding model mismatch")
        row, = response["data"]
        if row["index"] != 0 or len(row["embedding"]) != DIMS:
            raise ValueError("Invalid embedding")
        return row["embedding"]

    def embed(self, texts):
        return [self._one(PREFIX + text) for text in texts]

    def build_index(self, chunks):
        key = identity(chunks, self.version)
        sig = fingerprint(key)
        self.directory.mkdir(parents=True, exist_ok=True)
        cache = self.directory / (sig + ".json")
        self.cache_info = {"key": sig, "hit": False, "manifest": key}
        if cache.is_file():
            try:
                data = json.loads(cache.read_text(encoding="utf-8"))
                rows = data["vectors"]
                if (data["manifest"] == key and fingerprint(rows) == data["checksum"]
                        and all(len(row) == DIMS for row in rows)):
                    index = VectorIndex(chunks, rows)
                    self.cache_info["hit"] = True
                    return index
            except (ValueError, KeyError, TypeError, OSError, OverflowError):
                pass
        rows = [self._one(c.text) for c in chunks]
        index = VectorIndex(chunks, rows)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False,
                                         dir=self.directory) as tmp:
            json.dump(dict(manifest=key, checksum=fingerprint(rows), vectors=rows), tmp)
        os.replace(tmp.name, cache)
        return index
