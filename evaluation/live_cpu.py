"""Smoke-test both real CPU workers together through the demo's loopback HTTP API."""
import argparse
import json
import socket
import threading
import time
from pathlib import Path
from http.client import HTTPConnection

import uvicorn

from courseqa.cpu_demo import build
from courseqa.runtime import HOST, worker


def run(home):
    stats, calls = {}, []
    with worker(home, "embed", stats) as embed, worker(home, "chat", stats) as chat:
        app = build(home,embed,chat)
        with socket.socket() as sock:
            sock.bind((HOST,0))
            port = sock.getsockname()[1]
            server = uvicorn.Server(uvicorn.Config(app,log_level="error"))
            thread = threading.Thread(target=server.run,kwargs={"sockets":[sock]},daemon=True)
            thread.start()
            try:
                deadline = time.monotonic()+10
                while not server.started:
                    if not thread.is_alive() or time.monotonic()>deadline:
                        raise TimeoutError("Demo failed to start")
                    time.sleep(.05)
                def fetch(path, body=None):
                    client = HTTPConnection(HOST,port,timeout=180)
                    try:
                        client.request("GET" if body is None else "POST",path,
                                       json.dumps(body).encode() if body else None,
                                       {"Content-Type":"application/json"})
                        result = client.getresponse()
                        assert result.status == 200
                        return result.read().decode()
                    finally:
                        client.close()
                assert "三路对照" in fetch("/")
                assert json.loads(fetch("/health")) == {"status":"ok"}
                for q in ("如何创建空集合？","浅拷贝和深拷贝的区别是什么？",
                          "普通除法 7 / 2 结果是多少，除数为零又该捕获什么异常？"):
                    t = time.perf_counter()
                    part, = json.loads(fetch("/answer",{"questions":[q],"mode":"hybrid"}))["parts"]
                    ms = round(1000*(time.perf_counter()-t),3)
                    print(q,part.get("explanation"),part.get("reason"),ms,flush=True)
                    calls.append({"wall_ms":ms,"part":part})
                assert not calls[0]["part"]["refused"]
                assert all(x["part"]["refused"] and x["part"]["reason"]=="insufficient"
                           for x in calls[1:])
            finally:
                server.should_exit=True
                thread.join(10)
                assert not thread.is_alive()
    return dict(home_status=200,health="ok",workers=stats,calls=calls)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--home",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    data=run(args.home)
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/"demo-http.json").write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf8")
