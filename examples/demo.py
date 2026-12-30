"""브라우저로 써 보기: python -m examples.demo → http://127.0.0.1:8765

이 PC 안에서만 열리고, 글을 저장하거나 밖으로 보내지 않는다.
"""
from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from pii_masking import Detector, Masker

HERE = Path(__file__).resolve().parent
MAX_BYTES = 200_000


class Demo(BaseHTTPRequestHandler):
    detector: Detector
    port = 8765
    masker: Masker | None = None      # 마지막으로 가린 글의 가명표
    last: tuple[str, list] = ("", [])  # 같은 글이면 기준 점수를 바꿔도 모델을 다시 실행하지 않는다

    def do_GET(self) -> None:
        if self.path != "/":
            return self.reply(404, "text/plain", b"")
        table = json.loads((HERE.parent / "evaluation" / "results" / "kdpii.json").read_text(encoding="utf-8"))
        page = (HERE / "demo.html").read_text(encoding="utf-8")
        page = page.replace("__TABLE__", json.dumps(table)).replace("__MAIL__", json.dumps((HERE / "mail.txt").read_text(encoding="utf-8")))
        self.reply(200, "text/html", page.encode())

    def do_POST(self) -> None:
        cls = type(self)
        length = int(self.headers.get("Content-Length") or 0)
        local = self.headers.get("Host") in (f"127.0.0.1:{cls.port}", f"localhost:{cls.port}")
        if not local or self.headers.get("Content-Type") != "application/json" or length > MAX_BYTES:
            return self.reply(400, "text/plain", b"")  # 다른 웹 페이지가 부르지 못하게 한다
        body = json.loads(self.rfile.read(length))
        if self.path == "/mask":
            if body["text"] != cls.last[0]:
                cls.last = (body["text"], cls.detector.tokens(body["text"]))
            cls.masker = Masker(cls.detector)
            result = cls.masker.mask(body["text"], float(body["threshold"]), cls.last[1])
            answer = {"text": result.text, "findings": [vars(f) for f in result.findings]}
        elif self.path == "/restore":
            answer = {"text": cls.masker.restore(body["text"]) if cls.masker else body["text"]}
        else:
            return self.reply(404, "text/plain", b"")
        self.reply(200, "application/json", json.dumps(answer, ensure_ascii=False).encode())

    def reply(self, status: int, kind: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:  # 글이 로그에 남지 않게
        pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    Demo.port = ap.parse_args().port
    Demo.detector = Detector()
    print(f"http://127.0.0.1:{Demo.port}  (끝내기: Ctrl+C)", flush=True)
    try:
        HTTPServer(("127.0.0.1", Demo.port), Demo).serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
